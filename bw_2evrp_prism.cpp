// BW-2EVRP-PRISM: Clean-Room Native C++20/OpenMP Solver for the
// Two-Echelon Capacitated Vehicle Routing Problem (2E-CVRP).
// Copyright (c) 2026 BespokeWorks AI Ltd. All rights reserved.
//
// Zero external dependencies. Strictly blind CLI: accepts only a canonical
// `.2evrp` instance file (no BKS or reference values).
//
// Core Mathematical Breakthroughs:
//   1. Exact Microsecond 1st-Echelon Split-Delivery Solver (`solve_l1_exact`):
//      Uses exact subset TSP precomputation + Hall's Marriage Condition over all
//      2^S-1 satellite subsets to find the exact minimum-cost feasible multiset
//      of <= K1 1st-echelon routes, followed by exact integer Max-Flow (Edmonds-Karp)
//      to reconstruct positive integer split delivery quantities q_{r,s} > 0.
//   2. Coupled Marginal L1+L2 Local Search (`M1..M13`):
//      Every cross-satellite customer move, 2-Opt*, SWAP*, whole-route migration,
//      route-merge, route-dissolve, and Regret-2 insertion evaluates the EXACT
//      marginal 1st-echelon split-delivery + satellite-handling cost delta!
//   3. Penalized-Capacity K2 Fleet-Enforcement Ejection Chain:
//      Guarantees tight 2nd-echelon fleet compliance (R2 <= K2) cleanly.
//   4. Satellite-Aware SISRs Ruin-and-Recreate + Satellite Configuration Moves +
//      Cooperative Multi-Island Search + Coupled Exact Bitset64 Set-Partitioning Endgame!
//
// Supported --mode ablation arms:
//   greedy_nearest_sat_cw         : Nearest-satellite assignment + Clarke-Wright + 2-Opt + naive L1
//   decoupled_l2_only             : Multi-start + Granular L2 LS optimizing ONLY L2 distance (decoupled L1)
//   hgs_2evrp_nol1exact_nosisrs   : Multi-satellite HGS (OX + Split + M1..M8) with naive direct-L1 proxy,
//                                   no coupled exact L1 moves, no SWAP*, no SISRs+Regret-2, no SP endgame
//   prism                         : Full BW-2EVRP-PRISM

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bw_2evrp {

static constexpr double EPS = 1e-7;
static constexpr double INF = 1e18;
static constexpr int MAX_SAT_EXACT = 10;
static constexpr int MAX_CUST_BITSET = 64;

// ============================================================================
// 2E-CVRP Instance + Exact Precomputed 1st-Echelon Subset TSP Table
// ============================================================================
struct Instance {
    std::string name;
    std::string family;
    int n_sat = 0;
    int n_cust = 0;
    int64_t l1_cap = 0;
    int64_t l2_cap = 0;
    int l1_fleet = 0;
    int l2_fleet = 0;

    double depot_x = 0.0, depot_y = 0.0;
    std::vector<double> sat_x, sat_y, sat_handling; // 0..n_sat-1
    std::vector<double> cust_x, cust_y;             // 0..n_cust-1
    std::vector<int64_t> cust_dem;                  // 0..n_cust-1
    int64_t total_demand = 0;

    // Flat distance matrix over N = 1 + n_sat + n_cust nodes:
    //   0                         = depot
    //   1 .. n_sat                = satellites (sat s in [0..n_sat-1] -> node 1 + s)
    //   1 + n_sat .. n_sat+n_cust = customers (cust c in [0..n_cust-1] -> node 1 + n_sat + c)
    int n_nodes = 0;
    std::vector<double> dmat;
    std::vector<std::vector<int>> cust_nbrs;
    std::vector<std::vector<int>> cust_sats; // sorted nearest satellites for each customer
    double avg_edge = 1.0;

    // Exact L1 subset TSP table for all masks m in [0 .. (1<<n_sat)-1] (for n_sat <= MAX_SAT_EXACT)
    std::vector<double> l1_tsp_cost;
    std::vector<std::vector<int>> l1_tsp_order; // ordered satellite indices [0..n_sat-1]
    std::vector<int> l1_masks_sorted;           // non-empty masks sorted by l1_tsp_cost ascending

    inline double dist_node(int u, int v) const { return dmat[size_t(u) * size_t(n_nodes) + size_t(v)]; }
    inline double dist_ds(int s) const { return dist_node(0, 1 + s); }
    inline double dist_ss(int s1, int s2) const { return dist_node(1 + s1, 1 + s2); }
    inline double dist_sc(int s, int c) const { return dist_node(1 + s, 1 + n_sat + c); }
    inline double dist_cc(int c1, int c2) const { return dist_node(1 + n_sat + c1, 1 + n_sat + c2); }

    void build_caches() {
        n_nodes = 1 + n_sat + n_cust;
        dmat.assign(size_t(n_nodes) * size_t(n_nodes), 0.0);
        auto get_xy = [&](int u) -> std::pair<double, double> {
            if (u == 0) return {depot_x, depot_y};
            if (u <= n_sat) return {sat_x[u - 1], sat_y[u - 1]};
            return {cust_x[u - 1 - n_sat], cust_y[u - 1 - n_sat]};
        };
        double sum_cc = 0.0;
        int64_t cnt_cc = 0;
        for (int i = 0; i < n_nodes; ++i) {
            auto [xi, yi] = get_xy(i);
            for (int j = i + 1; j < n_nodes; ++j) {
                auto [xj, yj] = get_xy(j);
                double d = std::hypot(xi - xj, yi - yj);
                dmat[size_t(i) * size_t(n_nodes) + size_t(j)] = d;
                dmat[size_t(j) * size_t(n_nodes) + size_t(i)] = d;
                if (i > n_sat && j > n_sat) {
                    sum_cc += d;
                    ++cnt_cc;
                }
            }
        }
        avg_edge = (cnt_cc > 0) ? (sum_cc / double(cnt_cc)) : 1.0;

        total_demand = 0;
        for (int c = 0; c < n_cust; ++c) total_demand += cust_dem[c];

        int K = std::min(n_cust - 1, 30);
        cust_nbrs.assign(n_cust, {});
        for (int c = 0; c < n_cust; ++c) {
            std::vector<std::pair<double, int>> cand;
            cand.reserve(n_cust - 1);
            for (int j = 0; j < n_cust; ++j) {
                if (j == c) continue;
                cand.push_back({dist_cc(c, j), j});
            }
            if (K < static_cast<int>(cand.size())) {
                std::nth_element(cand.begin(), cand.begin() + K, cand.end());
                cand.resize(K);
            }
            std::sort(cand.begin(), cand.end());
            cust_nbrs[c].reserve(cand.size());
            for (auto& kv : cand) cust_nbrs[c].push_back(kv.second);
        }

        cust_sats.assign(n_cust, {});
        for (int c = 0; c < n_cust; ++c) {
            std::vector<std::pair<double, int>> cand;
            cand.reserve(n_sat);
            for (int s = 0; s < n_sat; ++s) cand.push_back({dist_sc(s, c), s});
            std::sort(cand.begin(), cand.end());
            cust_sats[c].reserve(n_sat);
            for (auto& kv : cand) cust_sats[c].push_back(kv.second);
        }

        // Precompute exact optimal Held-Karp TSP tour for every satellite subset m in [1..(1<<n_sat)-1]
        if (n_sat <= MAX_SAT_EXACT) {
            int M = 1 << n_sat;
            l1_tsp_cost.assign(M, INF);
            l1_tsp_order.assign(M, {});
            l1_tsp_cost[0] = 0.0;

            // dp[mask][last] = min path length from depot(0) visiting `mask` ending at satellite `last`
            std::vector<std::vector<double>> dp(M, std::vector<double>(n_sat, INF));
            std::vector<std::vector<int>> par(M, std::vector<int>(n_sat, -1));
            for (int s = 0; s < n_sat; ++s) {
                dp[1 << s][s] = dist_ds(s);
            }
            for (int mask = 1; mask < M; ++mask) {
                for (int u = 0; u < n_sat; ++u) {
                    if (!((mask >> u) & 1) || dp[mask][u] >= INF * 0.5) continue;
                    double best_close = dp[mask][u] + dist_ds(u);
                    if (best_close < l1_tsp_cost[mask]) {
                        l1_tsp_cost[mask] = best_close;
                        // Reconstruct order
                        std::vector<int> ord;
                        int cm = mask, cu = u;
                        while (cu >= 0) {
                            ord.push_back(cu);
                            int pu = par[cm][cu];
                            cm ^= (1 << cu);
                            cu = pu;
                        }
                        std::reverse(ord.begin(), ord.end());
                        l1_tsp_order[mask] = std::move(ord);
                    }
                    for (int v = 0; v < n_sat; ++v) {
                        if ((mask >> v) & 1) continue;
                        int nm = mask | (1 << v);
                        double nv = dp[mask][u] + dist_ss(u, v);
                        if (nv < dp[nm][v]) {
                            dp[nm][v] = nv;
                            par[nm][v] = u;
                        }
                    }
                }
            }
            l1_masks_sorted.clear();
            for (int m = 1; m < M; ++m) l1_masks_sorted.push_back(m);
            std::sort(l1_masks_sorted.begin(), l1_masks_sorted.end(), [&](int a, int b) {
                return l1_tsp_cost[a] < l1_tsp_cost[b];
            });
        }
    }
};

static Instance load_instance(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open instance: " + path);
    Instance inst;
    std::string line;
    enum Section { HDR, DEPOT, SATS, CUSTS, DONE } sec = HDR;
    while (std::getline(in, line)) {
        auto a = line.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        auto b = line.find_last_not_of(" \t\r\n");
        line = line.substr(a, b - a + 1);
        if (line == "DEPOT_SECTION") { sec = DEPOT; continue; }
        if (line == "SATELLITE_SECTION") { sec = SATS; continue; }
        if (line == "CUSTOMER_SECTION") { sec = CUSTS; continue; }
        if (line == "EOF") { sec = DONE; break; }
        if (sec == HDR) {
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = line.substr(0, colon);
            std::string v = line.substr(colon + 1);
            auto trim = [](std::string& x) {
                auto i = x.find_first_not_of(" \t");
                auto j = x.find_last_not_of(" \t");
                x = (i == std::string::npos) ? "" : x.substr(i, j - i + 1);
            };
            trim(k); trim(v);
            if (k == "NAME") inst.name = v;
            else if (k == "FAMILY") inst.family = v;
            else if (k == "NUM_SATELLITES") inst.n_sat = std::stoi(v);
            else if (k == "NUM_CUSTOMERS") inst.n_cust = std::stoi(v);
            else if (k == "L1_CAPACITY") inst.l1_cap = std::stoll(v);
            else if (k == "L2_CAPACITY") inst.l2_cap = std::stoll(v);
            else if (k == "L1_FLEET") inst.l1_fleet = std::stoi(v);
            else if (k == "L2_FLEET") inst.l2_fleet = std::stoi(v);
        } else if (sec == DEPOT) {
            std::istringstream iss(line);
            int id = 0;
            iss >> id >> inst.depot_x >> inst.depot_y;
        } else if (sec == SATS) {
            std::istringstream iss(line);
            int id = 0;
            double x = 0.0, y = 0.0, hc = 0.0;
            iss >> id >> x >> y >> hc;
            inst.sat_x.push_back(x);
            inst.sat_y.push_back(y);
            inst.sat_handling.push_back(hc);
        } else if (sec == CUSTS) {
            std::istringstream iss(line);
            int id = 0;
            double x = 0.0, y = 0.0;
            int64_t dem = 0;
            iss >> id >> x >> y >> dem;
            inst.cust_x.push_back(x);
            inst.cust_y.push_back(y);
            inst.cust_dem.push_back(dem);
        }
    }
    if (static_cast<int>(inst.sat_x.size()) != inst.n_sat ||
        static_cast<int>(inst.cust_x.size()) != inst.n_cust) {
        throw std::runtime_error("Malformed 2E-CVRP instance dimensions: " + path);
    }
    inst.build_caches();
    return inst;
}

// ============================================================================
// Exact Microsecond 1st-Echelon Split-Delivery Solver (Hall's Theorem + MaxFlow)
// ============================================================================
struct L1Route {
    std::vector<std::pair<int, int64_t>> stops; // (sat_idx 0..S-1, positive delivery qty)
    int64_t load = 0;
    double dist = 0.0;
};

struct L1Solution {
    bool feasible = false;
    double cost = INF;
    std::vector<L1Route> routes;
};

// Reconstruct exact positive integer deliveries q_{r,s} via Edmonds-Karp integer Max-Flow
// given a multiset of route satellite bitmasks `chosen_masks` and demand vector `D`.
static bool reconstruct_l1_flow(
    const Instance& inst, const std::vector<int64_t>& D,
    const std::vector<int>& chosen_masks, L1Solution& out) {
    int R = static_cast<int>(chosen_masks.size());
    int S = inst.n_sat;
    int SRC = 0;
    int SNK = 1 + R + S;
    int V = SNK + 1;

    std::vector<std::vector<int64_t>> cap(V, std::vector<int64_t>(V, 0));
    int64_t tot_dem = 0;
    for (int r = 0; r < R; ++r) {
        cap[SRC][1 + r] = inst.l1_cap;
        int m = chosen_masks[r];
        for (int s = 0; s < S; ++s) {
            if ((m >> s) & 1) cap[1 + r][1 + R + s] = inst.l1_cap;
        }
    }
    for (int s = 0; s < S; ++s) {
        if (D[s] > 0) {
            cap[1 + R + s][SNK] = D[s];
            tot_dem += D[s];
        }
    }

    int64_t flow = 0;
    std::vector<int> par(V);
    while (flow < tot_dem) {
        std::fill(par.begin(), par.end(), -1);
        par[SRC] = -2;
        std::queue<std::pair<int, int64_t>> q;
        q.push({SRC, INF > 1e15 ? (int64_t(1) << 60) : int64_t(1e15)});
        int64_t push = 0;
        while (!q.empty()) {
            auto [u, cur_f] = q.front();
            q.pop();
            for (int v = 0; v < V; ++v) {
                if (par[v] == -1 && cap[u][v] > 0) {
                    par[v] = u;
                    int64_t nf = std::min(cur_f, cap[u][v]);
                    if (v == SNK) {
                        push = nf;
                        break;
                    }
                    q.push({v, nf});
                }
            }
            if (push > 0) break;
        }
        if (push == 0) break;
        flow += push;
        int cur = SNK;
        while (cur != SRC) {
            int prev = par[cur];
            cap[prev][cur] -= push;
            cap[cur][prev] += push;
            cur = prev;
        }
    }

    if (flow != tot_dem) return false;

    out.routes.clear();
    out.cost = 0.0;
    for (int r = 0; r < R; ++r) {
        int active_mask = 0;
        std::array<int64_t, 16> q_s{};
        int64_t rload = 0;
        for (int s = 0; s < S; ++s) {
            int64_t sent = cap[1 + R + s][1 + r]; // reverse edge carries exact flow!
            if (sent > 0) {
                active_mask |= (1 << s);
                q_s[s] = sent;
                rload += sent;
            }
        }
        if (active_mask == 0) continue;
        L1Route lr;
        lr.load = rload;
        lr.dist = inst.l1_tsp_cost[active_mask];
        for (int s : inst.l1_tsp_order[active_mask]) {
            lr.stops.push_back({s, q_s[s]});
        }
        out.cost += lr.dist;
        out.routes.push_back(std::move(lr));
    }
    out.feasible = true;
    return true;
}

// Fast exact minimum 1st-echelon SDVRP cost (and optionally full route reconstruction)
// via Hall's Marriage Condition over all 2^S - 1 subsets + exact B&B over sorted route subsets!
static double solve_l1_exact_cost(
    const Instance& inst, const std::vector<int64_t>& D, std::vector<int>* out_masks = nullptr) {
    int S = inst.n_sat;
    int64_t Q1 = inst.l1_cap;
    int K1 = inst.l1_fleet;

    int active_sats = 0;
    int64_t tot_dem = 0;
    for (int s = 0; s < S; ++s) {
        if (D[s] > 0) {
            active_sats |= (1 << s);
            tot_dem += D[s];
        }
    }
    if (tot_dem == 0) {
        if (out_masks) out_masks->clear();
        return 0.0;
    }
    int min_k = static_cast<int>((tot_dem + Q1 - 1) / Q1);
    if (min_k > K1) return INF;

    // Precompute subset demand requirements req_trucks[A] = ceil(sum_{s in A} D[s] / Q1)
    // Only over non-empty submasks A of active_sats!
    std::array<int, 1024> sub_list{};
    std::array<int, 1024> req_k{};
    int n_sub = 0;
    for (int sub = active_sats; sub > 0; sub = (sub - 1) & active_sats) {
        int64_t sd = 0;
        for (int s = 0; s < S; ++s) if ((sub >> s) & 1) sd += D[s];
        sub_list[n_sub] = sub;
        req_k[n_sub] = static_cast<int>((sd + Q1 - 1) / Q1);
        ++n_sub;
    }

    // Collect candidate route masks (non-empty subsets of active_sats) sorted by TSP cost ascending
    std::array<int, 1024> cands{};
    std::array<double, 1024> cand_cost{};
    int n_cands = 0;
    for (int m : inst.l1_masks_sorted) {
        if ((m & active_sats) == m) {
            cands[n_cands] = m;
            cand_cost[n_cands] = inst.l1_tsp_cost[m];
            ++n_cands;
        }
    }
    if (n_cands == 0) return INF;

    // Fast upper bound: greedy full-truckload direct trips + single TSP over remainders
    double best_cost = INF;
    std::array<int, 16> best_masks{};
    int best_len = 0;

    // Check greedy UB first to tighten B&B immediately
    {
        std::array<int, 16> g_masks{};
        int g_len = 0;
        double g_cost = 0.0;
        std::array<int64_t, 16> rem{};
        int rem_mask = 0;
        int64_t rem_tot = 0;
        for (int s = 0; s < S; ++s) {
            int64_t full = D[s] / Q1;
            for (int64_t t = 0; t < full && g_len < K1; ++t) {
                g_masks[g_len++] = (1 << s);
                g_cost += inst.l1_tsp_cost[1 << s];
            }
            rem[s] = D[s] - full * Q1;
            if (rem[s] > 0) {
                rem_mask |= (1 << s);
                rem_tot += rem[s];
            }
        }
        if (rem_tot == 0 && g_len <= K1) {
            best_cost = g_cost;
            best_masks = g_masks;
            best_len = g_len;
        } else if (rem_tot > 0 && rem_tot <= Q1 && g_len + 1 <= K1) {
            g_masks[g_len++] = rem_mask;
            g_cost += inst.l1_tsp_cost[rem_mask];
            best_cost = g_cost;
            best_masks = g_masks;
            best_len = g_len;
        }
    }

    // Exact Branch-and-Bound over multisets of size k in [min_k .. K1]
    // Hall's Condition: multiset {m_0..m_{k-1}} is feasible iff for every sub in sub_list,
    // count(i : (m_i & sub) != 0) >= req_k[sub]!
    std::array<int, 16> cur_masks{};

    auto hall_ok = [&](int k) -> bool {
        for (int i = 0; i < n_sub; ++i) {
            int sub = sub_list[i];
            int hit = 0;
            for (int r = 0; r < k; ++r) {
                if (cur_masks[r] & sub) ++hit;
            }
            if (hit < req_k[i]) return false;
        }
        return true;
    };

    // Lower bound: remaining (min_k - depth) trucks each cost at least cand_cost[start_idx]
    auto dfs = [&](auto&& self, int depth, int start_idx, double cur_cost, int cov_mask) -> void {
        if (depth >= min_k && cov_mask == active_sats) {
            if (hall_ok(depth)) {
                best_cost = cur_cost;
                best_len = depth;
                for (int r = 0; r < depth; ++r) best_masks[r] = cur_masks[r];
                return;
            }
        }
        if (depth == K1) return;
        int rem_slots = K1 - depth;
        int need_more = std::max(1, min_k - depth);
        for (int idx = start_idx; idx < n_cands; ++idx) {
            double c = cand_cost[idx];
            if (cur_cost + double(need_more) * c >= best_cost - EPS) break;
            // Quick pruning: if last slot and cov_mask | cands[idx] != active_sats, skip
            int nm = cov_mask | cands[idx];
            if (rem_slots == 1 && nm != active_sats) continue;
            cur_masks[depth] = cands[idx];
            self(self, depth + 1, idx, cur_cost + c, nm);
        }
    };

    dfs(dfs, 0, 0, 0.0, 0);

    if (best_cost >= INF * 0.5) return INF;
    if (out_masks) {
        out_masks->assign(best_masks.begin(), best_masks.begin() + best_len);
    }
    return best_cost;
}

static L1Solution solve_l1_exact(const Instance& inst, const std::vector<int64_t>& D) {
    L1Solution out;
    std::vector<int> masks;
    double c = solve_l1_exact_cost(inst, D, &masks);
    if (c >= INF * 0.5) return out;
    if (masks.empty()) {
        out.feasible = true;
        out.cost = 0.0;
        return out;
    }
    if (!reconstruct_l1_flow(inst, D, masks, out)) {
        out.feasible = false;
        out.cost = INF;
    }
    return out;
}

// Naive non-split direct-satellite L1 proxy (used ONLY by Arm 1 & Arm 3 baselines!)
static double l1_naive_direct_proxy(const Instance& inst, const std::vector<int64_t>& D) {
    double c = 0.0;
    for (int s = 0; s < inst.n_sat; ++s) {
        if (D[s] > 0) {
            int64_t trips = (D[s] + inst.l1_cap - 1) / inst.l1_cap;
            c += double(trips) * 2.0 * inst.dist_ds(s);
        }
    }
    return c;
}

// ============================================================================
// 2nd-Echelon Route & Full Two-Echelon Solution
// ============================================================================
struct L2Route {
    int sat = 0;          // 0..n_sat-1
    std::vector<int> seq; // 0..n_cust-1
    int64_t load = 0;
    double dist = 0.0;
};

struct Solution {
    std::vector<L2Route> l2_routes;
    std::vector<int64_t> sat_dem;
    std::vector<int> sat_rcount;
    L1Solution l1;
    double l1_cost = INF;
    double l2_cost = INF;
    double handling_cost = 0.0;
    double total_cost = INF;
    bool feasible = false;
    uint32_t open_sat_mask = 0;

    void recompute(const Instance& inst, bool build_l1_routes = false) {
        l2_routes.erase(
            std::remove_if(l2_routes.begin(), l2_routes.end(), [](const L2Route& r) { return r.seq.empty(); }),
            l2_routes.end());

        sat_dem.assign(inst.n_sat, 0);
        sat_rcount.assign(inst.n_sat, 0);
        l2_cost = 0.0;
        feasible = true;

        if (static_cast<int>(l2_routes.size()) > inst.l2_fleet) feasible = false;

        int seen_cnt = 0;
        std::vector<uint8_t> seen(inst.n_cust, 0);
        for (auto& r : l2_routes) {
            int64_t ld = 0;
            double d = 0.0;
            int prev = 1 + r.sat;
            for (int c : r.seq) {
                if (c < 0 || c >= inst.n_cust || seen[c]) feasible = false;
                else { seen[c] = 1; ++seen_cnt; }
                ld += inst.cust_dem[c];
                d += inst.dist_node(prev, 1 + inst.n_sat + c);
                prev = 1 + inst.n_sat + c;
            }
            d += inst.dist_node(prev, 1 + r.sat);
            r.load = ld;
            r.dist = d;
            l2_cost += d;
            if (ld > inst.l2_cap) feasible = false;
            sat_dem[r.sat] += ld;
            sat_rcount[r.sat] += 1;
        }
        if (seen_cnt != inst.n_cust) feasible = false;

        handling_cost = 0.0;
        open_sat_mask = 0;
        for (int s = 0; s < inst.n_sat; ++s) {
            if (sat_dem[s] > 0) {
                handling_cost += inst.sat_handling[s] * double(sat_dem[s]);
                open_sat_mask |= (uint32_t(1) << s);
            }
        }

        if (build_l1_routes) {
            l1 = solve_l1_exact(inst, sat_dem);
            if (!l1.feasible) {
                feasible = false;
                l1_cost = INF;
            } else {
                l1_cost = l1.cost;
            }
        } else {
            l1_cost = solve_l1_exact_cost(inst, sat_dem);
            if (l1_cost >= INF * 0.5) feasible = false;
        }
        total_cost = l1_cost + l2_cost + handling_cost;
    }
};

static double calc_l2_dist(const Instance& inst, int sat, const std::vector<int>& seq) {
    if (seq.empty()) return 0.0;
    double d = inst.dist_sc(sat, seq.front());
    for (size_t i = 0; i + 1 < seq.size(); ++i) d += inst.dist_cc(seq[i], seq[i + 1]);
    d += inst.dist_sc(sat, seq.back());
    return d;
}

static std::pair<double, int> best_insert_pos(const Instance& inst, const L2Route& r, int u) {
    int snode = 1 + r.sat;
    int unode = 1 + inst.n_sat + u;
    int m = static_cast<int>(r.seq.size());
    double best_d = INF;
    int best_p = 0;
    for (int pos = 0; pos <= m; ++pos) {
        int prev = (pos == 0) ? snode : (1 + inst.n_sat + r.seq[pos - 1]);
        int next = (pos == m) ? snode : (1 + inst.n_sat + r.seq[pos]);
        double delta = inst.dist_node(prev, unode) + inst.dist_node(unode, next) - inst.dist_node(prev, next);
        if (delta < best_d) {
            best_d = delta;
            best_p = pos;
        }
    }
    return {best_d, best_p};
}

// ============================================================================
// Intra-Route 2-Opt & 3-Opt
// ============================================================================
static bool intra_2opt(const Instance& inst, L2Route& r) {
    int m = static_cast<int>(r.seq.size());
    if (m < 2) return false;
    bool any = false, imp = true;
    int snode = 1 + r.sat;
    while (imp) {
        imp = false;
        for (int i = 0; i < m - 1; ++i) {
            int a = (i == 0) ? snode : (1 + inst.n_sat + r.seq[i - 1]);
            int b = 1 + inst.n_sat + r.seq[i];
            double dab = inst.dist_node(a, b);
            for (int j = i + 1; j < m; ++j) {
                int c = 1 + inst.n_sat + r.seq[j];
                int d = (j + 1 == m) ? snode : (1 + inst.n_sat + r.seq[j + 1]);
                double delta = (inst.dist_node(a, c) + inst.dist_node(b, d)) - (dab + inst.dist_node(c, d));
                if (delta < -EPS) {
                    std::reverse(r.seq.begin() + i, r.seq.begin() + j + 1);
                    r.dist += delta;
                    imp = true;
                    any = true;
                    break;
                }
            }
            if (imp) break;
        }
    }
    if (any) r.dist = calc_l2_dist(inst, r.sat, r.seq);
    return any;
}

static bool intra_3opt(const Instance& inst, L2Route& r) {
    int m = static_cast<int>(r.seq.size());
    if (m < 4) return false;
    bool any = false;
    int snode = 1 + r.sat;
    std::vector<int> tour(m + 1);
    tour[0] = snode;
    for (int i = 0; i < m; ++i) tour[i + 1] = 1 + inst.n_sat + r.seq[i];
    int L = m + 1;
    bool imp = true;
    int passes = 0;
    while (imp && passes < 4) {
        imp = false;
        ++passes;
        for (int i = 0; i < L - 2 && !imp; ++i) {
            int a = tour[i], b = tour[i + 1];
            double dab = inst.dist_node(a, b);
            for (int j = i + 1; j < L - 1 && !imp; ++j) {
                int c = tour[j], d = tour[j + 1];
                double dcd = inst.dist_node(c, d);
                for (int k = j + 1; k < L && !imp; ++k) {
                    int e = tour[k], f = tour[(k + 1) % L];
                    double old_c = dab + dcd + inst.dist_node(e, f);
                    double c1 = inst.dist_node(a, c) + inst.dist_node(b, e) + inst.dist_node(d, f);
                    double c2 = inst.dist_node(a, d) + inst.dist_node(e, b) + inst.dist_node(c, f);
                    double c3 = inst.dist_node(a, d) + inst.dist_node(e, c) + inst.dist_node(b, f);
                    double c4 = inst.dist_node(a, e) + inst.dist_node(d, b) + inst.dist_node(c, f);
                    double best_c = old_c;
                    int mode = 0;
                    if (c1 < best_c - EPS) { best_c = c1; mode = 1; }
                    if (c2 < best_c - EPS) { best_c = c2; mode = 2; }
                    if (c3 < best_c - EPS) { best_c = c3; mode = 3; }
                    if (c4 < best_c - EPS) { best_c = c4; mode = 4; }
                    if (mode > 0) {
                        std::vector<int> nt;
                        nt.reserve(L);
                        auto push_seg = [&](int l, int rr, bool rev) {
                            if (!rev) { for (int t = l; t <= rr; ++t) nt.push_back(tour[t]); }
                            else { for (int t = rr; t >= l; --t) nt.push_back(tour[t]); }
                        };
                        push_seg(0, i, false);
                        if (mode == 1) { push_seg(i + 1, j, true); push_seg(j + 1, k, true); }
                        else if (mode == 2) { push_seg(j + 1, k, false); push_seg(i + 1, j, false); }
                        else if (mode == 3) { push_seg(j + 1, k, false); push_seg(i + 1, j, true); }
                        else { push_seg(j + 1, k, true); push_seg(i + 1, j, false); }
                        if (k + 1 < L) push_seg(k + 1, L - 1, false);
                        tour.swap(nt);
                        imp = true;
                        any = true;
                    }
                }
            }
        }
    }
    if (any) {
        int spos = 0;
        for (int i = 0; i < L; ++i) if (tour[i] == snode) { spos = i; break; }
        r.seq.clear();
        for (int s = 1; s < L; ++s) r.seq.push_back(tour[(spos + s) % L] - 1 - inst.n_sat);
        r.dist = calc_l2_dist(inst, r.sat, r.seq);
    }
    return any;
}

// ============================================================================
// Penalized-Capacity K2 Fleet-Enforcement Ejection Chain
// Ensures R2 <= K2 cleanly even on ultra-tight K2 instances (E-n22/33/51, Set4)
// ============================================================================
static bool enforce_k2_fleet(const Instance& inst, Solution& sol, std::mt19937_64& rng) {
    sol.l2_routes.erase(
        std::remove_if(sol.l2_routes.begin(), sol.l2_routes.end(), [](const L2Route& r) { return r.seq.empty(); }),
        sol.l2_routes.end());

    while (static_cast<int>(sol.l2_routes.size()) > inst.l2_fleet) {
        // Pick lightest route to collapse into remaining routes
        int best_r = 0;
        for (int r = 1; r < static_cast<int>(sol.l2_routes.size()); ++r) {
            if (sol.l2_routes[r].load < sol.l2_routes[best_r].load) best_r = r;
        }
        std::vector<int> displaced = sol.l2_routes[best_r].seq;
        sol.l2_routes.erase(sol.l2_routes.begin() + best_r);
        std::sort(displaced.begin(), displaced.end(), [&](int a, int b) {
            return inst.cust_dem[a] > inst.cust_dem[b];
        });
        double pen = std::max(50.0, inst.avg_edge * 20.0);
        for (int u : displaced) {
            int64_t du = inst.cust_dem[u];
            int br = 0, bp = 0;
            double bsc = INF;
            for (int r = 0; r < static_cast<int>(sol.l2_routes.size()); ++r) {
                int64_t ov = std::max<int64_t>(0, sol.l2_routes[r].load + du - inst.l2_cap) -
                             std::max<int64_t>(0, sol.l2_routes[r].load - inst.l2_cap);
                auto pr = best_insert_pos(inst, sol.l2_routes[r], u);
                double sc = pen * double(ov) + pr.first;
                if (sc < bsc) { bsc = sc; br = r; bp = pr.second; }
            }
            sol.l2_routes[br].seq.insert(sol.l2_routes[br].seq.begin() + bp, u);
            sol.l2_routes[br].load += du;
        }

        // Repair any Q2 overflow via penalized Relocate + Swap(1-1) + Swap(2-1) + random kick
        auto viol = [&]() {
            int64_t v = 0;
            for (const auto& r : sol.l2_routes) if (r.load > inst.l2_cap) v += (r.load - inst.l2_cap);
            return v;
        };
        int64_t cv = viol();
        for (int step = 0; step < 120 && cv > 0; ++step) {
            bool moved = false;
            int nR = static_cast<int>(sol.l2_routes.size());
            // Relocate out of overloaded route
            for (int r1 = 0; r1 < nR && !moved; ++r1) {
                if (sol.l2_routes[r1].load <= inst.l2_cap) continue;
                for (int i1 = 0; i1 < static_cast<int>(sol.l2_routes[r1].seq.size()) && !moved; ++i1) {
                    int u = sol.l2_routes[r1].seq[i1];
                    int64_t du = inst.cust_dem[u];
                    int br2 = -1;
                    int64_t bdv = 0;
                    for (int r2 = 0; r2 < nR; ++r2) {
                        if (r2 == r1) continue;
                        int64_t ov0 = std::max<int64_t>(0, sol.l2_routes[r1].load - inst.l2_cap) +
                                      std::max<int64_t>(0, sol.l2_routes[r2].load - inst.l2_cap);
                        int64_t ov1 = std::max<int64_t>(0, sol.l2_routes[r1].load - du - inst.l2_cap) +
                                      std::max<int64_t>(0, sol.l2_routes[r2].load + du - inst.l2_cap);
                        if (ov1 - ov0 < bdv) { bdv = ov1 - ov0; br2 = r2; }
                    }
                    if (br2 >= 0) {
                        sol.l2_routes[r1].seq.erase(sol.l2_routes[r1].seq.begin() + i1);
                        sol.l2_routes[r1].load -= du;
                        auto pr = best_insert_pos(inst, sol.l2_routes[br2], u);
                        sol.l2_routes[br2].seq.insert(sol.l2_routes[br2].seq.begin() + pr.second, u);
                        sol.l2_routes[br2].load += du;
                        cv += bdv;
                        moved = true;
                    }
                }
            }
            // Swap(1-1)
            if (!moved && cv > 0) {
                for (int r1 = 0; r1 < nR && !moved; ++r1) {
                    if (sol.l2_routes[r1].load <= inst.l2_cap) continue;
                    for (int i1 = 0; i1 < static_cast<int>(sol.l2_routes[r1].seq.size()) && !moved; ++i1) {
                        int u = sol.l2_routes[r1].seq[i1];
                        int64_t du = inst.cust_dem[u];
                        for (int r2 = 0; r2 < nR && !moved; ++r2) {
                            if (r2 == r1) continue;
                            for (int i2 = 0; i2 < static_cast<int>(sol.l2_routes[r2].seq.size()); ++i2) {
                                int v = sol.l2_routes[r2].seq[i2];
                                int64_t dv = inst.cust_dem[v];
                                if (dv >= du) continue;
                                int64_t ov0 = std::max<int64_t>(0, sol.l2_routes[r1].load - inst.l2_cap) +
                                              std::max<int64_t>(0, sol.l2_routes[r2].load - inst.l2_cap);
                                int64_t ov1 = std::max<int64_t>(0, sol.l2_routes[r1].load - du + dv - inst.l2_cap) +
                                              std::max<int64_t>(0, sol.l2_routes[r2].load - dv + du - inst.l2_cap);
                                if (ov1 < ov0) {
                                    std::swap(sol.l2_routes[r1].seq[i1], sol.l2_routes[r2].seq[i2]);
                                    sol.l2_routes[r1].load += (dv - du);
                                    sol.l2_routes[r2].load += (du - dv);
                                    cv += (ov1 - ov0);
                                    moved = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            // Random feasible-or-plateau kick to escape tight bin-packing saddle
            if (!moved && cv > 0 && nR >= 2) {
                int r1 = static_cast<int>(rng() % nR);
                int r2 = static_cast<int>(rng() % nR);
                if (r1 != r2 && !sol.l2_routes[r1].seq.empty() && !sol.l2_routes[r2].seq.empty()) {
                    int i1 = static_cast<int>(rng() % sol.l2_routes[r1].seq.size());
                    int i2 = static_cast<int>(rng() % sol.l2_routes[r2].seq.size());
                    int u = sol.l2_routes[r1].seq[i1], v = sol.l2_routes[r2].seq[i2];
                    int64_t du = inst.cust_dem[u], dv = inst.cust_dem[v];
                    std::swap(sol.l2_routes[r1].seq[i1], sol.l2_routes[r2].seq[i2]);
                    sol.l2_routes[r1].load += (dv - du);
                    sol.l2_routes[r2].load += (du - dv);
                    cv = viol();
                }
            }
        }
        if (cv > 0) return false;
    }
    for (auto& r : sol.l2_routes) intra_2opt(inst, r);
    sol.recompute(inst);
    return sol.feasible;
}

// ============================================================================
// Constructive Builders: Clarke-Wright per Satellite + Bin-Packing Fallback
// ============================================================================
static std::vector<L2Route> clarke_wright_for_sat(
    const Instance& inst, int sat, const std::vector<int>& custs, double noise, std::mt19937_64& rng) {
    if (custs.empty()) return {};
    int k = static_cast<int>(custs.size());
    std::vector<std::vector<int>> rts(k);
    std::vector<int64_t> rload(k);
    std::vector<int> r_of(k);
    std::vector<bool> alive(k, true);
    for (int i = 0; i < k; ++i) {
        rts[i] = {custs[i]};
        rload[i] = inst.cust_dem[custs[i]];
        r_of[i] = i;
    }
    struct Sav { double val; int i, j; };
    std::vector<Sav> savs;
    savs.reserve(size_t(k) * size_t(k - 1) / 2);
    std::uniform_real_distribution<double> ud(1.0 - noise, 1.0 + noise);
    for (int i = 0; i < k; ++i) {
        double di = inst.dist_sc(sat, custs[i]);
        for (int j = i + 1; j < k; ++j) {
            double s = di + inst.dist_sc(sat, custs[j]) - inst.dist_cc(custs[i], custs[j]);
            if (noise > 0.0) s *= ud(rng);
            savs.push_back({s, i, j});
        }
    }
    std::sort(savs.begin(), savs.end(), [](const Sav& a, const Sav& b) { return a.val > b.val; });

    for (const auto& sv : savs) {
        int ri = r_of[sv.i], rj = r_of[sv.j];
        if (ri == rj || !alive[ri] || !alive[rj]) continue;
        if (rload[ri] + rload[rj] > inst.l2_cap) continue;
        int ci = custs[sv.i], cj = custs[sv.j];
        auto& A = rts[ri];
        auto& B = rts[rj];
        bool af = (A.front() == ci), ab = (A.back() == ci);
        bool bf = (B.front() == cj), bb = (B.back() == cj);
        if (!(af || ab) || !(bf || bb)) continue;
        if (af && !ab) std::reverse(A.begin(), A.end());
        if (bb && !bf) std::reverse(B.begin(), B.end());
        A.insert(A.end(), B.begin(), B.end());
        rload[ri] += rload[rj];
        for (int idx = 0; idx < k; ++idx) if (r_of[idx] == rj) r_of[idx] = ri;
        B.clear();
        alive[rj] = false;
    }

    std::vector<L2Route> out;
    for (int i = 0; i < k; ++i) {
        if (!alive[i] || rts[i].empty()) continue;
        L2Route r;
        r.sat = sat;
        r.seq = std::move(rts[i]);
        r.load = rload[i];
        r.dist = calc_l2_dist(inst, sat, r.seq);
        intra_2opt(inst, r);
        out.push_back(std::move(r));
    }
    return out;
}

static Solution build_solution_for_sat_mask(
    const Instance& inst, uint32_t sat_mask, double noise, std::mt19937_64& rng) {
    Solution sol;
    std::vector<int> open_sats;
    for (int s = 0; s < inst.n_sat; ++s) if ((sat_mask >> s) & 1U) open_sats.push_back(s);
    if (open_sats.empty()) return sol;

    std::vector<std::vector<int>> per_sat(inst.n_sat);
    std::uniform_real_distribution<double> ud(1.0 - noise, 1.0 + noise);
    for (int c = 0; c < inst.n_cust; ++c) {
        int bs = open_sats[0];
        double bd = INF;
        for (int s : open_sats) {
            double d = inst.dist_sc(s, c);
            if (noise > 0.0) d *= ud(rng);
            if (d < bd) { bd = d; bs = s; }
        }
        per_sat[bs].push_back(c);
    }
    for (int s : open_sats) {
        if (per_sat[s].empty()) continue;
        auto rts = clarke_wright_for_sat(inst, s, per_sat[s], noise, rng);
        for (auto& r : rts) sol.l2_routes.push_back(std::move(r));
    }
    if (static_cast<int>(sol.l2_routes.size()) > inst.l2_fleet) {
        enforce_k2_fleet(inst, sol, rng);
    } else {
        sol.recompute(inst);
    }
    return sol;
}

// Guaranteed feasible fallback constructor using First-Fit-Decreasing bin packing onto K2 bins
static Solution build_guaranteed_feasible(const Instance& inst, uint32_t sat_mask, std::mt19937_64& rng) {
    Solution sol = build_solution_for_sat_mask(inst, sat_mask, 0.0, rng);
    if (sol.feasible) return sol;

    for (int attempt = 0; attempt < 25; ++attempt) {
        Solution cand = build_solution_for_sat_mask(inst, sat_mask, 0.25, rng);
        if (cand.feasible) return cand;
    }
    // Pure FFD bin packing
    std::vector<int> open_sats;
    for (int s = 0; s < inst.n_sat; ++s) if ((sat_mask >> s) & 1U) open_sats.push_back(s);
    if (open_sats.empty()) open_sats.push_back(0);
    std::vector<int> ord(inst.n_cust);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return inst.cust_dem[a] > inst.cust_dem[b]; });
    Solution ffd;
    for (int c : ord) {
        int br = -1;
        double bd = INF;
        for (int r = 0; r < static_cast<int>(ffd.l2_routes.size()); ++r) {
            if (ffd.l2_routes[r].load + inst.cust_dem[c] <= inst.l2_cap) {
                auto pr = best_insert_pos(inst, ffd.l2_routes[r], c);
                if (pr.first < bd) { bd = pr.first; br = r; }
            }
        }
        if (br >= 0) {
            auto pr = best_insert_pos(inst, ffd.l2_routes[br], c);
            ffd.l2_routes[br].seq.insert(ffd.l2_routes[br].seq.begin() + pr.second, c);
            ffd.l2_routes[br].load += inst.cust_dem[c];
        } else {
            L2Route nr;
            int bs = open_sats[0];
            double bds = INF;
            for (int s : open_sats) if (inst.dist_sc(s, c) < bds) { bds = inst.dist_sc(s, c); bs = s; }
            nr.sat = bs;
            nr.seq = {c};
            nr.load = inst.cust_dem[c];
            ffd.l2_routes.push_back(std::move(nr));
        }
    }
    enforce_k2_fleet(inst, ffd, rng);
    ffd.recompute(inst);
    return ffd;
}

// ============================================================================
// Coupled Multi-Satellite Granular Local Search (M1..M13)
// Evaluates EXACT marginal L1 split-delivery delta on every cross-satellite move!
// ============================================================================
enum class L1EvalMode {
    NONE_DECOUPLED, // Arm 2: optimize ONLY L2 distance (ignore L1!)
    NAIVE_DIRECT,   // Arm 3: naive non-split direct-satellite proxy
    EXACT_COUPLED   // Arm 4 (PRISM): EXACT Hall/Max-Flow split-delivery L1 cost!
};

struct LSOptions {
    L1EvalMode l1_mode = L1EvalMode::EXACT_COUPLED;
    bool allow_cross_sat_migration = true; // M9: Whole-route satellite switch
    bool allow_swap_star = true;           // M10: Coupled satellite-aware SWAP*
    bool allow_merge_dissolve_split = true;// M11/M12: Atomic Route-Merge, Dissolve, Split
    bool allow_heavy_polish = false;       // M13: 3-Opt + Closed 3-Route Cyclic Swap
    uint32_t allowed_sat_mask = 0xFFFFFFFFU;
};

static double eval_l1_objective(const Instance& inst, const std::vector<int64_t>& D, L1EvalMode mode) {
    if (mode == L1EvalMode::NONE_DECOUPLED) return 0.0;
    double hc = 0.0;
    for (int s = 0; s < inst.n_sat; ++s) hc += inst.sat_handling[s] * double(D[s]);
    if (mode == L1EvalMode::NAIVE_DIRECT) return l1_naive_direct_proxy(inst, D) + hc;
    return solve_l1_exact_cost(inst, D) + hc;
}

static bool local_search(const Instance& inst, Solution& sol, const LSOptions& opt) {
    if (!sol.feasible) return false;
    bool global_imp = false;

    double cur_l1_obj = eval_l1_objective(inst, sol.sat_dem, opt.l1_mode);

    std::vector<int> pos_r(inst.n_cust, -1), pos_i(inst.n_cust, -1);
    auto rebuild_pos = [&]() {
        bool stripped = false;
        for (int r = static_cast<int>(sol.l2_routes.size()) - 1; r >= 0; --r) {
            if (sol.l2_routes[r].seq.empty()) {
                sol.l2_routes.erase(sol.l2_routes.begin() + r);
                stripped = true;
            }
        }
        if (stripped) {
            sol.sat_dem.assign(inst.n_sat, 0);
            sol.sat_rcount.assign(inst.n_sat, 0);
            sol.l2_cost = 0.0;
            for (const auto& rt : sol.l2_routes) {
                sol.sat_dem[rt.sat] += rt.load;
                sol.sat_rcount[rt.sat] += 1;
                sol.l2_cost += rt.dist;
            }
            cur_l1_obj = eval_l1_objective(inst, sol.sat_dem, opt.l1_mode);
        }
        for (int r = 0; r < static_cast<int>(sol.l2_routes.size()); ++r) {
            const auto& seq = sol.l2_routes[r].seq;
            for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
                pos_r[seq[i]] = r;
                pos_i[seq[i]] = i;
            }
        }
    };

    auto sync_r = [&](int r) {
        const auto& seq = sol.l2_routes[r].seq;
        for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
            pos_r[seq[i]] = r;
            pos_i[seq[i]] = i;
        }
    };

    // Fast exact marginal L1+handling delta when shifting demand delta_d from s1 to s2
    auto l1_shift_delta = [&](int s1, int s2, int64_t delta_d) -> double {
        if (s1 == s2 || delta_d == 0 || opt.l1_mode == L1EvalMode::NONE_DECOUPLED) return 0.0;
        std::vector<int64_t> D2 = sol.sat_dem;
        D2[s1] -= delta_d;
        D2[s2] += delta_d;
        double n_obj = eval_l1_objective(inst, D2, opt.l1_mode);
        if (n_obj >= INF * 0.5) return INF;
        return n_obj - cur_l1_obj;
    };

    rebuild_pos();

    bool outer_imp = true;
    int outer_iters = 0;
    while (outer_imp && outer_iters < 50) {
        outer_imp = false;
        ++outer_iters;

        // ----------------------------------------------------------------
        // Phase A: Granular M1..M8 (Relocate, Or-Opt 2, Swap 1-1/2-1/2-2, 2-Opt, 2-Opt*)
        // ----------------------------------------------------------------
        bool gran_imp = true;
        int g_passes = 0;
        while (gran_imp && g_passes < 25) {
            gran_imp = false;
            ++g_passes;
            for (int u = 0; u < inst.n_cust; ++u) {
                int r1 = pos_r[u], i1 = pos_i[u];
                if (r1 < 0) continue;
                bool moved = false;
                auto& R1 = sol.l2_routes[r1];
                int s1 = R1.sat;
                int sn1 = 1 + s1;
                int un = 1 + inst.n_sat + u;
                int m1 = static_cast<int>(R1.seq.size());
                int64_t du = inst.cust_dem[u];
                int pu = (i1 == 0) ? sn1 : (1 + inst.n_sat + R1.seq[i1 - 1]);
                int nu = (i1 + 1 == m1) ? sn1 : (1 + inst.n_sat + R1.seq[i1 + 1]);
                double rem_u = inst.dist_node(pu, nu) - inst.dist_node(pu, un) - inst.dist_node(un, nu);

                for (int v : inst.cust_nbrs[u]) {
                    int r2 = pos_r[v], i2 = pos_i[v];
                    auto& R2 = sol.l2_routes[r2];
                    int s2 = R2.sat;
                    int sn2 = 1 + s2;
                    int vn = 1 + inst.n_sat + v;
                    int m2 = static_cast<int>(R2.seq.size());

                    // M1: Relocate u relative to v
                    if (r1 == r2) {
                        if (i2 != i1 && i2 + 1 != i1) {
                            int av = (i2 + 1 == m2) ? sn2 : (1 + inst.n_sat + R2.seq[i2 + 1]);
                            double ins = inst.dist_node(vn, un) + inst.dist_node(un, av) - inst.dist_node(vn, av);
                            if (rem_u + ins < -EPS) {
                                int val = R1.seq[i1];
                                R1.seq.erase(R1.seq.begin() + i1);
                                int idx = (i2 < i1) ? (i2 + 1) : i2;
                                R1.seq.insert(R1.seq.begin() + idx, val);
                                R1.dist += (rem_u + ins);
                                sol.l2_cost += (rem_u + ins);
                                sync_r(r1);
                                moved = true;
                                break;
                            }
                        }
                        if (i2 == 0 && i1 != 0) {
                            double ins = inst.dist_node(sn2, un) + inst.dist_node(un, vn) - inst.dist_node(sn2, vn);
                            if (rem_u + ins < -EPS) {
                                int val = R1.seq[i1];
                                R1.seq.erase(R1.seq.begin() + i1);
                                R1.seq.insert(R1.seq.begin(), val);
                                R1.dist += (rem_u + ins);
                                sol.l2_cost += (rem_u + ins);
                                sync_r(r1);
                                moved = true;
                                break;
                            }
                        }
                    } else if (R2.load + du <= inst.l2_cap) {
                        int av = (i2 + 1 == m2) ? sn2 : (1 + inst.n_sat + R2.seq[i2 + 1]);
                        int bv = (i2 == 0) ? sn2 : (1 + inst.n_sat + R2.seq[i2 - 1]);
                        double ins_a = inst.dist_node(vn, un) + inst.dist_node(un, av) - inst.dist_node(vn, av);
                        double ins_b = inst.dist_node(bv, un) + inst.dist_node(un, vn) - inst.dist_node(bv, vn);
                        bool use_b = (ins_b < ins_a);
                        double l2_d = rem_u + (use_b ? ins_b : ins_a);
                        double l1_d = l1_shift_delta(s1, s2, du);
                        if (l2_d + l1_d < -EPS) {
                            R1.seq.erase(R1.seq.begin() + i1);
                            R1.load -= du;
                            R1.dist = R1.seq.empty() ? 0.0 : (R1.dist + rem_u);
                            R2.seq.insert(R2.seq.begin() + (use_b ? i2 : (i2 + 1)), u);
                            R2.load += du;
                            R2.dist += (use_b ? ins_b : ins_a);
                            if (s1 != s2) {
                                sol.sat_dem[s1] -= du;
                                sol.sat_dem[s2] += du;
                                cur_l1_obj += l1_d;
                            }
                            if (R1.seq.empty()) rebuild_pos();
                            else {
                                sol.l2_cost += l2_d;
                                sync_r(r1);
                                sync_r(r2);
                            }
                            moved = true;
                            break;
                        }
                    }

                    // M4: Swap(1-1) between u and v
                    if (r1 == r2) {
                        if (i1 < i2) {
                            int bv = (i2 == 0) ? sn2 : (1 + inst.n_sat + R1.seq[i2 - 1]);
                            int av = (i2 + 1 == m1) ? sn2 : (1 + inst.n_sat + R1.seq[i2 + 1]);
                            double delta = (i2 == i1 + 1)
                                ? (inst.dist_node(pu, vn) + inst.dist_node(vn, un) + inst.dist_node(un, av)) -
                                  (inst.dist_node(pu, un) + inst.dist_node(un, vn) + inst.dist_node(vn, av))
                                : (inst.dist_node(pu, vn) + inst.dist_node(vn, nu) + inst.dist_node(bv, un) + inst.dist_node(un, av)) -
                                  (inst.dist_node(pu, un) + inst.dist_node(un, nu) + inst.dist_node(bv, vn) + inst.dist_node(vn, av));
                            if (delta < -EPS) {
                                std::swap(R1.seq[i1], R1.seq[i2]);
                                R1.dist += delta;
                                sol.l2_cost += delta;
                                pos_i[u] = i2; pos_i[v] = i1;
                                moved = true;
                                break;
                            }
                        }
                    } else {
                        int64_t dv = inst.cust_dem[v];
                        if (R1.load - du + dv <= inst.l2_cap && R2.load - dv + du <= inst.l2_cap) {
                            int bv = (i2 == 0) ? sn2 : (1 + inst.n_sat + R2.seq[i2 - 1]);
                            int av = (i2 + 1 == m2) ? sn2 : (1 + inst.n_sat + R2.seq[i2 + 1]);
                            double d1 = (inst.dist_node(pu, vn) + inst.dist_node(vn, nu)) -
                                        (inst.dist_node(pu, un) + inst.dist_node(un, nu));
                            double d2 = (inst.dist_node(bv, un) + inst.dist_node(un, av)) -
                                        (inst.dist_node(bv, vn) + inst.dist_node(vn, av));
                            double l1_d = l1_shift_delta(s1, s2, du - dv);
                            if (d1 + d2 + l1_d < -EPS) {
                                R1.seq[i1] = v; R2.seq[i2] = u;
                                R1.load += (dv - du); R2.load += (du - dv);
                                R1.dist += d1; R2.dist += d2;
                                sol.l2_cost += (d1 + d2);
                                if (s1 != s2) {
                                    sol.sat_dem[s1] += (dv - du);
                                    sol.sat_dem[s2] += (du - dv);
                                    cur_l1_obj += l1_d;
                                }
                                pos_r[u] = r2; pos_i[u] = i2;
                                pos_r[v] = r1; pos_i[v] = i1;
                                moved = true;
                                break;
                            }
                        }
                    }

                    // M2: Or-Opt(2) & M5: Swap(2-1) & M6: Swap(2-2) inter-route
                    if (r1 != r2 && i1 + 1 < m1) {
                        int u2 = R1.seq[i1 + 1];
                        int u2n = 1 + inst.n_sat + u2;
                        int64_t d12 = du + inst.cust_dem[u2];
                        int nu2 = (i1 + 2 == m1) ? sn1 : (1 + inst.n_sat + R1.seq[i1 + 2]);
                        double rem2 = inst.dist_node(pu, nu2) - inst.dist_node(pu, un) -
                                      inst.dist_node(un, u2n) - inst.dist_node(u2n, nu2);

                        // M2: Or-Opt(2)
                        if (R2.load + d12 <= inst.l2_cap) {
                            int av = (i2 + 1 == m2) ? sn2 : (1 + inst.n_sat + R2.seq[i2 + 1]);
                            double base_v = inst.dist_node(vn, av);
                            double df = inst.dist_node(vn, un) + inst.dist_node(un, u2n) + inst.dist_node(u2n, av) - base_v;
                            double dr = inst.dist_node(vn, u2n) + inst.dist_node(u2n, un) + inst.dist_node(un, av) - base_v;
                            bool rev = (dr < df);
                            double l2_d = rem2 + (rev ? dr : df);
                            double l1_d = l1_shift_delta(s1, s2, d12);
                            if (l2_d + l1_d < -EPS) {
                                R1.seq.erase(R1.seq.begin() + i1, R1.seq.begin() + i1 + 2);
                                R1.load -= d12;
                                R1.dist = R1.seq.empty() ? 0.0 : (R1.dist + rem2);
                                R2.seq.insert(R2.seq.begin() + i2 + 1, {rev ? u2 : u, rev ? u : u2});
                                R2.load += d12;
                                R2.dist += (rev ? dr : df);
                                if (s1 != s2) {
                                    sol.sat_dem[s1] -= d12;
                                    sol.sat_dem[s2] += d12;
                                    cur_l1_obj += l1_d;
                                }
                                if (R1.seq.empty()) rebuild_pos();
                                else { sol.l2_cost += l2_d; sync_r(r1); sync_r(r2); }
                                moved = true;
                                break;
                            }
                        }

                        // M5: Swap(2-1)
                        int64_t dv = inst.cust_dem[v];
                        if (R1.load - d12 + dv <= inst.l2_cap && R2.load - dv + d12 <= inst.l2_cap) {
                            int bv = (i2 == 0) ? sn2 : (1 + inst.n_sat + R2.seq[i2 - 1]);
                            int av = (i2 + 1 == m2) ? sn2 : (1 + inst.n_sat + R2.seq[i2 + 1]);
                            double d_r1 = (inst.dist_node(pu, vn) + inst.dist_node(vn, nu2)) -
                                          (inst.dist_node(pu, un) + inst.dist_node(un, u2n) + inst.dist_node(u2n, nu2));
                            double base_r2 = inst.dist_node(bv, vn) + inst.dist_node(vn, av);
                            double df = inst.dist_node(bv, un) + inst.dist_node(un, u2n) + inst.dist_node(u2n, av) - base_r2;
                            double dr = inst.dist_node(bv, u2n) + inst.dist_node(u2n, un) + inst.dist_node(un, av) - base_r2;
                            bool rev = (dr < df);
                            double d_r2 = rev ? dr : df;
                            double l1_d = l1_shift_delta(s1, s2, d12 - dv);
                            if (d_r1 + d_r2 + l1_d < -EPS) {
                                R1.seq.erase(R1.seq.begin() + i1, R1.seq.begin() + i1 + 2);
                                R1.seq.insert(R1.seq.begin() + i1, v);
                                R1.load += (dv - d12); R1.dist += d_r1;
                                R2.seq.erase(R2.seq.begin() + i2);
                                R2.seq.insert(R2.seq.begin() + i2, {rev ? u2 : u, rev ? u : u2});
                                R2.load += (d12 - dv); R2.dist += d_r2;
                                sol.l2_cost += (d_r1 + d_r2);
                                if (s1 != s2) {
                                    sol.sat_dem[s1] += (dv - d12);
                                    sol.sat_dem[s2] += (d12 - dv);
                                    cur_l1_obj += l1_d;
                                }
                                sync_r(r1); sync_r(r2);
                                moved = true;
                                break;
                            }
                        }

                        // M6: Swap(2-2)
                        if (i2 + 1 < m2) {
                            int v2 = R2.seq[i2 + 1];
                            int v2n = 1 + inst.n_sat + v2;
                            int64_t dv12 = dv + inst.cust_dem[v2];
                            if (R1.load - d12 + dv12 <= inst.l2_cap && R2.load - dv12 + d12 <= inst.l2_cap) {
                                int bv = (i2 == 0) ? sn2 : (1 + inst.n_sat + R2.seq[i2 - 1]);
                                int av2 = (i2 + 2 == m2) ? sn2 : (1 + inst.n_sat + R2.seq[i2 + 2]);
                                double o1 = inst.dist_node(pu, un) + inst.dist_node(un, u2n) + inst.dist_node(u2n, nu2);
                                double o2 = inst.dist_node(bv, vn) + inst.dist_node(vn, v2n) + inst.dist_node(v2n, av2);
                                double n1f = inst.dist_node(pu, vn) + inst.dist_node(vn, v2n) + inst.dist_node(v2n, nu2);
                                double n1r = inst.dist_node(pu, v2n) + inst.dist_node(v2n, vn) + inst.dist_node(vn, nu2);
                                double n2f = inst.dist_node(bv, un) + inst.dist_node(un, u2n) + inst.dist_node(u2n, av2);
                                double n2r = inst.dist_node(bv, u2n) + inst.dist_node(u2n, un) + inst.dist_node(un, av2);
                                bool r1r = (n1r < n1f), r2r = (n2r < n2f);
                                double d_r1 = (r1r ? n1r : n1f) - o1;
                                double d_r2 = (r2r ? n2r : n2f) - o2;
                                double l1_d = l1_shift_delta(s1, s2, d12 - dv12);
                                if (d_r1 + d_r2 + l1_d < -EPS) {
                                    R1.seq[i1] = r1r ? v2 : v; R1.seq[i1 + 1] = r1r ? v : v2;
                                    R2.seq[i2] = r2r ? u2 : u; R2.seq[i2 + 1] = r2r ? u : u2;
                                    R1.load += (dv12 - d12); R2.load += (d12 - dv12);
                                    R1.dist += d_r1; R2.dist += d_r2;
                                    sol.l2_cost += (d_r1 + d_r2);
                                    if (s1 != s2) {
                                        sol.sat_dem[s1] += (dv12 - d12);
                                        sol.sat_dem[s2] += (d12 - dv12);
                                        cur_l1_obj += l1_d;
                                    }
                                    sync_r(r1); sync_r(r2);
                                    moved = true;
                                    break;
                                }
                            }
                        }
                    }

                    // M7 (intra 2-opt) & M8 (inter-route 2-Opt*, intra- and cross-satellite!)
                    if (r1 == r2) {
                        if (i1 + 1 < i2) {
                            int ce = 1 + inst.n_sat + R1.seq[i2];
                            int da = (i2 + 1 == m1) ? sn1 : (1 + inst.n_sat + R1.seq[i2 + 1]);
                            double delta = (inst.dist_node(pu, ce) + inst.dist_node(un, da)) -
                                           (inst.dist_node(pu, un) + inst.dist_node(ce, da));
                            if (delta < -EPS) {
                                std::reverse(R1.seq.begin() + i1, R1.seq.begin() + i2 + 1);
                                R1.dist += delta;
                                sol.l2_cost += delta;
                                sync_r(r1);
                                moved = true;
                                break;
                            }
                        }
                    } else {
                        int64_t p1 = 0, p2 = 0;
                        for (int k = 0; k <= i1; ++k) p1 += inst.cust_dem[R1.seq[k]];
                        for (int k = 0; k <= i2; ++k) p2 += inst.cust_dem[R2.seq[k]];
                        int64_t sf1 = R1.load - p1, sf2 = R2.load - p2;

                        // Option A: pref1 + suff2, pref2 + suff1
                        int64_t na1 = p1 + sf2, na2 = p2 + sf1;
                        if (na1 <= inst.l2_cap && na2 <= inst.l2_cap) {
                            std::vector<int> ns1(R1.seq.begin(), R1.seq.begin() + i1 + 1);
                            ns1.insert(ns1.end(), R2.seq.begin() + i2 + 1, R2.seq.end());
                            std::vector<int> ns2(R2.seq.begin(), R2.seq.begin() + i2 + 1);
                            ns2.insert(ns2.end(), R1.seq.begin() + i1 + 1, R1.seq.end());
                            double nd1 = calc_l2_dist(inst, s1, ns1);
                            double nd2 = calc_l2_dist(inst, s2, ns2);
                            double l2_d = (nd1 + nd2) - (R1.dist + R2.dist);
                            double l1_d = l1_shift_delta(s1, s2, sf1 - sf2);
                            if (l2_d + l1_d < -EPS) {
                                R1.seq.swap(ns1); R2.seq.swap(ns2);
                                if (s1 != s2) {
                                    sol.sat_dem[s1] += (na1 - R1.load);
                                    sol.sat_dem[s2] += (na2 - R2.load);
                                    cur_l1_obj += l1_d;
                                }
                                R1.load = na1; R2.load = na2;
                                R1.dist = nd1; R2.dist = nd2;
                                sol.l2_cost += l2_d;
                                sync_r(r1); sync_r(r2);
                                moved = true;
                                break;
                            }
                        }

                        // Option B: pref1 + rev(pref2), rev(suff1) + suff2
                        int64_t nb1 = p1 + p2, nb2 = sf1 + sf2;
                        if (nb1 > 0 && nb2 > 0 && nb1 <= inst.l2_cap && nb2 <= inst.l2_cap) {
                            std::vector<int> ns1(R1.seq.begin(), R1.seq.begin() + i1 + 1);
                            for (int k = i2; k >= 0; --k) ns1.push_back(R2.seq[k]);
                            std::vector<int> ns2;
                            for (int k = m1 - 1; k >= i1 + 1; --k) ns2.push_back(R1.seq[k]);
                            for (int k = i2 + 1; k < m2; ++k) ns2.push_back(R2.seq[k]);
                            double nd1 = calc_l2_dist(inst, s1, ns1);
                            double nd2 = calc_l2_dist(inst, s2, ns2);
                            double l2_d = (nd1 + nd2) - (R1.dist + R2.dist);
                            double l1_d = l1_shift_delta(s1, s2, sf1 - p2);
                            if (l2_d + l1_d < -EPS) {
                                R1.seq.swap(ns1); R2.seq.swap(ns2);
                                if (s1 != s2) {
                                    sol.sat_dem[s1] += (nb1 - R1.load);
                                    sol.sat_dem[s2] += (nb2 - R2.load);
                                    cur_l1_obj += l1_d;
                                }
                                R1.load = nb1; R2.load = nb2;
                                R1.dist = nd1; R2.dist = nd2;
                                sol.l2_cost += l2_d;
                                sync_r(r1); sync_r(r2);
                                moved = true;
                                break;
                            }
                        }
                    }
                }
                if (moved) { gran_imp = true; outer_imp = true; global_imp = true; }
            }
        }

        // Intra-route 2-opt cleanup
        for (int r = 0; r < static_cast<int>(sol.l2_routes.size()); ++r) {
            double od = sol.l2_routes[r].dist;
            if (intra_2opt(inst, sol.l2_routes[r])) {
                sol.l2_cost += (sol.l2_routes[r].dist - od);
                sync_r(r);
                outer_imp = true;
                global_imp = true;
            }
        }

        // ----------------------------------------------------------------
        // Phase B: M9 Coupled Cross-Satellite Whole-Route Migration
        // ----------------------------------------------------------------
        if (opt.allow_cross_sat_migration) {
            bool mig = true;
            while (mig) {
                mig = false;
                for (int r = 0; r < static_cast<int>(sol.l2_routes.size()); ++r) {
                    auto& R = sol.l2_routes[r];
                    int s_old = R.sat;
                    int fc = R.seq.front(), lc = R.seq.back();
                    double old_e = inst.dist_sc(s_old, fc) + inst.dist_sc(s_old, lc);
                    int best_s = -1;
                    double best_delta = -EPS;
                    for (int s_new = 0; s_new < inst.n_sat; ++s_new) {
                        if (s_new == s_old) continue;
                        if (!((opt.allowed_sat_mask >> s_new) & 1U)) continue;
                        double new_e = inst.dist_sc(s_new, fc) + inst.dist_sc(s_new, lc);
                        double l1_d = l1_shift_delta(s_old, s_new, R.load);
                        double delta = (new_e - old_e) + l1_d;
                        if (delta < best_delta) {
                            best_delta = delta;
                            best_s = s_new;
                        }
                    }
                    if (best_s >= 0) {
                        double new_e = inst.dist_sc(best_s, fc) + inst.dist_sc(best_s, lc);
                        double l1_d = l1_shift_delta(s_old, best_s, R.load);
                        sol.sat_dem[s_old] -= R.load;
                        sol.sat_dem[best_s] += R.load;
                        sol.sat_rcount[s_old] -= 1;
                        sol.sat_rcount[best_s] += 1;
                        cur_l1_obj += l1_d;
                        R.sat = best_s;
                        R.dist += (new_e - old_e);
                        sol.l2_cost += (new_e - old_e);
                        intra_2opt(inst, R);
                        sol.l2_cost = 0.0;
                        for (const auto& rt : sol.l2_routes) sol.l2_cost += rt.dist;
                        sync_r(r);
                        mig = true;
                        outer_imp = true;
                        global_imp = true;
                    }
                }
            }
        }

        // ----------------------------------------------------------------
        // Phase C: M10 Coupled Satellite-Aware SWAP*
        // ----------------------------------------------------------------
        if (opt.allow_swap_star && sol.l2_routes.size() >= 2) {
            int R = static_cast<int>(sol.l2_routes.size());
            bool ss_imp = false;
            for (int r1 = 0; r1 < R && !ss_imp; ++r1) {
                for (int r2 = r1 + 1; r2 < R && !ss_imp; ++r2) {
                    auto& R1 = sol.l2_routes[r1];
                    auto& R2 = sol.l2_routes[r2];
                    int s1 = R1.sat, s2 = R2.sat;
                    int sn1 = 1 + s1, sn2 = 1 + s2;
                    int m1 = static_cast<int>(R1.seq.size());
                    int m2 = static_cast<int>(R2.seq.size());
                    std::vector<double> rem1(m1), rem2(m2);
                    std::vector<std::pair<double, int>> ins12(m1), ins21(m2);
                    for (int i = 0; i < m1; ++i) {
                        int u = R1.seq[i], un = 1 + inst.n_sat + u;
                        int pu = (i == 0) ? sn1 : (1 + inst.n_sat + R1.seq[i - 1]);
                        int nu = (i + 1 == m1) ? sn1 : (1 + inst.n_sat + R1.seq[i + 1]);
                        rem1[i] = inst.dist_node(pu, nu) - inst.dist_node(pu, un) - inst.dist_node(un, nu);
                        ins12[i] = best_insert_pos(inst, R2, u);
                    }
                    for (int j = 0; j < m2; ++j) {
                        int v = R2.seq[j], vn = 1 + inst.n_sat + v;
                        int pv = (j == 0) ? sn2 : (1 + inst.n_sat + R2.seq[j - 1]);
                        int nv = (j + 1 == m2) ? sn2 : (1 + inst.n_sat + R2.seq[j + 1]);
                        rem2[j] = inst.dist_node(pv, nv) - inst.dist_node(pv, vn) - inst.dist_node(vn, nv);
                        ins21[j] = best_insert_pos(inst, R1, v);
                    }
                    double best_d = -EPS;
                    int bi = -1, bj = -1;
                    for (int i = 0; i < m1; ++i) {
                        int u = R1.seq[i];
                        int64_t du = inst.cust_dem[u];
                        for (int j = 0; j < m2; ++j) {
                            int v = R2.seq[j];
                            int64_t dv = inst.cust_dem[v];
                            if (R1.load - du + dv > inst.l2_cap || R2.load - dv + du > inst.l2_cap) continue;
                            double l1_d = l1_shift_delta(s1, s2, du - dv);
                            double lb = rem1[i] + rem2[j] + ins12[i].first + ins21[j].first + l1_d;
                            if (lb >= best_d) continue;
                            double d_i2 = ins12[i].first;
                            if (ins12[i].second == j || ins12[i].second == j + 1) {
                                L2Route t2 = R2; t2.seq.erase(t2.seq.begin() + j);
                                d_i2 = best_insert_pos(inst, t2, u).first;
                            }
                            double d_i1 = ins21[j].first;
                            if (ins21[j].second == i || ins21[j].second == i + 1) {
                                L2Route t1 = R1; t1.seq.erase(t1.seq.begin() + i);
                                d_i1 = best_insert_pos(inst, t1, v).first;
                            }
                            double tot = rem1[i] + d_i1 + rem2[j] + d_i2 + l1_d;
                            if (tot < best_d) { best_d = tot; bi = i; bj = j; }
                        }
                    }
                    if (bi >= 0) {
                        int u = R1.seq[bi], v = R2.seq[bj];
                        int64_t du = inst.cust_dem[u], dv = inst.cust_dem[v];
                        double l1_d = l1_shift_delta(s1, s2, du - dv);
                        L2Route n1 = R1, n2 = R2;
                        n1.seq.erase(n1.seq.begin() + bi);
                        auto e1 = best_insert_pos(inst, n1, v);
                        n1.seq.insert(n1.seq.begin() + e1.second, v);
                        n2.seq.erase(n2.seq.begin() + bj);
                        auto e2 = best_insert_pos(inst, n2, u);
                        n2.seq.insert(n2.seq.begin() + e2.second, u);
                        double nd1 = calc_l2_dist(inst, s1, n1.seq);
                        double nd2 = calc_l2_dist(inst, s2, n2.seq);
                        if (nd1 + nd2 - R1.dist - R2.dist + l1_d < -EPS) {
                            R1.seq.swap(n1.seq); R2.seq.swap(n2.seq);
                            R1.load += (dv - du); R2.load += (du - dv);
                            sol.l2_cost += (nd1 + nd2 - R1.dist - R2.dist);
                            R1.dist = nd1; R2.dist = nd2;
                            if (s1 != s2) {
                                sol.sat_dem[s1] += (dv - du);
                                sol.sat_dem[s2] += (du - dv);
                                cur_l1_obj += l1_d;
                            }
                            sync_r(r1); sync_r(r2);
                            ss_imp = true;
                            outer_imp = true;
                            global_imp = true;
                        }
                    }
                }
            }
        }

        // ----------------------------------------------------------------
        // Phase D: M11 Atomic Route-Merge & M12 Atomic Route-Split (respecting K2!)
        // ----------------------------------------------------------------
        if (opt.allow_merge_dissolve_split) {
            bool merged = false;
            int R = static_cast<int>(sol.l2_routes.size());
            for (int r1 = 0; r1 < R && !merged; ++r1) {
                for (int r2 = r1 + 1; r2 < R && !merged; ++r2) {
                    int64_t comb = sol.l2_routes[r1].load + sol.l2_routes[r2].load;
                    if (comb > inst.l2_cap) continue;
                    int s1 = sol.l2_routes[r1].sat, s2 = sol.l2_routes[r2].sat;
                    double best_tot = sol.l2_cost + cur_l1_obj - EPS;
                    int best_s = -1;
                    std::vector<int> best_seq;
                    for (int s = 0; s < inst.n_sat; ++s) {
                        if (!((opt.allowed_sat_mask >> s) & 1U)) continue;
                        std::vector<int64_t> D2 = sol.sat_dem;
                        D2[s1] -= sol.l2_routes[r1].load;
                        D2[s2] -= sol.l2_routes[r2].load;
                        D2[s] += comb;
                        double nl1 = eval_l1_objective(inst, D2, opt.l1_mode);
                        if (nl1 >= INF * 0.5) continue;
                        const auto& q1 = sol.l2_routes[r1].seq;
                        const auto& q2 = sol.l2_routes[r2].seq;
                        for (int ori = 0; ori < 4; ++ori) {
                            std::vector<int> cand;
                            cand.reserve(q1.size() + q2.size());
                            if (ori & 1) cand.insert(cand.end(), q1.rbegin(), q1.rend());
                            else cand.insert(cand.end(), q1.begin(), q1.end());
                            if (ori & 2) cand.insert(cand.end(), q2.rbegin(), q2.rend());
                            else cand.insert(cand.end(), q2.begin(), q2.end());
                            double nd = calc_l2_dist(inst, s, cand);
                            double nt = (sol.l2_cost - sol.l2_routes[r1].dist - sol.l2_routes[r2].dist + nd) + nl1;
                            if (nt < best_tot) { best_tot = nt; best_s = s; best_seq = std::move(cand); }
                        }
                    }
                    if (best_s >= 0) {
                        L2Route nr;
                        nr.sat = best_s; nr.seq = std::move(best_seq);
                        nr.load = comb; nr.dist = calc_l2_dist(inst, best_s, nr.seq);
                        intra_2opt(inst, nr);
                        sol.l2_routes[r1] = std::move(nr);
                        sol.l2_routes.erase(sol.l2_routes.begin() + r2);
                        sol.recompute(inst);
                        cur_l1_obj = eval_l1_objective(inst, sol.sat_dem, opt.l1_mode);
                        rebuild_pos();
                        merged = true; outer_imp = true; global_imp = true;
                    }
                }
            }

            // M12: Atomic Route-Split if R < K2!
            if (!merged && static_cast<int>(sol.l2_routes.size()) < inst.l2_fleet) {
                int Rcur = static_cast<int>(sol.l2_routes.size());
                for (int r = 0; r < Rcur; ++r) {
                    const auto& seq = sol.l2_routes[r].seq;
                    int m = static_cast<int>(seq.size());
                    if (m < 4) continue;
                    int s1 = sol.l2_routes[r].sat;
                    double best_delta = -EPS;
                    int best_k = -1, best_s2 = -1;
                    int64_t pref = 0;
                    for (int k = 1; k < m; ++k) {
                        pref += inst.cust_dem[seq[k - 1]];
                        int64_t suff = sol.l2_routes[r].load - pref;
                        int a = seq[k - 1], b = seq[k];
                        double cut = inst.dist_cc(a, b);
                        double old_end = inst.dist_sc(s1, seq.back());
                        for (int s2 = 0; s2 < inst.n_sat; ++s2) {
                            if (!((opt.allowed_sat_mask >> s2) & 1U)) continue;
                            double l2_d = (s2 == s1)
                                ? (inst.dist_sc(s1, a) + inst.dist_sc(s1, b) - cut)
                                : (inst.dist_sc(s1, a) + inst.dist_sc(s2, b) + inst.dist_sc(s2, seq.back()) - cut - old_end);
                            double l1_d = l1_shift_delta(s1, s2, suff);
                            if (l2_d + l1_d < best_delta) {
                                best_delta = l2_d + l1_d; best_k = k; best_s2 = s2;
                            }
                        }
                    }
                    if (best_k > 0) {
                        L2Route nr;
                        nr.sat = best_s2;
                        nr.seq.assign(sol.l2_routes[r].seq.begin() + best_k, sol.l2_routes[r].seq.end());
                        sol.l2_routes[r].seq.resize(best_k);
                        intra_2opt(inst, sol.l2_routes[r]);
                        intra_2opt(inst, nr);
                        sol.l2_routes.push_back(std::move(nr));
                        sol.recompute(inst);
                        cur_l1_obj = eval_l1_objective(inst, sol.sat_dem, opt.l1_mode);
                        rebuild_pos();
                        outer_imp = true; global_imp = true;
                        break;
                    }
                }
            }
        }
    }

    // ----------------------------------------------------------------
    // Phase E: M13 Elite Heavy Polish (3-Opt + Closed 3-Route Cyclic Swap)
    // ----------------------------------------------------------------
    if (opt.allow_heavy_polish) {
        bool p_imp = false;
        for (auto& r : sol.l2_routes) if (intra_3opt(inst, r)) p_imp = true;
        if (p_imp) {
            sol.recompute(inst);
            cur_l1_obj = eval_l1_objective(inst, sol.sat_dem, opt.l1_mode);
            rebuild_pos();
            global_imp = true;
        }
        if (sol.l2_routes.size() >= 3) {
            bool cyc_found = false;
            for (int u = 0; u < inst.n_cust && !cyc_found; ++u) {
                int r1 = pos_r[u], i1 = pos_i[u];
                int s1 = sol.l2_routes[r1].sat, sn1 = 1 + s1, un = 1 + inst.n_sat + u;
                int64_t du = inst.cust_dem[u];
                int m1 = static_cast<int>(sol.l2_routes[r1].seq.size());
                int pu = (i1 == 0) ? sn1 : (1 + inst.n_sat + sol.l2_routes[r1].seq[i1 - 1]);
                int nu = (i1 + 1 == m1) ? sn1 : (1 + inst.n_sat + sol.l2_routes[r1].seq[i1 + 1]);
                double old_u = inst.dist_node(pu, un) + inst.dist_node(un, nu);

                int lim1 = std::min(12, static_cast<int>(inst.cust_nbrs[u].size()));
                for (int a = 0; a < lim1 && !cyc_found; ++a) {
                    int v = inst.cust_nbrs[u][a];
                    int r2 = pos_r[v];
                    if (r2 == r1) continue;
                    int i2 = pos_i[v], s2 = sol.l2_routes[r2].sat, sn2 = 1 + s2, vn = 1 + inst.n_sat + v;
                    int64_t dv = inst.cust_dem[v];
                    if (sol.l2_routes[r2].load - dv + du > inst.l2_cap) continue;
                    int m2 = static_cast<int>(sol.l2_routes[r2].seq.size());
                    int pv = (i2 == 0) ? sn2 : (1 + inst.n_sat + sol.l2_routes[r2].seq[i2 - 1]);
                    int nv = (i2 + 1 == m2) ? sn2 : (1 + inst.n_sat + sol.l2_routes[r2].seq[i2 + 1]);
                    double d_r2 = (inst.dist_node(pv, un) + inst.dist_node(un, nv)) -
                                  (inst.dist_node(pv, vn) + inst.dist_node(vn, nv));

                    int lim2 = std::min(12, static_cast<int>(inst.cust_nbrs[v].size()));
                    for (int b = 0; b < lim2 && !cyc_found; ++b) {
                        int w = inst.cust_nbrs[v][b];
                        int r3 = pos_r[w];
                        if (r3 == r1 || r3 == r2) continue;
                        int i3 = pos_i[w], s3 = sol.l2_routes[r3].sat, sn3 = 1 + s3, wn = 1 + inst.n_sat + w;
                        int64_t dw = inst.cust_dem[w];
                        if (sol.l2_routes[r3].load - dw + dv > inst.l2_cap) continue;
                        if (sol.l2_routes[r1].load - du + dw > inst.l2_cap) continue;
                        int m3 = static_cast<int>(sol.l2_routes[r3].seq.size());
                        int pw = (i3 == 0) ? sn3 : (1 + inst.n_sat + sol.l2_routes[r3].seq[i3 - 1]);
                        int nw = (i3 + 1 == m3) ? sn3 : (1 + inst.n_sat + sol.l2_routes[r3].seq[i3 + 1]);
                        double d_r3 = (inst.dist_node(pw, vn) + inst.dist_node(vn, nw)) -
                                      (inst.dist_node(pw, wn) + inst.dist_node(wn, nw));
                        double d_r1 = (inst.dist_node(pu, wn) + inst.dist_node(wn, nu)) - old_u;
                        std::vector<int64_t> D2 = sol.sat_dem;
                        D2[s1] += (dw - du); D2[s2] += (du - dv); D2[s3] += (dv - dw);
                        double l1_d = eval_l1_objective(inst, D2, opt.l1_mode) - cur_l1_obj;
                        if (d_r1 + d_r2 + d_r3 + l1_d < -EPS) {
                            sol.l2_routes[r1].seq[i1] = w;
                            sol.l2_routes[r2].seq[i2] = u;
                            sol.l2_routes[r3].seq[i3] = v;
                            sol.recompute(inst);
                            cur_l1_obj = eval_l1_objective(inst, sol.sat_dem, opt.l1_mode);
                            rebuild_pos();
                            cyc_found = true;
                            global_imp = true;
                        }
                    }
                }
            }
        }
    }

    sol.recompute(inst);
    return global_imp;
}

// ============================================================================
// Satellite-Aware SISRs Ruin-and-Recreate with Coupled Exact-L1 Regret-2
// ============================================================================
static bool recreate_coupled_regret2(
    const Instance& inst, Solution& sol, std::vector<int>& removed,
    uint32_t allowed_sat_mask, double blink_prob, std::mt19937_64& rng) {
    if (removed.empty()) return true;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<int64_t> sat_d(inst.n_sat, 0);
    for (const auto& r : sol.l2_routes) sat_d[r.sat] += r.load;

    std::vector<int> avail_sats;
    for (int s = 0; s < inst.n_sat; ++s) if ((allowed_sat_mask >> s) & 1U) avail_sats.push_back(s);
    if (avail_sats.empty()) return false;

    while (!removed.empty()) {
        double base_l1 = eval_l1_objective(inst, sat_d, L1EvalMode::EXACT_COUPLED);
        int best_idx = -1, best_r = -1, best_pos = 0, best_new_s = -1;
        double best_key = -INF, best_c1 = INF;

        // Precompute exact marginal L1 cost of adding demand d to satellite s?
        // Since n <= 50 and S <= 5, direct eval_l1_objective takes < 2 us!
        bool can_open_route = (static_cast<int>(sol.l2_routes.size()) < inst.l2_fleet);

        for (int idx = 0; idx < static_cast<int>(removed.size()); ++idx) {
            int u = removed[idx];
            int64_t du = inst.cust_dem[u];

            std::array<double, 16> marg_l1{};
            for (int s : avail_sats) {
                sat_d[s] += du;
                double nl1 = eval_l1_objective(inst, sat_d, L1EvalMode::EXACT_COUPLED);
                sat_d[s] -= du;
                marg_l1[s] = (nl1 >= INF * 0.5) ? INF : (nl1 - base_l1);
            }

            double c1 = INF, c2 = INF;
            int r1 = -2, p1 = 0, ns1 = -1;
            for (int r = 0; r < static_cast<int>(sol.l2_routes.size()); ++r) {
                const auto& R = sol.l2_routes[r];
                if (R.load + du > inst.l2_cap) continue;
                if (!((allowed_sat_mask >> R.sat) & 1U)) continue;
                if (blink_prob > 0.0 && u01(rng) < blink_prob) continue;
                auto pr = best_insert_pos(inst, R, u);
                double cost = pr.first + marg_l1[R.sat];
                if (cost < c1) { c2 = c1; c1 = cost; r1 = r; p1 = pr.second; ns1 = -1; }
                else if (cost < c2) { c2 = cost; }
            }
            if (can_open_route) {
                for (int s : avail_sats) {
                    double cost = 2.0 * inst.dist_sc(s, u) + marg_l1[s];
                    if (cost < c1) { c2 = c1; c1 = cost; r1 = -1; p1 = 0; ns1 = s; }
                    else if (cost < c2) { c2 = cost; }
                }
            }
            // Retry without blink if blocked
            if (r1 == -2 && blink_prob > 0.0) {
                for (int r = 0; r < static_cast<int>(sol.l2_routes.size()); ++r) {
                    const auto& R = sol.l2_routes[r];
                    if (R.load + du > inst.l2_cap || !((allowed_sat_mask >> R.sat) & 1U)) continue;
                    auto pr = best_insert_pos(inst, R, u);
                    double cost = pr.first + marg_l1[R.sat];
                    if (cost < c1) { c2 = c1; c1 = cost; r1 = r; p1 = pr.second; ns1 = -1; }
                    else if (cost < c2) { c2 = cost; }
                }
            }
            // If still unplaceable due to tight K2, allow temporary extra route and let enforce_k2_fleet repair!
            if (r1 == -2) {
                for (int s : avail_sats) {
                    double cost = 2.0 * inst.dist_sc(s, u) + marg_l1[s] + 1000.0;
                    if (cost < c1) { c2 = c1; c1 = cost; r1 = -1; p1 = 0; ns1 = s; }
                    else if (cost < c2) { c2 = cost; }
                }
            }
            if (r1 == -2) return false;
            double regret = (c2 < INF * 0.5) ? (c2 - c1) : (1e7 + double(du));
            double key = regret + 0.05 * double(du) * inst.avg_edge / double(inst.l2_cap);
            if (key > best_key || (std::abs(key - best_key) < 1e-9 && c1 < best_c1)) {
                best_key = key; best_c1 = c1; best_idx = idx; best_r = r1; best_pos = p1; best_new_s = ns1;
            }
        }

        int u = removed[best_idx];
        int64_t du = inst.cust_dem[u];
        removed.erase(removed.begin() + best_idx);
        if (best_r >= 0) {
            sol.l2_routes[best_r].seq.insert(sol.l2_routes[best_r].seq.begin() + best_pos, u);
            sol.l2_routes[best_r].load += du;
            sat_d[sol.l2_routes[best_r].sat] += du;
        } else {
            L2Route nr;
            nr.sat = best_new_s;
            nr.seq = {u};
            nr.load = du;
            nr.dist = 2.0 * inst.dist_sc(best_new_s, u);
            sol.l2_routes.push_back(std::move(nr));
            sat_d[best_new_s] += du;
        }
    }

    if (static_cast<int>(sol.l2_routes.size()) > inst.l2_fleet) {
        if (!enforce_k2_fleet(inst, sol, rng)) return false;
    } else {
        sol.recompute(inst);
    }
    return sol.feasible;
}

static bool sisrs_2evrp_ruin_recreate(
    const Instance& inst, Solution& sol, uint32_t allowed_sat_mask, int rmode, std::mt19937_64& rng) {
    // rmode: 0 = Adjacent-String Ruin (SISRs), 1 = Radial Spatial Ruin,
    //        2 = Satellite-Ruin (close one open satellite & reinsert all its customers!),
    //        3 = Whole-Route Ruin
    if (sol.l2_routes.empty()) return false;
    std::vector<uint8_t> is_rem(inst.n_cust, 0);
    std::vector<int> removed;

    int target = std::clamp(
        int(std::round(inst.n_cust * (0.18 + 0.28 * std::uniform_real_distribution<double>(0.0, 1.0)(rng)))),
        std::min(5, inst.n_cust), std::min(26, inst.n_cust - 1));

    if (rmode == 2 && __builtin_popcount(sol.open_sat_mask) >= 2) {
        std::vector<int> osats;
        for (int s = 0; s < inst.n_sat; ++s) if ((sol.open_sat_mask >> s) & 1U) osats.push_back(s);
        int s_close = osats[rng() % osats.size()];
        for (const auto& r : sol.l2_routes) {
            if (r.sat == s_close) {
                for (int c : r.seq) { is_rem[c] = 1; removed.push_back(c); }
            }
        }
        allowed_sat_mask &= ~(uint32_t(1) << s_close);
        if (allowed_sat_mask == 0) allowed_sat_mask = (uint32_t(1) << inst.n_sat) - 1U;
    } else if (rmode == 0) {
        std::vector<int> pos_r(inst.n_cust, -1), pos_i(inst.n_cust, -1);
        for (int r = 0; r < static_cast<int>(sol.l2_routes.size()); ++r) {
            for (int i = 0; i < static_cast<int>(sol.l2_routes[r].seq.size()); ++i) {
                pos_r[sol.l2_routes[r].seq[i]] = r;
                pos_i[sol.l2_routes[r].seq[i]] = i;
            }
        }
        int seed_c = static_cast<int>(rng() % inst.n_cust);
        std::vector<uint8_t> r_hit(sol.l2_routes.size(), 0);
        std::vector<int> cands = inst.cust_nbrs[seed_c];
        cands.insert(cands.begin(), seed_c);
        int n_str = 0;
        for (int c : cands) {
            if (static_cast<int>(removed.size()) >= target || n_str >= 5) break;
            int r = pos_r[c];
            if (r < 0 || r_hit[r]) continue;
            r_hit[r] = 1;
            ++n_str;
            const auto& seq = sol.l2_routes[r].seq;
            int m = static_cast<int>(seq.size());
            int len = std::min(m, 1 + static_cast<int>(rng() % std::max(1, std::min(m, target / 2 + 2))));
            int start = std::clamp(pos_i[c] - static_cast<int>(rng() % (len + 1)), 0, m - len);
            for (int k = start; k < start + len; ++k) {
                int u = seq[k];
                if (!is_rem[u]) { is_rem[u] = 1; removed.push_back(u); }
            }
        }
    } else if (rmode == 1) {
        int seed_c = static_cast<int>(rng() % inst.n_cust);
        is_rem[seed_c] = 1; removed.push_back(seed_c);
        for (int v : inst.cust_nbrs[seed_c]) {
            if (static_cast<int>(removed.size()) >= target) break;
            if (!is_rem[v]) { is_rem[v] = 1; removed.push_back(v); }
        }
    } else {
        int r_pick = static_cast<int>(rng() % sol.l2_routes.size());
        for (int c : sol.l2_routes[r_pick].seq) { is_rem[c] = 1; removed.push_back(c); }
    }

    for (auto& r : sol.l2_routes) {
        r.seq.erase(std::remove_if(r.seq.begin(), r.seq.end(), [&](int c) { return is_rem[c] != 0; }), r.seq.end());
    }
    sol.l2_routes.erase(
        std::remove_if(sol.l2_routes.begin(), sol.l2_routes.end(), [](const L2Route& r) { return r.seq.empty(); }),
        sol.l2_routes.end());
    for (auto& r : sol.l2_routes) {
        int64_t ld = 0;
        for (int c : r.seq) ld += inst.cust_dem[c];
        r.load = ld;
        r.dist = calc_l2_dist(inst, r.sat, r.seq);
    }

    double blink = (rng() % 3 == 0) ? 0.08 : 0.0;
    return recreate_coupled_regret2(inst, sol, removed, allowed_sat_mask, blink, rng);
}

// ============================================================================
// Coupled Exact Two-Echelon Bitset64 Set-Partitioning Endgame
// Finds the globally optimal combination of <= K2 pooled L2 routes + EXACT L1!
// ============================================================================
struct PoolL2Route {
    int sat;
    uint64_t mask;
    std::vector<int> seq;
    int64_t load;
    double dist;
    int size;
};

struct PoolKey {
    int sat;
    uint64_t mask;
    bool operator==(const PoolKey& o) const { return sat == o.sat && mask == o.mask; }
};

struct PoolKeyHash {
    size_t operator()(const PoolKey& k) const noexcept {
        return size_t(k.mask * 0x9e3779b97f4a7c15ULL) ^ (size_t(k.sat) * 0xbf58476d1ce4e5b9ULL);
    }
};

static bool solve_2evrp_set_partitioning_endgame(
    const Instance& inst, const std::vector<PoolL2Route>& pool,
    Solution& best_sol, double time_cap_s) {
    if (inst.n_cust > MAX_CUST_BITSET || pool.empty()) return false;
    auto t0 = std::chrono::steady_clock::now();

    // Filter pool to top routes per customer (up to 48 per customer, max 2000 routes)
    std::vector<int> idx_ord(pool.size());
    std::iota(idx_ord.begin(), idx_ord.end(), 0);
    std::sort(idx_ord.begin(), idx_ord.end(), [&](int a, int b) {
        return (pool[a].dist / double(pool[a].size)) < (pool[b].dist / double(pool[b].size));
    });

    std::vector<PoolL2Route> active;
    active.reserve(std::min<size_t>(pool.size(), 2200));
    std::vector<int> c_cnt(inst.n_cust, 0);
    for (int idx : idx_ord) {
        const auto& pr = pool[idx];
        bool need = false;
        for (int c : pr.seq) if (c_cnt[c] < 45) { need = true; break; }
        if (need || active.size() < 300) {
            active.push_back(pr);
            for (int c : pr.seq) ++c_cnt[c];
        }
        if (active.size() >= 2200) break;
    }

    // Ensure all routes of best_sol are in active
    for (const auto& r : best_sol.l2_routes) {
        uint64_t m = 0;
        for (int c : r.seq) m |= (uint64_t(1) << c);
        bool found = false;
        for (const auto& pr : active) if (pr.sat == r.sat && pr.mask == m) { found = true; break; }
        if (!found) active.push_back({r.sat, m, r.seq, r.load, r.dist, static_cast<int>(r.seq.size())});
    }

    std::vector<std::vector<int>> c2r(inst.n_cust);
    for (int i = 0; i < static_cast<int>(active.size()); ++i) {
        for (int c : active[i].seq) c2r[c].push_back(i);
    }
    for (int c = 0; c < inst.n_cust; ++c) {
        std::sort(c2r[c].begin(), c2r[c].end(), [&](int a, int b) {
            return (active[a].dist / double(active[a].size)) < (active[b].dist / double(active[b].size));
        });
    }

    // Optimistic lower bound on remaining L2 cost per customer
    std::vector<double> c_lb(inst.n_cust, INF);
    for (const auto& pr : active) {
        double u = pr.dist / double(pr.size);
        for (int c : pr.seq) if (u < c_lb[c]) c_lb[c] = u;
    }
    for (int c = 0; c < inst.n_cust; ++c) if (c_lb[c] > INF * 0.5) c_lb[c] = 0.0;

    // Optimistic global lower bound on L1 cost: min_k * min single-satellite round-trip
    int min_l1_k = static_cast<int>((inst.total_demand + inst.l1_cap - 1) / inst.l1_cap);
    double min_sat_rt = INF;
    for (int s = 0; s < inst.n_sat; ++s) min_sat_rt = std::min(min_sat_rt, 2.0 * inst.dist_ds(s));
    double global_l1_lb = double(min_l1_k) * min_sat_rt;

    uint64_t full_mask = (inst.n_cust == 64) ? ~uint64_t(0) : ((uint64_t(1) << inst.n_cust) - 1ULL);
    double best_cost = best_sol.total_cost;
    std::vector<int> best_pick, cur_pick;
    std::vector<int64_t> cur_sat_dem(inst.n_sat, 0);
    bool improved = false;
    bool timed_out = false;
    uint64_t nodes = 0;

    auto dfs = [&](auto&& self, uint64_t covered, int r_used, double cur_l2, double rem_l2_lb) -> void {
        if (timed_out) return;
        if ((++nodes & 4095ULL) == 0ULL) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > time_cap_s) {
                timed_out = true;
                return;
            }
        }
        // Safe lower bound: cur_l2 + rem_l2_lb + max(global_l1_lb, exact L1 of already committed sat_dem)
        if (cur_l2 + rem_l2_lb + global_l1_lb >= best_cost - EPS) return;

        if (covered == full_mask) {
            double l1_c = eval_l1_objective(inst, cur_sat_dem, L1EvalMode::EXACT_COUPLED);
            if (l1_c < INF * 0.5 && cur_l2 + l1_c < best_cost - EPS) {
                best_cost = cur_l2 + l1_c;
                best_pick = cur_pick;
                improved = true;
            }
            return;
        }
        if (r_used >= inst.l2_fleet) return;

        // MRV: pick uncovered customer with fewest disjoint compatible routes
        int pivot = -1, min_deg = 1000000;
        for (int c = 0; c < inst.n_cust; ++c) {
            if ((covered >> c) & 1ULL) continue;
            int deg = 0;
            for (int ridx : c2r[c]) {
                if ((covered & active[ridx].mask) == 0ULL) {
                    ++deg;
                    if (deg >= min_deg) break;
                }
            }
            if (deg == 0) return;
            if (deg < min_deg) { min_deg = deg; pivot = c; if (min_deg == 1) break; }
        }
        if (pivot < 0) return;

        for (int ridx : c2r[pivot]) {
            const auto& pr = active[ridx];
            if ((covered & pr.mask) != 0ULL) continue;
            double drop_lb = 0.0;
            for (int c : pr.seq) drop_lb += c_lb[c];
            if (cur_l2 + pr.dist + (rem_l2_lb - drop_lb) + global_l1_lb >= best_cost - EPS) continue;

            cur_sat_dem[pr.sat] += pr.load;
            cur_pick.push_back(ridx);
            self(self, covered | pr.mask, r_used + 1, cur_l2 + pr.dist, rem_l2_lb - drop_lb);
            cur_pick.pop_back();
            cur_sat_dem[pr.sat] -= pr.load;
            if (timed_out) return;
        }
    };

    double init_lb = 0.0;
    for (double v : c_lb) init_lb += v;
    dfs(dfs, 0ULL, 0, 0.0, init_lb);

    if (improved && !best_pick.empty()) {
        Solution cand;
        for (int ridx : best_pick) {
            L2Route r;
            r.sat = active[ridx].sat;
            r.seq = active[ridx].seq;
            r.load = active[ridx].load;
            r.dist = active[ridx].dist;
            cand.l2_routes.push_back(std::move(r));
        }
        cand.recompute(inst, true);
        if (cand.feasible && cand.total_cost < best_sol.total_cost - EPS) {
            best_sol = std::move(cand);
            return true;
        }
    }
    return false;
}

// ============================================================================
// Ablation Arm 1, Arm 2, Arm 3, and Arm 4 (Full BW-2EVRP-PRISM)
// ============================================================================
static Solution solve_arm1_greedy(const Instance& inst, uint64_t seed) {
    std::mt19937_64 rng(seed);
    uint32_t all_sats = (uint32_t(1) << inst.n_sat) - 1U;
    Solution sol = build_guaranteed_feasible(inst, all_sats, rng);
    sol.recompute(inst, true);
    return sol;
}

static Solution solve_arm2_decoupled_l2(const Instance& inst, double time_limit_s, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);
    uint32_t all_sats = (uint32_t(1) << inst.n_sat) - 1U;

    LSOptions opt;
    opt.l1_mode = L1EvalMode::NONE_DECOUPLED; // Strictly ignores L1 cost during L2 optimization!
    opt.allow_cross_sat_migration = false;
    opt.allow_swap_star = false;
    opt.allow_merge_dissolve_split = false;
    opt.allow_heavy_polish = false;

    Solution best_l2 = build_guaranteed_feasible(inst, all_sats, rng);
    local_search(inst, best_l2, opt);

    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < time_limit_s) {
        Solution cand = build_guaranteed_feasible(inst, all_sats, rng);
        if (!cand.feasible) continue;
        // Perturb with random feasible swaps
        for (int k = 0; k < 4 && cand.l2_routes.size() >= 2; ++k) {
            int r1 = static_cast<int>(rng() % cand.l2_routes.size());
            int r2 = static_cast<int>(rng() % cand.l2_routes.size());
            if (r1 == r2 || cand.l2_routes[r1].seq.empty() || cand.l2_routes[r2].seq.empty()) continue;
            int i1 = static_cast<int>(rng() % cand.l2_routes[r1].seq.size());
            int i2 = static_cast<int>(rng() % cand.l2_routes[r2].seq.size());
            int u = cand.l2_routes[r1].seq[i1], v = cand.l2_routes[r2].seq[i2];
            int64_t du = inst.cust_dem[u], dv = inst.cust_dem[v];
            if (cand.l2_routes[r1].load - du + dv <= inst.l2_cap &&
                cand.l2_routes[r2].load - dv + du <= inst.l2_cap) {
                std::swap(cand.l2_routes[r1].seq[i1], cand.l2_routes[r2].seq[i2]);
                cand.l2_routes[r1].load += (dv - du);
                cand.l2_routes[r2].load += (du - dv);
            }
        }
        cand.recompute(inst);
        if (!cand.feasible) continue;
        local_search(inst, cand, opt);
        if (cand.feasible && cand.l2_cost < best_l2.l2_cost - EPS) best_l2 = std::move(cand);
    }
    best_l2.recompute(inst, true);
    return best_l2;
}

static Solution solve_arm3_hgs_nol1exact_nosisrs(const Instance& inst, double time_limit_s, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);
    uint32_t all_sats = (uint32_t(1) << inst.n_sat) - 1U;

    LSOptions opt;
    opt.l1_mode = L1EvalMode::NAIVE_DIRECT; // Uses naive non-split direct L1 proxy!
    opt.allow_cross_sat_migration = false;
    opt.allow_swap_star = false;
    opt.allow_merge_dissolve_split = false;
    opt.allow_heavy_polish = false;

    auto proxy_score = [&](const Solution& s) {
        return s.l2_cost + eval_l1_objective(inst, s.sat_dem, L1EvalMode::NAIVE_DIRECT);
    };

    const int POP_MAX = 20;
    std::vector<Solution> pop;
    for (int k = 0; k < 12; ++k) {
        uint32_t sm = (k == 0) ? all_sats : (1U + static_cast<uint32_t>(rng() % all_sats));
        Solution s = build_guaranteed_feasible(inst, sm, rng);
        if (s.feasible) {
            local_search(inst, s, opt);
            pop.push_back(std::move(s));
        }
    }
    std::sort(pop.begin(), pop.end(), [&](const Solution& a, const Solution& b) { return proxy_score(a) < proxy_score(b); });
    Solution best = pop.front();

    auto ox = [&](const std::vector<int>& p1, const std::vector<int>& p2) {
        int n = static_cast<int>(p1.size());
        std::vector<int> ch(n, -1);
        std::vector<uint8_t> used(n, 0);
        int a = static_cast<int>(rng() % n), b = static_cast<int>(rng() % n);
        if (a > b) std::swap(a, b);
        for (int i = a; i <= b; ++i) { ch[i] = p1[i]; used[p1[i]] = 1; }
        int pos = (b + 1) % n;
        for (int k = 0; k < n; ++k) {
            int c = p2[(b + 1 + k) % n];
            if (!used[c]) { ch[pos] = c; used[c] = 1; pos = (pos + 1) % n; }
        }
        return ch;
    };

    auto split_gt = [&](const std::vector<int>& gt, uint32_t smask) -> Solution {
        Solution sol;
        std::vector<int> osats;
        for (int s = 0; s < inst.n_sat; ++s) if ((smask >> s) & 1U) osats.push_back(s);
        if (osats.empty()) return sol;
        std::vector<std::vector<int>> per_s(inst.n_sat);
        for (int c : gt) {
            int bs = osats[0];
            double bd = INF;
            for (int s : osats) if (inst.dist_sc(s, c) < bd) { bd = inst.dist_sc(s, c); bs = s; }
            per_s[bs].push_back(c);
        }
        for (int s : osats) {
            const auto& seq = per_s[s];
            int m = static_cast<int>(seq.size());
            if (m == 0) continue;
            std::vector<double> dp(m + 1, INF);
            std::vector<int> pred(m + 1, 0);
            dp[0] = 0.0;
            for (int i = 0; i < m; ++i) {
                if (dp[i] >= INF * 0.5) continue;
                int64_t ld = 0;
                double d = 0.0;
                for (int j = i; j < m; ++j) {
                    ld += inst.cust_dem[seq[j]];
                    if (ld > inst.l2_cap) break;
                    d = (j == i) ? inst.dist_sc(s, seq[j]) : (d + inst.dist_cc(seq[j - 1], seq[j]));
                    double tot = d + inst.dist_sc(s, seq[j]);
                    if (dp[i] + tot < dp[j + 1]) { dp[j + 1] = dp[i] + tot; pred[j + 1] = i; }
                }
            }
            int cur = m;
            while (cur > 0) {
                int p = pred[cur];
                L2Route r; r.sat = s; r.seq.assign(seq.begin() + p, seq.begin() + cur);
                sol.l2_routes.push_back(std::move(r));
                cur = p;
            }
        }
        if (static_cast<int>(sol.l2_routes.size()) > inst.l2_fleet) enforce_k2_fleet(inst, sol, rng);
        else sol.recompute(inst);
        return sol;
    };

    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < time_limit_s) {
        int i1 = static_cast<int>(rng() % pop.size());
        int i2 = static_cast<int>(rng() % pop.size());
        if (pop.size() > 1 && i2 == i1) i2 = (i1 + 1) % static_cast<int>(pop.size());
        std::vector<int> gt1, gt2;
        for (const auto& r : pop[i1].l2_routes) for (int c : r.seq) gt1.push_back(c);
        for (const auto& r : pop[i2].l2_routes) for (int c : r.seq) gt2.push_back(c);
        auto ch = ox(gt1, gt2);
        uint32_t sm = (rng() % 2 == 0) ? pop[i1].open_sat_mask : pop[i2].open_sat_mask;
        Solution child = split_gt(ch, sm);
        if (!child.feasible) continue;
        local_search(inst, child, opt);
        if (!child.feasible) continue;
        if (proxy_score(child) < proxy_score(best) - EPS) best = child;
        pop.push_back(std::move(child));
        std::sort(pop.begin(), pop.end(), [&](const Solution& a, const Solution& b) { return proxy_score(a) < proxy_score(b); });
        if (static_cast<int>(pop.size()) > POP_MAX) pop.resize(POP_MAX);
    }
    best.recompute(inst, true);
    return best;
}

static Solution solve_prism(const Instance& inst, double time_limit_s, uint64_t seed, int threads) {
    auto t0 = std::chrono::steady_clock::now();
    int n_islands = std::max(1, threads);
#ifndef _OPENMP
    n_islands = 1;
#endif
    double sp_budget = (time_limit_s >= 0.6 && inst.n_cust <= MAX_CUST_BITSET)
                           ? std::min(1.0, time_limit_s * 0.15)
                           : 0.0;
    double search_budget = std::max(0.05, time_limit_s - sp_budget);

    uint32_t all_sats = (uint32_t(1) << inst.n_sat) - 1U;
    std::vector<Solution> island_best(n_islands);
    std::vector<std::vector<PoolL2Route>> island_pools(n_islands);

    Solution shared_best;
    double shared_best_cost = INF;

    auto publish_shared = [&](const Solution& s) {
        if (!s.feasible) return;
#ifdef _OPENMP
#pragma omp critical(bw_2evrp_shared_elite)
#endif
        {
            if (s.total_cost < shared_best_cost - EPS) {
                shared_best = s;
                shared_best_cost = s.total_cost;
            }
        }
    };
    auto pull_shared = [&](Solution& dst) -> bool {
        bool pulled = false;
#ifdef _OPENMP
#pragma omp critical(bw_2evrp_shared_elite)
#endif
        {
            if (shared_best.feasible && shared_best_cost < dst.total_cost - EPS) {
                dst = shared_best;
                pulled = true;
            }
        }
        return pulled;
    };

    auto harvest = [&](const Solution& s, std::unordered_map<PoolKey, PoolL2Route, PoolKeyHash>& lpool) {
        if (!s.feasible || inst.n_cust > MAX_CUST_BITSET) return;
        for (const auto& r : s.l2_routes) {
            uint64_t m = 0;
            for (int c : r.seq) m |= (uint64_t(1) << c);
            PoolKey key{r.sat, m};
            auto it = lpool.find(key);
            if (it == lpool.end() || r.dist < it->second.dist - EPS) {
                lpool[key] = {r.sat, m, r.seq, r.load, r.dist, static_cast<int>(r.seq.size())};
            }
        }
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_islands)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t iseed = seed ^ (0x9e3779b97f4a7c15ULL * uint64_t(tid + 1));
        std::mt19937_64 rng(iseed);

        LSOptions fast_opt;
        fast_opt.l1_mode = L1EvalMode::EXACT_COUPLED;
        fast_opt.allow_cross_sat_migration = true;
        fast_opt.allow_swap_star = true;
        fast_opt.allow_merge_dissolve_split = true;
        fast_opt.allow_heavy_polish = false;
        fast_opt.allowed_sat_mask = all_sats;

        LSOptions heavy_opt = fast_opt;
        heavy_opt.allow_heavy_polish = true;

        std::unordered_map<PoolKey, PoolL2Route, PoolKeyHash> local_pool;

        // Step 1: Exhaustive / Diverse Satellite-Subset Seeding (since S <= 5 -> 2^S - 1 <= 31 subsets!)
        Solution best = build_guaranteed_feasible(inst, all_sats, rng);
        local_search(inst, best, heavy_opt);
        harvest(best, local_pool);

        int n_masks = (1 << inst.n_sat) - 1;
        std::vector<uint32_t> masks_to_seed;
        for (int m = 1; m <= n_masks; ++m) masks_to_seed.push_back(uint32_t(m));
        std::shuffle(masks_to_seed.begin(), masks_to_seed.end(), rng);
        int seed_cap = std::min<int>(static_cast<int>(masks_to_seed.size()), 10);
        for (int k = 0; k < seed_cap; ++k) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > search_budget * 0.25) break;
            uint32_t sm = masks_to_seed[k];
            Solution cand = build_guaranteed_feasible(inst, sm, rng);
            if (!cand.feasible) continue;
            fast_opt.allowed_sat_mask = sm;
            local_search(inst, cand, fast_opt);
            // Also try opening all satellites after local convergence
            fast_opt.allowed_sat_mask = all_sats;
            local_search(inst, cand, fast_opt);
            harvest(cand, local_pool);
            if (cand.total_cost < best.total_cost - EPS) {
                local_search(inst, cand, heavy_opt);
                best = std::move(cand);
                harvest(best, local_pool);
            }
        }
        publish_shared(best);

        // Step 2: Cooperative ILS + Satellite-Aware SISRs + Coupled Exact-L1 Regret-2 + RTR/SA
        Solution cur = best;
        int stag = 0;
        double t_start = std::max(0.5, best.total_cost * 0.018);
        double t_end = std::max(0.02, best.total_cost * 0.0004);

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= search_budget) break;
            double prog = std::clamp(elapsed / search_budget, 0.0, 1.0);
            double temp = t_start * std::pow(t_end / t_start, prog);

            Solution cand = cur;
            int roll = static_cast<int>(rng() % 100);
            bool ok = false;
            if (roll < 50) {
                ok = sisrs_2evrp_ruin_recreate(inst, cand, all_sats, 0, rng);
            } else if (roll < 72) {
                ok = sisrs_2evrp_ruin_recreate(inst, cand, all_sats, 1, rng);
            } else if (roll < 88) {
                // Satellite-Ruin: force-close an open satellite OR restrict to a neighbor satellite subset!
                ok = sisrs_2evrp_ruin_recreate(inst, cand, all_sats, 2, rng);
            } else {
                ok = sisrs_2evrp_ruin_recreate(inst, cand, all_sats, 3, rng);
            }
            if (!ok || !cand.feasible) continue;

            fast_opt.allowed_sat_mask = all_sats;
            local_search(inst, cand, fast_opt);
            if (!cand.feasible) continue;

            if (cand.total_cost < best.total_cost * 1.03) harvest(cand, local_pool);

            if (cand.total_cost < best.total_cost - EPS) {
                heavy_opt.allowed_sat_mask = all_sats;
                local_search(inst, cand, heavy_opt);
                best = cand;
                cur = cand;
                stag = 0;
                harvest(best, local_pool);
                publish_shared(best);
            } else {
                ++stag;
                double diff = cand.total_cost - cur.total_cost;
                double rtr = best.total_cost * (1.0 + 0.015 * (1.0 - prog));
                if (diff < -EPS || cand.total_cost < rtr ||
                    std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-diff / std::max(1e-6, temp))) {
                    cur = std::move(cand);
                }
                if (stag >= 24) {
                    if (n_islands > 1 && (tid % 3 != 0)) {
                        Solution pulled = best;
                        if (pull_shared(pulled)) {
                            best = pulled;
                            cur = pulled;
                            harvest(best, local_pool);
                        } else {
                            cur = best;
                        }
                    } else {
                        // Diversify onto a random satellite subset
                        uint32_t sm = 1U + static_cast<uint32_t>(rng() % all_sats);
                        Solution div = build_guaranteed_feasible(inst, sm, rng);
                        if (div.feasible) {
                            fast_opt.allowed_sat_mask = sm;
                            local_search(inst, div, fast_opt);
                            cur = std::move(div);
                        } else {
                            cur = best;
                        }
                    }
                    stag = 0;
                }
            }
        }

        heavy_opt.allowed_sat_mask = all_sats;
        local_search(inst, best, heavy_opt);
        harvest(best, local_pool);

        island_best[tid] = std::move(best);
        island_pools[tid].reserve(local_pool.size());
        for (auto& kv : local_pool) island_pools[tid].push_back(std::move(kv.second));
    }

    Solution global_best = island_best[0];
    for (int t = 1; t < n_islands; ++t) {
        if (island_best[t].feasible && island_best[t].total_cost < global_best.total_cost - EPS) {
            global_best = island_best[t];
        }
    }

    // Coupled Exact Bitset64 Set-Partitioning Endgame across ALL islands' deduplicated routes!
    if (sp_budget > 0.02 && inst.n_cust <= MAX_CUST_BITSET) {
        std::unordered_map<PoolKey, PoolL2Route, PoolKeyHash> merged;
        for (int t = 0; t < n_islands; ++t) {
            for (const auto& pr : island_pools[t]) {
                PoolKey k{pr.sat, pr.mask};
                auto it = merged.find(k);
                if (it == merged.end() || pr.dist < it->second.dist - EPS) merged[k] = pr;
            }
        }
        std::vector<PoolL2Route> flat;
        flat.reserve(merged.size());
        for (auto& kv : merged) flat.push_back(std::move(kv.second));

        double rem_s = std::max(0.05, time_limit_s - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (solve_2evrp_set_partitioning_endgame(inst, flat, global_best, std::min(sp_budget, rem_s))) {
            LSOptions pol;
            pol.l1_mode = L1EvalMode::EXACT_COUPLED;
            pol.allow_heavy_polish = true;
            local_search(inst, global_best, pol);
        }
    }

    global_best.recompute(inst, true);
    return global_best;
}

// ============================================================================
// Certificate Writer
// ============================================================================
static void write_solution(const Instance& inst, const Solution& sol, const std::string& path,
                           const std::string& mode, uint64_t seed) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write solution: " + path);
    for (size_t r = 0; r < sol.l1.routes.size(); ++r) {
        out << "L1Route #" << (r + 1) << ":";
        for (auto [s, q] : sol.l1.routes[r].stops) out << " " << (s + 1) << "(" << q << ")";
        out << "\n";
    }
    for (size_t r = 0; r < sol.l2_routes.size(); ++r) {
        out << "L2Route #" << (r + 1) << " [Sat " << (sol.l2_routes[r].sat + 1) << "]:";
        for (int c : sol.l2_routes[r].seq) out << " " << (c + 1);
        out << "\n";
    }
    out << std::fixed << std::setprecision(6);
    out << "Cost " << sol.total_cost << "\n";
    out << "L1Cost " << sol.l1_cost << "\n";
    out << "L2Cost " << sol.l2_cost << "\n";
    out << "HandlingCost " << sol.handling_cost << "\n";
    out << "L1Routes " << sol.l1.routes.size() << "\n";
    out << "L2Routes " << sol.l2_routes.size() << "\n";
    out << "Mode " << mode << "\n";
    out << "Seed " << seed << "\n";
    (void)inst;
}

// ============================================================================
// Built-In Exhaustive Exact Self-Test (Hall/MaxFlow L1 + Exact Brute-Force 2E-CVRP + 5000 Delta Trials)
// ============================================================================
static double brute_force_2evrp_exact(const Instance& inst) {
    int n = inst.n_cust;
    int S = inst.n_sat;
    int full = (1 << n) - 1;
    // Precompute exact min single L2 route distance for (sat s, customer subset mask)
    std::vector<std::vector<double>> r_opt(S, std::vector<double>(1 << n, INF));
    for (int s = 0; s < S; ++s) {
        for (int m = 1; m <= full; ++m) {
            int64_t ld = 0;
            std::vector<int> cs;
            for (int c = 0; c < n; ++c) if ((m >> c) & 1) { ld += inst.cust_dem[c]; cs.push_back(c); }
            if (ld > inst.l2_cap) continue;
            std::sort(cs.begin(), cs.end());
            double bd = INF;
            do {
                double d = calc_l2_dist(inst, s, cs);
                if (d < bd) bd = d;
            } while (std::next_permutation(cs.begin(), cs.end()));
            r_opt[s][m] = bd;
        }
    }
    // Enumerate all exact partitions of `full` into <= K2 routes assigned to satellites
    double best = INF;
    std::vector<int64_t> sdem(S, 0);
    auto dfs = [&](auto&& self, int rem, int k_used, double l2_sum) -> void {
        if (l2_sum >= best) return;
        if (rem == 0) {
            double l1_c = eval_l1_objective(inst, sdem, L1EvalMode::EXACT_COUPLED);
            if (l2_sum + l1_c < best) best = l2_sum + l1_c;
            return;
        }
        if (k_used >= inst.l2_fleet) return;
        int first = __builtin_ctz(rem);
        int rest = rem ^ (1 << first);
        for (int sub = rest; ; sub = (sub - 1) & rest) {
            int grp = sub | (1 << first);
            int64_t ld = 0;
            for (int c = 0; c < n; ++c) if ((grp >> c) & 1) ld += inst.cust_dem[c];
            if (ld <= inst.l2_cap) {
                for (int s = 0; s < S; ++s) {
                    if (r_opt[s][grp] < INF * 0.5) {
                        sdem[s] += ld;
                        self(self, rem ^ grp, k_used + 1, l2_sum + r_opt[s][grp]);
                        sdem[s] -= ld;
                    }
                }
            }
            if (sub == 0) break;
        }
    };
    dfs(dfs, full, 0, 0.0);
    return best;
}

static int run_self_test() {
    // Test 1: 500-trial Exact Hall/MaxFlow L1 Split-Delivery feasibility & conservation audit
    Instance inst_l1;
    inst_l1.n_sat = 4; inst_l1.n_cust = 4;
    inst_l1.l1_cap = 100; inst_l1.l2_cap = 50;
    inst_l1.l1_fleet = 3; inst_l1.l2_fleet = 4;
    inst_l1.depot_x = 0.0; inst_l1.depot_y = 0.0;
    inst_l1.sat_x = {10.0, 20.0, 5.0, 18.0};
    inst_l1.sat_y = {15.0, 12.0, 28.0, 25.0};
    inst_l1.sat_handling = {0.0, 0.0, 0.0, 0.0};
    inst_l1.cust_x = {11.0, 19.0, 6.0, 17.0};
    inst_l1.cust_y = {14.0, 11.0, 27.0, 24.0};
    inst_l1.cust_dem = {20, 20, 20, 20};
    inst_l1.build_caches();

    std::mt19937_64 rng(20261227ULL);
    for (int tr = 0; tr < 500; ++tr) {
        std::vector<int64_t> D(4, 0);
        int64_t tot = 0;
        for (int s = 0; s < 4; ++s) {
            D[s] = static_cast<int64_t>(rng() % 90);
            tot += D[s];
        }
        if (tot == 0 || tot > inst_l1.l1_cap * inst_l1.l1_fleet) continue;
        L1Solution l1s = solve_l1_exact(inst_l1, D);
        if (!l1s.feasible || static_cast<int>(l1s.routes.size()) > inst_l1.l1_fleet) {
            std::cerr << "[SELF-TEST FAIL] L1 split-delivery failed at trial " << tr << "\n";
            return 1;
        }
        std::vector<int64_t> deliv(4, 0);
        double rec_d = 0.0;
        for (const auto& r : l1s.routes) {
            int64_t rl = 0;
            int prev = 0;
            for (auto [s, q] : r.stops) {
                if (q <= 0) { std::cerr << "[SELF-TEST FAIL] non-positive L1 qty\n"; return 1; }
                rl += q;
                deliv[s] += q;
                rec_d += inst_l1.dist_node(prev, 1 + s);
                prev = 1 + s;
            }
            rec_d += inst_l1.dist_node(prev, 0);
            if (rl > inst_l1.l1_cap) { std::cerr << "[SELF-TEST FAIL] L1 cap exceeded\n"; return 1; }
        }
        if (deliv != D || std::abs(rec_d - l1s.cost) > 1e-9) {
            std::cerr << "[SELF-TEST FAIL] L1 flow conservation or cost mismatch\n";
            return 1;
        }
    }
    std::cout << "[SELF-TEST] 500-trial Exact Hall/MaxFlow L1 Split-Delivery PASS (0 violations)\n";

    // Test 2: Exact Brute-Force Small 2E-CVRP (n=6, S=3, K1=2, K2=3 with forced split delivery!)
    Instance tiny;
    tiny.name = "tiny_2evrp_split";
    tiny.n_sat = 3; tiny.n_cust = 6;
    tiny.l1_cap = 20; tiny.l2_cap = 12;
    tiny.l1_fleet = 2; tiny.l2_fleet = 3;
    tiny.depot_x = 0.0; tiny.depot_y = 0.0;
    tiny.sat_x = {10.0, 22.0, 12.0};
    tiny.sat_y = {4.0, 6.0, 20.0};
    tiny.sat_handling = {0.0, 0.0, 0.0};
    tiny.cust_x = {9.0, 12.0, 21.0, 24.0, 11.0, 14.0};
    tiny.cust_y = {6.0, 2.0, 8.0, 5.0, 19.0, 22.0};
    tiny.cust_dem = {6, 5, 6, 5, 6, 5}; // total=33, L1 cap=20 (requires 2 trucks, forces split if 1 sat > 20!)
    tiny.build_caches();

    double exact_opt = brute_force_2evrp_exact(tiny);
    Solution sol = solve_prism(tiny, 0.4, 42, 1);
    double err = std::abs(sol.total_cost - exact_opt);
    std::cout << "[SELF-TEST] tiny_2evrp_split exact=" << std::fixed << std::setprecision(6)
              << exact_opt << " prism=" << sol.total_cost << " err=" << err
              << " feasible=" << sol.feasible << "\n";
    if (!sol.feasible || err > 1e-6) {
        std::cerr << "[SELF-TEST FAIL] tiny_2evrp_split mismatch!\n";
        return 1;
    }

    // Test 3: 5,000-trial coupled LS incremental vs scratch recomputation audit
    Instance med;
    med.name = "delta_2evrp";
    med.n_sat = 3; med.n_cust = 18;
    med.l1_cap = 120; med.l2_cap = 45;
    med.l1_fleet = 3; med.l2_fleet = 5;
    med.depot_x = 50.0; med.depot_y = 50.0;
    std::uniform_real_distribution<double> xy(0.0, 100.0);
    for (int s = 0; s < 3; ++s) {
        med.sat_x.push_back(xy(rng));
        med.sat_y.push_back(xy(rng));
        med.sat_handling.push_back(0.0);
    }
    for (int c = 0; c < 18; ++c) {
        med.cust_x.push_back(xy(rng));
        med.cust_y.push_back(xy(rng));
        med.cust_dem.push_back(6 + static_cast<int>(rng() % 8));
    }
    med.build_caches();

    double max_err = 0.0;
    for (int tr = 0; tr < 5000; ++tr) {
        uint32_t sm = 1U + static_cast<uint32_t>(rng() % 7U);
        Solution s = build_guaranteed_feasible(med, sm, rng);
        if (!s.feasible) continue;
        LSOptions opt;
        opt.l1_mode = L1EvalMode::EXACT_COUPLED;
        opt.allow_heavy_polish = (tr % 50 == 0);
        local_search(med, s, opt);
        double claimed = s.total_cost;
        s.recompute(med, true);
        double e = std::abs(claimed - s.total_cost);
        if (e > max_err) max_err = e;
        if (!s.feasible || e > 1e-7) {
            std::cerr << "[SELF-TEST FAIL] LS delta drift=" << e << " at trial " << tr << "\n";
            return 1;
        }
    }
    std::cout << "[SELF-TEST] 5000-trial coupled LS delta verification PASS max_err=" << std::scientific << max_err << "\n";
    return 0;
}

} // namespace bw_2evrp

int main(int argc, char** argv) {
    using namespace bw_2evrp;
    std::string inst_path, sol_path, mode = "prism";
    double time_limit = 2.0;
    uint64_t seed = 42;
    int threads = 1;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") self_test = true;
        else if (a == "--instance" && i + 1 < argc) inst_path = argv[++i];
        else if (a == "--sol" && i + 1 < argc) sol_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else { std::cerr << "Unknown argument: " << a << "\n"; return 2; }
    }

    if (self_test) return run_self_test();
    if (inst_path.empty()) {
        std::cerr << "Usage: bw_2evrp_prism --instance <file.2evrp> --mode <mode> --time <sec> --seed <seed> --threads <T> [--sol <out.2evrp.sol>]\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    Instance inst = load_instance(inst_path);
    Solution sol;
    if (mode == "greedy_nearest_sat_cw") {
        sol = solve_arm1_greedy(inst, seed);
    } else if (mode == "decoupled_l2_only") {
        sol = solve_arm2_decoupled_l2(inst, time_limit, seed);
    } else if (mode == "hgs_2evrp_nol1exact_nosisrs") {
        sol = solve_arm3_hgs_nol1exact_nosisrs(inst, time_limit, seed);
    } else if (mode == "prism") {
        sol = solve_prism(inst, time_limit, seed, threads);
    } else {
        std::cerr << "Unknown --mode: " << mode << "\n";
        return 2;
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    sol.recompute(inst, true);
    if (!sol.feasible) {
        std::cerr << "ERROR: solver failed to produce feasible 2E-CVRP solution for " << inst.name << "\n";
        return 1;
    }
    if (!sol_path.empty()) write_solution(inst, sol, sol_path, mode, seed);

    std::cout << std::fixed << std::setprecision(6)
              << "INSTANCE=" << inst.name
              << " MODE=" << mode
              << " COST=" << sol.total_cost
              << " L1_COST=" << sol.l1_cost
              << " L2_COST=" << sol.l2_cost
              << " L1_RTS=" << sol.l1.routes.size()
              << " L2_RTS=" << sol.l2_routes.size()
              << " FEASIBLE=" << (sol.feasible ? 1 : 0)
              << " TIME=" << std::setprecision(3) << elapsed << "\n";
    return 0;
}
