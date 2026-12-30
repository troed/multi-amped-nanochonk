#pragma once

// Profile-aware planning of contiguous host/disk expert ranges over expert-parallel ranks for
// Mistral 5. A rank's automatic device cache (including FXS) primes the highest-count owned
// (layer, expert) pairs from the routing profile, so its expected missed routes are the owned
// route mass minus the mass of its top usable cache slots. Each multi-expert layer bank also
// holds every owned expert of a layer, so an owned expert of a layer spends bank slots beside the
// cache. The planner minimizes the largest per-rank proxy time over all contiguous splits:
//   fixed_work[r] + missed_routes / (bus[r] / fastest_bus)
// using an exact DP over expert boundaries, with a persistent segment tree for top-S range sums.
// It is CPU-only and deterministic; it changes only which rank owns each expert.

#include "models/expert_profile.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {

// Returns the exclusive ends {0, e_1, ..., experts} of one nonempty contiguous expert range per
// rank. `base_cache_slots[r]` is rank r's cache slot count before the per-owned-expert cost of
// `bank_slots_per_expert` (two layer banks for Mistral 5's delivery); `bus_bytes_per_second` is
// each rank's measured host copy bandwidth; `fixed_routes` (empty: all zero) is non-expert critical
// work in route-count units. FXS holds back its startup prime reserve (at most ten slots) from the
// usable slot count. Throws std::invalid_argument for empty/mismatched/all-zero profiles, invalid
// rank counts, non-positive bus speeds or negative/non-finite inputs.
[[nodiscard]] inline std::vector<std::uint64_t> plan_expert_ranges(
    std::uint32_t experts, const ExpertRouteCounts& profile,
    std::span<const double> base_cache_slots, std::uint32_t bank_slots_per_expert,
    std::span<const double> bus_bytes_per_second, std::span<const double> fixed_routes,
    bool fxs) {
    const std::size_t ranks = bus_bytes_per_second.size();
    if (ranks == 0) { throw std::invalid_argument("expert plan needs at least one rank"); }
    if (base_cache_slots.size() != ranks) {
        throw std::invalid_argument("expert plan needs one cache slot count per rank");
    }
    if (!fixed_routes.empty() && fixed_routes.size() != ranks) {
        throw std::invalid_argument("expert plan needs one fixed-work value per rank");
    }
    if (experts < ranks) {
        throw std::invalid_argument(
            "expert plan needs at least one expert per rank (" + std::to_string(experts) +
            " experts over " + std::to_string(ranks) + " ranks)");
    }
    if (profile.empty()) {
        throw std::invalid_argument("expert plan needs a routing profile");
    }
    for (const auto& layer : profile) {
        if (layer.size() != experts) {
            throw std::invalid_argument("expert plan: the profile's bank width differs from the model");
        }
    }
    for (const double speed : bus_bytes_per_second) {
        if (!std::isfinite(speed) || speed <= 0.0) {
            throw std::invalid_argument("expert plan: rank bus speeds must be positive and finite");
        }
    }
    for (const double slots : base_cache_slots) {
        if (!std::isfinite(slots) || slots < 0.0) {
            throw std::invalid_argument(
                "expert plan: rank cache slots must be finite and not negative");
        }
    }
    for (const double fixed : fixed_routes) {
        if (!std::isfinite(fixed) || fixed < 0.0) {
            throw std::invalid_argument(
                "expert plan: rank fixed work must be finite and not negative");
        }
    }

    std::uint64_t total_routes = 0;
    std::vector<std::uint64_t> values;
    for (const auto& layer : profile) {
        for (const std::uint64_t count : layer) {
            total_routes += count;
            if (count > 0) { values.push_back(count); }
        }
    }
    if (total_routes == 0) {
        throw std::invalid_argument("expert plan: the routing profile has no routes");
    }
    if (ranks == 1) { return {0, experts}; }

    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    const std::uint32_t value_count = static_cast<std::uint32_t>(values.size());

    struct Node {
        std::uint32_t left = 0, right = 0;
        std::uint64_t count = 0, sum = 0;
    };
    std::vector<Node> nodes(1); // node 0 is the empty subtree
    std::size_t updates = 0;
    for (const auto& layer : profile) {
        for (const std::uint64_t count : layer) { updates += count > 0 ? 1 : 0; }
    }
    std::uint32_t levels = 0;
    while ((std::uint64_t(1) << levels) < value_count && levels < 31) { ++levels; }
    nodes.reserve(1 + updates * (std::size_t(levels) + 1));

    const auto add = [&](auto&& self, std::uint32_t node, std::uint32_t lo, std::uint32_t hi,
                         std::uint32_t position, std::uint64_t count) -> std::uint32_t {
        const std::uint32_t next = static_cast<std::uint32_t>(nodes.size());
        Node copy = nodes[node];
        copy.count += 1;
        copy.sum += count;
        nodes.push_back(copy);
        if (lo != hi) {
            const std::uint32_t mid = lo + (hi - lo) / 2;
            if (position <= mid) {
                const auto child = self(self, nodes[next].left, lo, mid, position, count);
                nodes[next].left = child;
            } else {
                const auto child = self(self, nodes[next].right, mid + 1, hi, position, count);
                nodes[next].right = child;
            }
        }
        return next;
    };

    std::vector<std::uint32_t> roots(std::size_t(experts) + 1, 0);
    std::vector<std::uint64_t> route_prefix(std::size_t(experts) + 1, 0);
    for (std::uint32_t e = 0; e < experts; ++e) {
        std::uint32_t root = roots[e];
        std::uint64_t column = 0;
        for (const auto& layer : profile) {
            const std::uint64_t count = layer[e];
            column += count;
            if (count == 0) { continue; }
            const auto at = static_cast<std::uint32_t>(
                std::lower_bound(values.begin(), values.end(), count) - values.begin());
            root = add(add, root, 0, value_count - 1, at, count);
        }
        roots[e + 1]     = root;
        route_prefix[e + 1] = route_prefix[e] + column;
    }

    const auto top_sum = [&](auto&& self, std::uint32_t newer, std::uint32_t older,
                             std::uint32_t lo, std::uint32_t hi,
                             std::uint64_t take) -> std::uint64_t {
        if (take == 0) { return 0; }
        const std::uint64_t count = nodes[newer].count - nodes[older].count;
        if (count == 0) { return 0; }
        if (take >= count) { return nodes[newer].sum - nodes[older].sum; }
        if (lo == hi) { return take * values[lo]; }
        const std::uint32_t mid = lo + (hi - lo) / 2;
        const std::uint32_t newer_right = nodes[newer].right;
        const std::uint32_t older_right = nodes[older].right;
        const std::uint64_t right_count =
            nodes[newer_right].count - nodes[older_right].count;
        if (take <= right_count) {
            return self(self, newer_right, older_right, mid + 1, hi, take);
        }
        const std::uint64_t right_sum = nodes[newer_right].sum - nodes[older_right].sum;
        return right_sum + self(self, nodes[newer].left, nodes[older].left, lo, mid,
                                take - right_count);
    };

    const auto usable_slots = [&](double base, std::uint32_t width) -> std::uint64_t {
        const double held = base - double(bank_slots_per_expert) * double(width);
        if (!(held > 0.0)) { return 0; }
        std::uint64_t slots = 0;
        if (held >= double(std::numeric_limits<std::uint64_t>::max())) {
            slots = std::numeric_limits<std::uint64_t>::max();
        } else {
            slots = static_cast<std::uint64_t>(std::floor(held));
        }
        if (fxs && slots > 0) {
            const std::uint64_t reserve =
                std::min<std::uint64_t>(10, std::max<std::uint64_t>(1, slots / 2));
            slots -= std::min(slots, reserve);
        }
        return slots;
    };

    const double fastest_bus =
        *std::max_element(bus_bytes_per_second.begin(), bus_bytes_per_second.end());
    const auto cost = [&](std::size_t rank, std::uint32_t first,
                          std::uint32_t last) -> double {
        const std::uint64_t total = route_prefix[last] - route_prefix[first];
        const auto slots = usable_slots(base_cache_slots[rank], last - first);
        std::uint64_t cached = 0;
        if (slots > 0 && total > 0) {
            cached = top_sum(top_sum, roots[last], roots[first], 0, value_count - 1, slots);
            cached = std::min(cached, total);
        }
        const double missed = double(total - cached);
        const double fixed = fixed_routes.empty() ? 0.0 : fixed_routes[rank];
        const double speed = bus_bytes_per_second[rank] / fastest_bus;
        return fixed + missed / speed;
    };

    struct State {
        double worst = std::numeric_limits<double>::infinity();
        double sum   = std::numeric_limits<double>::infinity();
    };
    std::vector<State> previous(std::size_t(experts) + 1);
    std::vector<State> current(std::size_t(experts) + 1);
    std::vector<std::vector<std::uint32_t>> choice(
        ranks, std::vector<std::uint32_t>(std::size_t(experts) + 1, 0));

    // Rank 0 owns [0, b); leave one expert for every later rank.
    for (std::uint32_t b = 1; b + (ranks - 1) <= experts; ++b) {
        const double c = cost(0, 0, b);
        previous[b]    = {c, c};
    }
    for (std::size_t rank = 1; rank < ranks; ++rank) {
        std::fill(current.begin(), current.end(), State{});
        const std::uint32_t least = static_cast<std::uint32_t>(rank + 1);
        const std::uint32_t most =
            experts - static_cast<std::uint32_t>(ranks - 1 - rank);
        for (std::uint32_t b = least; b <= most; ++b) {
            State best;
            std::uint32_t best_at = 0;
            for (std::uint32_t a = static_cast<std::uint32_t>(rank); a < b; ++a) {
                const State& before = previous[a];
                if (!std::isfinite(before.worst)) { continue; }
                const double c = cost(rank, a, b);
                const double worst = std::max(before.worst, c);
                const double sum   = before.sum + c;
                if (worst < best.worst || (worst == best.worst && sum < best.sum)) {
                    best    = {worst, sum};
                    best_at = a;
                }
            }
            current[b]   = best;
            choice[rank][b] = best_at;
        }
        std::swap(previous, current);
    }

    std::vector<std::uint64_t> ends(ranks + 1, 0);
    ends[ranks] = experts;
    std::uint32_t last = experts;
    for (std::size_t rank = ranks; rank-- > 1;) {
        const std::uint32_t first = choice[rank][last];
        if (first == 0 || first >= last) {
            throw std::logic_error("expert plan: no valid contiguous range split");
        }
        ends[rank] = first;
        last       = first;
    }
    ends[0] = 0;
    return ends;
}

} // namespace ninfer::models::mistral5
