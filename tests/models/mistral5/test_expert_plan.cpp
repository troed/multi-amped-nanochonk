// Mistral 5 profile-aware host/disk expert-range planning: the planner is compared with an
// independent brute-force enumeration of every contiguous range split over small profiles.
#include "models/mistral5/expert_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace m = ninfer::models::mistral5;
using ninfer::models::ExpertRouteCounts;

int failures = 0;

void require(bool ok, const std::string& what) {
    if (ok) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

template <class Fn>
void expect_invalid(Fn&& fn, const std::string& what) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << what << " threw another exception: " << error.what() << '\n';
        ++failures;
        return;
    }
    std::cerr << "FAIL: " << what << " did not throw std::invalid_argument\n";
    ++failures;
}

std::uint64_t usable_slots(double base, std::uint32_t bank, std::uint32_t n, bool fxs) {
    const double held = base - double(bank) * double(n);
    if (!(held > 0.0)) { return 0; }
    std::uint64_t slots = static_cast<std::uint64_t>(std::floor(held));
    if (fxs && slots > 0) {
        const std::uint64_t reserve = std::min<std::uint64_t>(
            10, std::max<std::uint64_t>(1, slots / 2));
        slots -= std::min(slots, reserve);
    }
    return slots;
}

double range_cost(const ExpertRouteCounts& profile, std::uint32_t experts, std::uint32_t r,
                  std::uint32_t a, std::uint32_t b,
                  std::span<const double> base_slots, std::uint32_t bank,
                  std::span<const double> bus, std::span<const double> fixed, bool fxs,
                  double max_bus) {
    (void)experts;
    std::vector<std::uint64_t> counts;
    std::uint64_t total = 0;
    for (const auto& layer : profile) {
        for (std::uint32_t e = a; e < b; ++e) {
            counts.push_back(layer[e]);
            total += layer[e];
        }
    }
    const auto slots = usable_slots(base_slots[r], bank, b - a, fxs);
    std::sort(counts.begin(), counts.end(), std::greater<std::uint64_t>());
    std::uint64_t cached = 0;
    for (std::size_t i = 0; i < counts.size() && i < slots; ++i) { cached += counts[i]; }
    const double missed = double(total - cached);
    const double fixed_r = fixed.empty() ? 0.0 : fixed[r];
    return fixed_r + missed / (bus[r] / max_bus);
}

struct Optimal {
    double max_cost = std::numeric_limits<double>::infinity();
    double sum_cost = std::numeric_limits<double>::infinity();
    std::vector<std::uint32_t> ends;
};

void brute_rec(const ExpertRouteCounts& profile, std::uint32_t experts, std::uint32_t ranks,
               std::uint32_t r, std::uint32_t start, std::vector<std::uint32_t>& ends,
               std::span<const double> base_slots, std::uint32_t bank,
               std::span<const double> bus, std::span<const double> fixed, bool fxs,
               double max_bus, double sum, double worst, Optimal& best) {
    if (r + 1 == ranks) {
        if (start >= experts) { return; }
        const double c = range_cost(profile, experts, r, start, experts, base_slots, bank, bus,
                                    fixed, fxs, max_bus);
        ends.push_back(experts);
        const double next_sum = sum + c;
        const double next_max = std::max(worst, c);
        if (next_max < best.max_cost - 1e-12 ||
            (std::abs(next_max - best.max_cost) <= 1e-12 && next_sum < best.sum_cost - 1e-12)) {
            best.max_cost = next_max;
            best.sum_cost = next_sum;
            best.ends     = ends;
        }
        ends.pop_back();
        return;
    }
    const std::uint32_t remaining_ranks = ranks - r - 1;
    for (std::uint32_t end = start + 1; end + remaining_ranks <= experts; ++end) {
        const double c = range_cost(profile, experts, r, start, end, base_slots, bank, bus, fixed,
                                    fxs, max_bus);
        ends.push_back(end);
        brute_rec(profile, experts, ranks, r + 1, end, ends, base_slots, bank, bus, fixed, fxs,
                  max_bus, sum + c, std::max(worst, c), best);
        ends.pop_back();
    }
}

Optimal brute_force(const ExpertRouteCounts& profile, std::uint32_t experts,
                    std::span<const double> base_slots, std::uint32_t bank,
                    std::span<const double> bus, std::span<const double> fixed, bool fxs) {
    const double max_bus = *std::max_element(bus.begin(), bus.end());
    Optimal best;
    std::vector<std::uint32_t> ends{0};
    brute_rec(profile, experts, std::uint32_t(bus.size()), 0, 0, ends, base_slots, bank, bus,
              fixed, fxs, max_bus, 0.0, 0.0, best);
    return best;
}

std::pair<double, double> plan_cost(const ExpertRouteCounts& profile, std::uint32_t experts,
                                    std::span<const std::uint64_t> ends,
                                    std::span<const double> base_slots, std::uint32_t bank,
                                    std::span<const double> bus, std::span<const double> fixed,
                                    bool fxs) {
    const double max_bus = *std::max_element(bus.begin(), bus.end());
    double worst = 0.0, sum = 0.0;
    for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
        const double c = range_cost(profile, experts, std::uint32_t(r),
                                    std::uint32_t(ends[r]), std::uint32_t(ends[r + 1]), base_slots,
                                    bank, bus, fixed, fxs, max_bus);
        worst = std::max(worst, c);
        sum += c;
    }
    return {worst, sum};
}

void check_valid(const std::vector<std::uint64_t>& ends, std::uint32_t experts,
                 std::uint32_t ranks, const std::string& label) {
    require(ends.size() == ranks + 1, label + ": has one end per rank plus zero");
    if (ends.size() != ranks + 1) { return; }
    require(ends.front() == 0, label + ": starts at zero");
    require(ends.back() == experts, label + ": covers every expert");
    for (std::uint32_t r = 0; r < ranks; ++r) {
        require(ends[r] < ends[r + 1], label + ": every rank owns at least one expert");
    }
}

void oracle_cases() {
    // Rich 3-rank profile with skew, different cache rooms, an x8-style slower link, two banks per
    // rank, rank 0 fixed work, and FXS reserve slots. Brute force every contiguous split.
    {
        constexpr std::uint32_t experts = 9;
        const ExpertRouteCounts profile{
            {40, 10, 70, 5, 0, 55, 20, 85, 30},
            {15, 60, 8, 45, 90, 25, 65, 12, 50},
            {80, 20, 35, 10, 5, 60, 15, 40, 95},
        };
        const std::vector<double> base{7, 11, 5};
        const std::vector<double> bus{1.0, 0.75, 0.45};
        const std::vector<double> fixed{60.0, 0.0, 0.0};
        const auto ends = m::plan_expert_ranges(experts, profile, base, 2, bus, fixed, true);
        check_valid(ends, experts, 3, "3-rank oracle");
        for (const bool fxs : {false, true}) {
            for (const auto& fixed_now : {fixed, std::vector<double>{0.0, 0.0, 0.0}}) {
                const auto plan =
                    m::plan_expert_ranges(experts, profile, base, 2, bus, fixed_now, fxs);
                check_valid(plan, experts, 3, "oracle split");
                const auto brute = brute_force(profile, experts, base, 2, bus, fixed_now, fxs);
                const auto got = plan_cost(profile, experts, plan, base, 2, bus, fixed_now, fxs);
                require(std::abs(got.first - brute.max_cost) <= 1e-9,
                        "planner reaches the brute-force minimum max cost");
                require(std::abs(got.second - brute.sum_cost) <= 1e-9,
                        "planner reaches the brute-force minimum sum cost among ties");
            }
        }
        // A zero-count column is allowed and contributes no miss mass.
    }

    // A slower peer gets fewer experts when cache coverage alone would tie the bottleneck.
    {
        constexpr std::uint32_t experts = 10;
        const ExpertRouteCounts profile{{10, 10, 10, 10, 10, 10, 10, 10, 10, 10}};
        const std::vector<double> base{4, 4};
        const std::vector<double> equal_bus{1.0, 1.0};
        const std::vector<double> slower_bus{1.0, 0.5};
        const auto equal = m::plan_expert_ranges(experts, profile, base, 0, equal_bus, {}, false);
        const auto slower = m::plan_expert_ranges(experts, profile, base, 0, slower_bus, {}, false);
        check_valid(equal, experts, 2, "equal bus split");
        check_valid(slower, experts, 2, "slow peer split");
        require(equal == std::vector<std::uint64_t>({0, 5, 10}), "equal links split evenly");
        require(slower == std::vector<std::uint64_t>({0, 6, 10}),
                "x8-style slower peer gets fewer experts with the same miss bottleneck");
        // Increasing the slower peer's cache room moves experts back to it.
        const std::vector<double> more_cache{4, 5};
        const auto cached =
            m::plan_expert_ranges(experts, profile, more_cache, 0, slower_bus, {}, false);
        require(cached == std::vector<std::uint64_t>({0, 5, 10}),
                "more peer cache slots move experts to the slower peer");
    }

    // Rank 0 fixed work with equal links.
    {
        constexpr std::uint32_t experts = 10;
        const ExpertRouteCounts profile{{10, 10, 10, 10, 10, 10, 10, 10, 10, 10}};
        const std::vector<double> base{4, 4};
        const std::vector<double> equal_bus{1.0, 1.0};
        const std::vector<double> fixed_work{20.0, 0.0};
        const auto none = m::plan_expert_ranges(experts, profile, base, 0, equal_bus, {}, false);
        const auto fixed =
            m::plan_expert_ranges(experts, profile, base, 0, equal_bus, fixed_work, false);
        require(none == std::vector<std::uint64_t>({0, 5, 10}), "no fixed work splits evenly");
        require(fixed == std::vector<std::uint64_t>({0, 4, 10}),
                "fixed rank-0 work removes one expert from rank 0 here");
    }

    // FXS reserve slots reduce the usable cache and force all-owned pairs to miss.
    {
        constexpr std::uint32_t experts = 6;
        const ExpertRouteCounts profile{
            {1, 1, 1, 1, 1, 1},
            {1, 1, 1, 1, 1, 1},
            {1, 1, 1, 1, 1, 1},
            {1, 1, 1, 1, 1, 1},
        };
        const std::vector<double> base{12, 12};
        const std::vector<double> equal_bus{1.0, 1.0};
        const auto plain = m::plan_expert_ranges(experts, profile, base, 0, equal_bus, {}, false);
        const auto reserved = m::plan_expert_ranges(experts, profile, base, 0, equal_bus, {}, true);
        const auto plain_cost = plan_cost(profile, experts, plain, base, 0, equal_bus, {}, false);
        const auto reserved_cost =
            plan_cost(profile, experts, reserved, base, 0, equal_bus, {}, true);
        require(plain_cost.first == 0.0, "without FXS every pair fits in the cache");
        require(reserved_cost.first == 6.0, "FXS reserve leaves four columns' pairs partly cached");
        require(reserved == std::vector<std::uint64_t>({0, 3, 6}), "FXS reserve splits the pairs");
        const auto brute = brute_force(profile, experts, base, 0, equal_bus, {}, true);
        require(std::abs(reserved_cost.first - brute.max_cost) <= 1e-9 &&
                    std::abs(reserved_cost.second - brute.sum_cost) <= 1e-9,
                "FXS reserve split is the brute-force optimum");
    }

    // Top-S larger than the owned pair count gives zero misses, and experts == ranks is valid.
    {
        const ExpertRouteCounts profile{{5, 9, 2, 7}};
        const std::vector<double> base{100, 100, 100, 100};
        const std::vector<double> equal_bus{1, 1, 1, 1};
        const std::vector<double> single_slots{100};
        const std::vector<double> single_bus{1};
        const std::vector<double> single_fixed{3};
        const auto ends = m::plan_expert_ranges(4, profile, base, 0, equal_bus, {}, false);
        require(ends == std::vector<std::uint64_t>({0, 1, 2, 3, 4}),
                "each rank keeps one expert when experts == ranks");
        const auto single =
            m::plan_expert_ranges(4, profile, single_slots, 2, single_bus, single_fixed, true);
        require(single == std::vector<std::uint64_t>({0, 4}), "one rank gets every expert");
    }
}

void validation_cases() {
    const ExpertRouteCounts good{{1, 2, 3, 4}, {4, 3, 2, 1}};
    const std::vector<double> slots{10, 10};
    const std::vector<double> bus{1, 1};
    const std::vector<double> zero_bus{0, 1};
    const std::vector<double> negative_bus{-1, 1};
    const std::vector<double> nan_bus{std::numeric_limits<double>::quiet_NaN(), 1};
    const std::vector<double> negative_slots{-1, 1};
    const std::vector<double> infinite_fixed{std::numeric_limits<double>::infinity(), 0};
    const std::vector<double> short_fixed{1};
    const std::vector<double> long_bus{1, 1, 1};
    const std::vector<double> no_bus{};
    expect_invalid([&] { (void)m::plan_expert_ranges(4, {}, slots, 0, bus, {}, false); },
                   "empty profile");
    expect_invalid([&] {
        const ExpertRouteCounts bad{{1, 2, 3}, {4, 3, 2, 1}};
        (void)m::plan_expert_ranges(4, bad, slots, 0, bus, {}, false);
    }, "profile layer width differs");
    expect_invalid([&] {
        const ExpertRouteCounts bad{{1, 2, 3, 4}, {4, 3, 2}};
        (void)m::plan_expert_ranges(4, bad, slots, 0, bus, {}, false);
    }, "later profile layer width differs");
    expect_invalid([&] {
        const ExpertRouteCounts zero{{0, 0, 0, 0}, {0, 0, 0, 0}};
        (void)m::plan_expert_ranges(4, zero, slots, 0, bus, {}, false);
    }, "profile with no routes");
    expect_invalid([&] { (void)m::plan_expert_ranges(4, good, slots, 0, zero_bus, {}, false); },
                   "zero bus");
    expect_invalid([&] {
        (void)m::plan_expert_ranges(4, good, slots, 0, negative_bus, {}, false);
    }, "negative bus");
    expect_invalid(
        [&] { (void)m::plan_expert_ranges(4, good, slots, 0, nan_bus, {}, false); },
        "NaN bus");
    expect_invalid([&] {
        (void)m::plan_expert_ranges(4, good, negative_slots, 0, bus, {}, false);
    }, "negative cache slots");
    expect_invalid([&] {
        (void)m::plan_expert_ranges(4, good, slots, 0, bus, infinite_fixed, false);
    }, "non-finite fixed work");
    expect_invalid([&] {
        (void)m::plan_expert_ranges(4, good, slots, 0, bus, short_fixed, false);
    }, "fixed work vector length differs");
    expect_invalid([&] {
        (void)m::plan_expert_ranges(4, good, slots, 0, long_bus, {}, false);
    }, "cache slots vector length differs");
    expect_invalid([&] { (void)m::plan_expert_ranges(1, {{7}}, slots, 0, bus, {}, false); },
                   "fewer experts than ranks");
    expect_invalid([&] { (void)m::plan_expert_ranges(4, good, slots, 0, no_bus, {}, false); },
                   "no ranks");
}

} // namespace

int main() {
    try {
        oracle_cases();
        validation_cases();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "Mistral 5 expert plan tests passed\n";
    return 0;
}
