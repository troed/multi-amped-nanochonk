#pragma once

// GET /metrics in the Prometheus text format. The llamacpp:-prefixed series keep llama.cpp's
// --metrics names and meanings, so dashboards and autoscalers built against it read this server
// unchanged: computed prefill tokens (prefix-cache hits excluded) against prefill execution time,
// committed decode tokens against decode execution time. Both come from the Engine's live
// RuntimeStats, so rates advance during a long request instead of jumping at its completion. The
// ninfer:-prefixed series report what llama.cpp has no name for.

#include "core/gpu_telemetry.h"
#include "serve/generation_service.h"
#include "serve/load_report.h"

#include <cstdint>
#include <map>
#include <mutex>
#include <span>
#include <string>

namespace ninfer::serve {

// One served model's live activity for the model-labelled gauges. `instance` identifies the
// Engine instances behind the model: changing it (a reload or a changed set of copies) resets the
// recent-rate estimate. Counters are summed across the model's copies.
struct ModelActivity {
    std::string model_name;
    std::uint64_t instance         = 0;
    std::uint64_t prefill_tokens   = 0;
    std::uint64_t decode_tokens    = 0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    std::uint32_t running_requests = 0;
    std::uint32_t waiting_requests = 0;
};

class ServeMetrics {
public:
    // Accumulates one completed request. Called from the request-done funnel, so every protocol
    // and both streaming modes count exactly once.
    void record_done(const GenerationOutcome& outcome);
    // Counts one accepted request that ended in an error instead of an outcome.
    void record_failure();
    // Counts one request refused before it reached the Engine (one per request_rejected event):
    // overload, an invalid or oversized prompt or media.
    void record_rejection();

    // `models` are the served models observed at this scrape; `gpus` are the NVML readings of the
    // process's devices (ninfer::read_gpu_telemetry()); a field NVML did not read gives no sample.
    // Recent throughput rates are refreshed here from the counters' delta over the active work
    // since the previous scrape and retained across idle scrapes.
    [[nodiscard]] std::string render(
        const LoadCapacity& capacity, const LoadSample& sample,
        std::span<const ModelActivity> models = {},
        std::span<const ninfer::GpuReading> gpus = {}) const;

private:
    struct ModelRateState {
        std::uint64_t instance         = 0;
        std::uint64_t prefill_tokens   = 0;
        std::uint64_t decode_tokens    = 0;
        double prefill_seconds         = 0.0;
        double decode_seconds          = 0.0;
        double prefill_rate            = 0.0;
        double decode_rate             = 0.0;
        bool prefill_rate_established  = false;
        bool decode_rate_established   = false;
    };

    mutable std::mutex mutex_;
    mutable std::map<std::string, ModelRateState> model_rates_;
    std::uint64_t requests_total_                = 0;
    std::uint64_t requests_failed_total_         = 0;
    std::uint64_t requests_rejected_total_       = 0;
    std::uint64_t prefix_cache_hit_tokens_total_ = 0;
    std::uint64_t draft_tokens_total_            = 0;
    std::uint64_t draft_accepted_tokens_total_   = 0;
    std::uint64_t bad_words_rewinds_total_        = 0;
    std::uint64_t bad_words_dropped_tokens_total_ = 0;
    double bad_words_rewind_seconds_total_        = 0.0;
};

} // namespace ninfer::serve
