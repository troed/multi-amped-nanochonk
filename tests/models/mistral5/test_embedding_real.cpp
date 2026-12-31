// Mistral 5 token-embedding placements through the public Engine on a real artifact (skipped
// without one or the requested devices):
//   NINFER_MISTRAL5_ARTIFACT        a .ninfer of the family
//   NINFER_MISTRAL5_DENSE_DEVICES   comma-separated device ids (default 0,1)
//   NINFER_MISTRAL5_EXPERTS         host or disk places the routed experts (default host)
//   NINFER_MISTRAL5_TENSOR_SPLIT    optional comma-separated split weights (one per device; default
//                                   equal shares)
//   NINFER_MISTRAL5_IMAGE           optional image file for the vision+MTP parity arm
// The test constructs one two-device dense tensor-parallel Engine per (embedding placement, CUDA
// graph mode), one at a time, with no drafting. Embedding placements are device, host and file;
// graph modes are on and off. Each Engine runs:
//   - a 24-token greedy raw prompt for 16 tokens with logprobs;
//   - an 8-token greedy raw prompt, then a second alternating-token prompt, reusing the same
//     slot-0 plain graph;
//   - a 2600-token raw prompt (wider than the 256-row staging window);
//   - concurrent groups of two and three short raw prompts (pair and triple decode graphs);
//   - a concurrent group of four short raw prompts.
// Generated token ids and content logprob records must match exactly across graph modes and
// across embedding placements, and no Engine may fail.
//
// Task 9 adds drafting parity on the same artifact when it has an mtp component:
//   - explicit MTP with draft_tokens 1, 2 and 3, single and concurrency-2 requests, host vs file
//     embeddings and graphs on/off; three-request MTP at drafts 2 for host/file graphs on/off;
//     exact tokens and logprobs;
//   - context-lookup verify (backend None, lookup_ngram 4) at concurrency 1 and 2 with graphs on,
//     host vs file embeddings; exact tokens and logprobs;
//   - automatic drafting at concurrency 1 with host experts (MTP chosen) for host vs file and
//     for Auto, which must resolve Host beside the resolved MTP backend;
//   - optional vision+MTP parity when NINFER_MISTRAL5_IMAGE is set.
#include "ninfer/engine.h"

#include "artifact/reader.h"
#include "cuda_availability.h"
#include "dense_test_support.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

using ninfer::dense_test::dense_devices;
using ninfer::dense_test::expect;
using ninfer::dense_test::failures;

std::vector<double> tensor_split_from_env() {
    const char* text = std::getenv("NINFER_MISTRAL5_TENSOR_SPLIT");
    if (text == nullptr) { return {}; }
    std::vector<double> out;
    std::stringstream in(text);
    for (std::string part; std::getline(in, part, ',');) {
        if (part.empty()) { throw std::invalid_argument("NINFER_MISTRAL5_TENSOR_SPLIT is empty"); }
        std::size_t used = 0;
        const double value = std::stod(part, &used);
        if (used != part.size()) {
            throw std::invalid_argument("NINFER_MISTRAL5_TENSOR_SPLIT is not a weight list");
        }
        out.push_back(value);
    }
    return out;
}

ExpertResidency experts_from_env() {
    const char* place = std::getenv("NINFER_MISTRAL5_EXPERTS");
    if (place == nullptr || std::string_view(place) == "host") { return ExpertResidency::Host; }
    if (std::string_view(place) == "disk") { return ExpertResidency::Disk; }
    throw std::invalid_argument(
        "NINFER_MISTRAL5_EXPERTS is host or disk for the embedding placement test");
}

std::string_view embedding_name(EmbeddingResidency place) {
    switch (place) {
    case EmbeddingResidency::Device: return "device";
    case EmbeddingResidency::Host: return "host";
    case EmbeddingResidency::File: return "file";
    default: break;
    }
    return "auto";
}

std::string_view graph_name(CudaGraphMode mode) {
    switch (mode) {
    case CudaGraphMode::On: return "on";
    case CudaGraphMode::Off: return "off";
    default: break;
    }
    return "auto";
}

std::vector<TokenId> raw_prompt(std::size_t n, std::uint32_t seed) {
    std::vector<TokenId> out{1};
    std::uint32_t state = seed;
    while (out.size() < n) {
        state = state * 1664525u + 1013904223u;
        out.push_back(TokenId(1000 + (state >> 8) % 60000));
    }
    return out;
}

PromptInput chat(std::string text, bool thinking, const std::vector<std::uint8_t>* image = nullptr) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    if (image != nullptr) {
        MessagePart part;
        part.kind        = MessagePartKind::Media;
        part.media.kind  = MediaKind::Image;
        part.media.bytes = *image;
        user.parts.push_back(std::move(part));
    }
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = std::move(text);
    user.parts.push_back(std::move(part));
    input.messages.push_back(std::move(user));
    input.options.continuation    = PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = thinking;
    return input;
}

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

RequestOptions greedy_logprobs(std::uint32_t tokens, bool raw = true) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.logprobs                = true;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = raw;
    return request;
}

std::string tokens_text(const std::vector<TokenId>& tokens) {
    std::string out;
    for (const TokenId token : tokens) { out += std::to_string(token) + ' '; }
    return out;
}

// The HostPages load check refuses a pinned host block larger than available host memory; only
// that load-time capacity message skips the optional host-expert automatic-MTP arms.
bool host_pinning_load_failure(const std::string& message) {
    return message.starts_with("failed to pin ") &&
           message.find(" MiB of host memory: the host has ") != std::string::npos;
}

bool same_logprobs(const GenerationResult& a, const GenerationResult& b) {
    if (a.content_logprobs.size() != b.content_logprobs.size()) { return false; }
    for (std::size_t i = 0; i < a.content_logprobs.size(); ++i) {
        const TokenLogprob& x = a.content_logprobs[i];
        const TokenLogprob& y = b.content_logprobs[i];
        if (x.id != y.id || x.logprob != y.logprob || x.bytes != y.bytes ||
            x.top_ids != y.top_ids || x.top_values != y.top_values || x.top_bytes != y.top_bytes ||
            x.readout != y.readout) {
            return false;
        }
    }
    return true;
}

struct PlacementReplies {
    GenerationResult short_reply;
    GenerationResult single_reply;
    GenerationResult alternate_reply;
    GenerationResult long_reply;
    std::vector<GenerationResult> pair_group;
    std::vector<GenerationResult> triple_group;
    std::vector<GenerationResult> group;
};

EngineOptions make_options(const char* artifact, const std::vector<int>& ids,
                           const std::vector<double>& split, ExpertResidency experts,
                           EmbeddingResidency embedding, CudaGraphMode graphs,
                           std::uint32_t concurrency = 4, std::uint32_t max_context = 8192) {
    EngineOptions options;
    options.artifact_path         = artifact;
    options.devices               = ids;
    options.tensor_parallel       = true;
    options.tensor_split          = split;
    options.max_context           = max_context;
    options.prefill_chunk         = 3072;
    options.max_concurrency       = concurrency;
    options.expert_residency      = experts;
    options.embedding_residency   = embedding;
    options.cuda_graph_mode       = graphs;
    options.speculative           = SpeculativeOptions{};
    options.speculative.automatic = false;
    options.context_cache.enabled = false;
    options.enable_vision         = false;
    return options;
}

void expect_reply(const GenerationResult& reply, std::size_t tokens, const std::string& name,
                  const std::string& label) {
    expect(reply.generated_token_ids.size() == tokens &&
               reply.finish_reason == FinishReason::OutputLimit,
           name + ": " + label + " completes " + std::to_string(tokens) + " greedy tokens");
    expect(!reply.content_logprobs.empty(),
           name + ": " + label + " publishes content logprobs");
}

std::vector<GenerationResult> run_group(Engine& engine,
                                        std::vector<std::vector<TokenId>> prompts,
                                        RequestOptions request, const std::string& name,
                                        const std::string& label) {
    std::vector<GenerationSubmission> group;
    group.reserve(prompts.size());
    for (auto& prompt : prompts) {
        group.push_back({.prompt  = engine.prepare_tokens(std::move(prompt), false),
                         .options = request});
    }
    auto handles = engine.submit_group(std::move(group));
    expect(handles.size() == prompts.size(),
           name + ": " + label + " submits " + std::to_string(prompts.size()) + " requests");
    std::vector<GenerationResult> replies;
    replies.reserve(handles.size());
    for (auto& handle : handles) {
        replies.push_back(handle.wait());
        expect_reply(replies.back(), request.execution.requested_output_tokens, name,
                     label + " request " + std::to_string(replies.size() - 1));
    }
    return replies;
}

PlacementReplies run_placement(const char* artifact, const std::vector<int>& ids,
                               const std::vector<double>& split, ExpertResidency experts,
                               EmbeddingResidency embedding, CudaGraphMode graphs) {
    const std::string name = std::string(embedding_name(embedding)) + " graphs " +
                             std::string(graph_name(graphs));
    Engine engine(make_options(artifact, ids, split, experts, embedding, graphs));
    expect(engine.options().embedding_residency == embedding,
           name + ": Engine reports the requested embedding placement");
    expect(engine.options().cuda_graph_mode == graphs,
           name + ": Engine reports the requested CUDA graph mode");
    const RequestOptions request16 = greedy_logprobs(16);
    const RequestOptions request8  = greedy_logprobs(8);
    PlacementReplies out;

    out.short_reply =
        engine.generate(engine.prepare_tokens(raw_prompt(24, 7), false), request16);
    expect_reply(out.short_reply, 16, name, "short prompt");

    out.single_reply =
        engine.generate(engine.prepare_tokens(raw_prompt(23, 21), false), request8);
    expect_reply(out.single_reply, 8, name, "single 8-token decode");
    // A second prompt with different tokens and prompt length reuses the same slot-0 graph;
    // stale staged rows would show here or in the preceding multi-token decode.
    out.alternate_reply =
        engine.generate(engine.prepare_tokens(raw_prompt(29, 43), false), request8);
    expect_reply(out.alternate_reply, 8, name, "alternating 8-token decode");

    out.long_reply =
        engine.generate(engine.prepare_tokens(raw_prompt(2600, 7), false), request16);
    expect_reply(out.long_reply, 16, name, "2600-token prompt");

    out.pair_group = run_group(
        engine, {raw_prompt(15, 31), raw_prompt(18, 37)}, request8, name, "pair group");
    out.triple_group = run_group(engine,
                                 {raw_prompt(13, 41), raw_prompt(14, 43), raw_prompt(16, 47)},
                                 request8, name, "triple group");

    std::vector<std::vector<TokenId>> four;
    for (std::uint32_t row = 0; row < 4; ++row) {
        four.push_back(raw_prompt(17 + row, 11 + row));
    }
    out.group = run_group(engine, std::move(four), request16, name, "four-request group");
    expect(!engine.has_failed(), name + ": the Engine has not failed");

    std::vector<std::string> pair_text, triple_text, group_text;
    std::size_t pair_logprobs = 0, triple_logprobs = 0, group_logprobs = 0;
    for (const auto& reply : out.pair_group) {
        pair_text.push_back(tokens_text(reply.generated_token_ids));
        pair_logprobs += reply.content_logprobs.size();
    }
    for (const auto& reply : out.triple_group) {
        triple_text.push_back(tokens_text(reply.generated_token_ids));
        triple_logprobs += reply.content_logprobs.size();
    }
    for (const auto& reply : out.group) {
        group_text.push_back(tokens_text(reply.generated_token_ids));
        group_logprobs += reply.content_logprobs.size();
    }
    std::cout << nlohmann::json{
        {"kind", "embedding_placement"},
        {"placement", embedding_name(embedding)},
        {"graphs", graph_name(graphs)},
        {"short_tokens", tokens_text(out.short_reply.generated_token_ids)},
        {"short_logprobs", out.short_reply.content_logprobs.size()},
        {"single_tokens", tokens_text(out.single_reply.generated_token_ids)},
        {"single_logprobs", out.single_reply.content_logprobs.size()},
        {"alternate_tokens", tokens_text(out.alternate_reply.generated_token_ids)},
        {"alternate_logprobs", out.alternate_reply.content_logprobs.size()},
        {"long_tokens", tokens_text(out.long_reply.generated_token_ids)},
        {"long_logprobs", out.long_reply.content_logprobs.size()},
        {"pair_tokens", pair_text},
        {"pair_logprobs", pair_logprobs},
        {"triple_tokens", triple_text},
        {"triple_logprobs", triple_logprobs},
        {"group_tokens", group_text},
        {"group_logprobs", group_logprobs}}.dump()
              << std::endl;
    return out;
}

void compare_reply(const GenerationResult& got, const std::string& name,
                   const GenerationResult& reference, const std::string& reference_name,
                   const std::string& label) {
    expect(got.generated_token_ids == reference.generated_token_ids,
           name + ": " + label + " tokens match " + reference_name + " (got " +
               tokens_text(got.generated_token_ids) + " against " +
               tokens_text(reference.generated_token_ids) + ")");
    expect(same_logprobs(got, reference),
           name + ": " + label + " content logprobs match " + reference_name + " exactly");
}

void compare_group(const std::vector<GenerationResult>& got, const std::string& name,
                   const std::vector<GenerationResult>& reference,
                   const std::string& reference_name, const std::string& label) {
    expect(got.size() == reference.size(),
           name + ": " + label + " reply count matches " + reference_name);
    for (std::size_t i = 0; i < got.size() && i < reference.size(); ++i) {
        compare_reply(got[i], name, reference[i], reference_name,
                      label + " request " + std::to_string(i));
    }
}

// Acceptance and proposal accounting must match across placements and graph modes, so a wrong
// draft token cannot hide behind matching target outputs.
void compare_speculative(const GenerationResult& got, const std::string& name,
                         const GenerationResult& reference, const std::string& reference_name,
                         const std::string& label) {
    const SpeculativeStats& a = got.speculative;
    const SpeculativeStats& b = reference.speculative;
    const bool same =
        a.enabled == b.enabled && a.rounds == b.rounds &&
        a.drafted_tokens == b.drafted_tokens && a.accepted_tokens == b.accepted_tokens &&
        a.ngram_rounds == b.ngram_rounds &&
        a.ngram_drafted_tokens == b.ngram_drafted_tokens &&
        a.ngram_accepted_tokens == b.ngram_accepted_tokens;
    expect(same, name + ": " + label +
                     " speculative acceptance stats match " + reference_name +
                     " exactly (enabled " + std::to_string(a.enabled) + " vs " +
                     std::to_string(b.enabled) + ", rounds " + std::to_string(a.rounds) + " vs " +
                     std::to_string(b.rounds) + ", drafted " +
                     std::to_string(a.drafted_tokens) + " vs " +
                     std::to_string(b.drafted_tokens) + ", accepted " +
                     std::to_string(a.accepted_tokens) + " vs " +
                     std::to_string(b.accepted_tokens) + ", ngram rounds/drafted/accepted " +
                     std::to_string(a.ngram_rounds) + "/" +
                     std::to_string(a.ngram_drafted_tokens) + "/" +
                     std::to_string(a.ngram_accepted_tokens) + " vs " +
                     std::to_string(b.ngram_rounds) + "/" +
                     std::to_string(b.ngram_drafted_tokens) + "/" +
                     std::to_string(b.ngram_accepted_tokens) + ")");
}

void compare_replies(const PlacementReplies& reference, const std::string& reference_name,
                     const PlacementReplies& got, const std::string& name) {
    compare_reply(got.short_reply, name, reference.short_reply, reference_name, "short prompt");
    compare_reply(got.single_reply, name, reference.single_reply, reference_name,
                  "single 8-token decode");
    compare_reply(got.alternate_reply, name, reference.alternate_reply, reference_name,
                  "alternating 8-token decode");
    compare_reply(got.long_reply, name, reference.long_reply, reference_name,
                  "2600-token prompt");
    compare_group(got.pair_group, name, reference.pair_group, reference_name, "pair group");
    compare_group(got.triple_group, name, reference.triple_group, reference_name, "triple group");
    compare_group(got.group, name, reference.group, reference_name, "four-request group");
}

struct MtpReplies {
    GenerationResult single;
    std::vector<GenerationResult> group;
    double single_ms = 0.0;
    double group_ms  = 0.0;
};

MtpReplies run_mtp(const char* artifact, const std::vector<int>& ids,
                   const std::vector<double>& split, ExpertResidency experts,
                   EmbeddingResidency embedding, CudaGraphMode graphs, std::uint32_t drafts,
                   std::uint32_t concurrency = 2) {
    const std::string name = "mtp drafts " + std::to_string(drafts) + " " +
                             std::string(embedding_name(embedding)) + " graphs " +
                             std::string(graph_name(graphs)) + " concurrency " +
                             std::to_string(concurrency);
    EngineOptions options            = make_options(artifact, ids, split, experts, embedding,
                                                    graphs, concurrency);
    options.speculative.backend      = SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = drafts;
    options.speculative.automatic    = false;
    Engine engine(options);
    expect(engine.options().speculative.backend == SpeculativeBackend::Mtp &&
               engine.options().speculative.draft_tokens == drafts,
           name + ": Engine reports explicit MTP with the requested draft count");
    const RequestOptions request = greedy_logprobs(16);
    MtpReplies out;
    const auto clock = [] { return std::chrono::steady_clock::now(); };
    auto start       = clock();
    out.single       = engine.generate(engine.prepare_tokens(raw_prompt(24, 7), false), request);
    out.single_ms    = std::chrono::duration<double, std::milli>(clock() - start).count();
    expect_reply(out.single, 16, name, "MTP single");
    start = clock();
    std::vector<std::vector<TokenId>> prompts;
    for (std::uint32_t i = 0; i < concurrency; ++i) {
        prompts.push_back(raw_prompt(20 + i, 33 + 8 * i));
    }
    out.group = run_group(engine, prompts, request, name, "MTP group");
    out.group_ms = std::chrono::duration<double, std::milli>(clock() - start).count();
    expect(!engine.has_failed(), name + ": the Engine has not failed");
    expect(out.single.speculative.enabled && out.single.speculative.rounds > 0 &&
               out.single.speculative.drafted_tokens > 0 &&
               out.single.speculative.accepted_tokens > 0,
           name + ": the single request runs accepted MTP rounds");
    std::vector<std::uint64_t> rounds, drafted, accepted;
    for (const auto& reply : out.group) {
        expect(reply.speculative.enabled && reply.speculative.rounds > 0 &&
                   reply.speculative.drafted_tokens > 0 &&
                   reply.speculative.accepted_tokens > 0,
               name + ": each concurrent request runs accepted MTP rounds");
        rounds.push_back(reply.speculative.rounds);
        drafted.push_back(reply.speculative.drafted_tokens);
        accepted.push_back(reply.speculative.accepted_tokens);
    }
    std::vector<std::string> tokens;
    for (const auto& reply : out.group) { tokens.push_back(tokens_text(reply.generated_token_ids)); }
    std::cout << nlohmann::json{{"kind", "mtp"},
                                {"placement", embedding_name(embedding)},
                                {"graphs", graph_name(graphs)},
                                {"drafts", drafts},
                                {"concurrency", concurrency},
                                {"single_tokens", tokens_text(out.single.generated_token_ids)},
                                {"single_rounds", out.single.speculative.rounds},
                                {"single_drafted", out.single.speculative.drafted_tokens},
                                {"single_accepted", out.single.speculative.accepted_tokens},
                                {"single_ms", out.single_ms},
                                {"group_tokens", tokens},
                                {"group_rounds", rounds},
                                {"group_drafted", drafted},
                                {"group_accepted", accepted},
                                {"group_ms", out.group_ms}}
                     .dump()
              << std::endl;
    return out;
}

void compare_mtp(const MtpReplies& reference, const std::string& reference_name,
                 const MtpReplies& got, const std::string& name) {
    compare_reply(got.single, name, reference.single, reference_name, "MTP single");
    compare_speculative(got.single, name, reference.single, reference_name, "MTP single");
    compare_group(got.group, name, reference.group, reference_name, "MTP group");
    expect(got.group.size() == reference.group.size(),
           name + ": MTP group reply count matches " + reference_name);
    for (std::size_t i = 0; i < got.group.size() && i < reference.group.size(); ++i) {
        compare_speculative(got.group[i], name, reference.group[i], reference_name,
                            "MTP group request " + std::to_string(i));
    }
}

struct LookupReplies {
    std::vector<GenerationResult> replies;
    double ms = 0.0;
};

LookupReplies run_lookup(const char* artifact, const std::vector<int>& ids,
                         const std::vector<double>& split, ExpertResidency experts,
                         EmbeddingResidency embedding, CudaGraphMode graphs,
                         std::uint32_t concurrency) {
    const std::string name = "lookup concurrency " + std::to_string(concurrency) + " " +
                             std::string(embedding_name(embedding)) + " graphs " +
                             std::string(graph_name(graphs));
    EngineOptions options            = make_options(artifact, ids, split, experts, embedding,
                                                    graphs, concurrency);
    options.speculative.backend      = SpeculativeBackend::None;
    options.speculative.draft_tokens = 0;
    options.speculative.automatic    = false;
    options.speculative.lookup_ngram = 4;
    Engine engine(options);
    expect(engine.options().speculative.backend == SpeculativeBackend::None &&
               engine.options().speculative.lookup_ngram == 4,
           name + ": Engine reports the context lookup without MTP");
    const RequestOptions request = greedy_logprobs(64, false);
    const std::string text =
        "Repeat this line five times, one a line: the quick brown fox jumps over the lazy dog.";
    LookupReplies out;
    const auto start = std::chrono::steady_clock::now();
    if (concurrency == 1) {
        out.replies.push_back(engine.generate(engine.prepare(chat(text, false)), request));
    } else {
        std::vector<GenerationSubmission> group;
        for (std::uint32_t i = 0; i < concurrency; ++i) {
            group.push_back({.prompt = engine.prepare(chat(text, false)), .options = request});
        }
        for (auto& handle : engine.submit_group(std::move(group))) {
            out.replies.push_back(handle.wait());
        }
    }
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                 .count();
    expect(!engine.has_failed(), name + ": the Engine has not failed");
    std::vector<std::string> tokens;
    for (std::size_t i = 0; i < out.replies.size(); ++i) {
        const auto& reply = out.replies[i];
        expect_reply(reply, 64, name, "request " + std::to_string(i));
        expect(reply.speculative.rounds > 0 && reply.speculative.drafted_tokens > 0 &&
                   reply.speculative.accepted_tokens > 0 &&
                   reply.speculative.ngram_rounds > 0 &&
                   reply.speculative.ngram_drafted_tokens > 0 &&
                   reply.speculative.ngram_accepted_tokens > 0,
               name + ": request " + std::to_string(i) + " runs accepted lookup rounds");
        tokens.push_back(tokens_text(reply.generated_token_ids));
        std::cout << nlohmann::json{{"kind", "lookup"},
                                    {"placement", embedding_name(embedding)},
                                    {"graphs", graph_name(graphs)},
                                    {"concurrency", concurrency},
                                    {"request", i},
                                    {"tokens", tokens.back()},
                                    {"rounds", reply.speculative.rounds},
                                    {"drafted", reply.speculative.drafted_tokens},
                                    {"accepted", reply.speculative.accepted_tokens},
                                    {"ngram_rounds", reply.speculative.ngram_rounds},
                                    {"ngram_drafted",
                                     reply.speculative.ngram_drafted_tokens},
                                    {"ngram_accepted",
                                     reply.speculative.ngram_accepted_tokens},
                                    {"ms", out.ms}}
                         .dump()
                  << std::endl;
    }
    return out;
}

void compare_lookup(const LookupReplies& reference, const std::string& reference_name,
                    const LookupReplies& got, const std::string& name) {
    compare_group(got.replies, name, reference.replies, reference_name, "lookup");
    expect(got.replies.size() == reference.replies.size(),
           name + ": lookup reply count matches " + reference_name);
    for (std::size_t i = 0; i < got.replies.size() && i < reference.replies.size(); ++i) {
        compare_speculative(got.replies[i], name, reference.replies[i], reference_name,
                            "lookup request " + std::to_string(i));
    }
}

void check_auto_placement(const char* artifact, const std::vector<int>& ids,
                          const std::vector<double>& split, ExpertResidency experts,
                          bool has_mtp) {
    {
        const std::string name = "embedding auto File";
        EngineOptions options   = make_options(artifact, ids, split, experts,
                                               EmbeddingResidency::Auto, CudaGraphMode::On, 1, 512);
        Engine engine(options);
        expect(engine.options().embedding_residency == EmbeddingResidency::File,
               name + ": Auto beside off-device experts without drafting resolves File");
        expect(engine.options().speculative.backend == SpeculativeBackend::None,
               name + ": engine reports backend None");
        expect(!engine.has_failed(), name + ": the Engine has not failed");
        const RequestOptions request = greedy_logprobs(16);
        const auto reply =
            engine.generate(engine.prepare_tokens(raw_prompt(24, 7), false), request);
        expect_reply(reply, 16, name, "greedy raw prompt");
        std::cout << nlohmann::json{{"kind", "auto_placement"},
                                    {"placement", "file"},
                                    {"tokens", tokens_text(reply.generated_token_ids)}}
                         .dump()
                  << std::endl;
    }
    if (!has_mtp) {
        std::cout << nlohmann::json{{"kind", "skip"},
                                    {"what", "Auto MTP placement and explicit File MTP"},
                                    {"reason", "artifact has no mtp component"}}
                         .dump()
                  << std::endl;
        return;
    }
    {
        const std::string name = "embedding auto MTP";
        EngineOptions options   = make_options(artifact, ids, split, experts,
                                               EmbeddingResidency::Auto, CudaGraphMode::On, 1, 512);
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 2;
        options.speculative.automatic    = false;
        Engine engine(options);
        expect(engine.options().embedding_residency == EmbeddingResidency::Host,
               name + ": Auto with explicit MTP resolves Host");
        expect(engine.options().speculative.backend == SpeculativeBackend::Mtp &&
                   engine.options().speculative.draft_tokens == 2,
               name + ": engine reports explicit MTP with two drafts");
        expect(!engine.has_failed(), name + ": the Engine has not failed");
        std::cout << nlohmann::json{{"kind", "auto_placement"}, {"placement", "host"}}
                         .dump()
                  << std::endl;
    }
    {
        // Automatic drafting selects MTP (with its lookup width) before embedding resolution; Auto
        // must then keep the mapped host table on the round's critical path.
        const std::string name = "embedding auto automatic MTP";
        EngineOptions options   = make_options(artifact, ids, split, ExpertResidency::Host,
                                               EmbeddingResidency::Auto, CudaGraphMode::On, 1, 512);
        options.speculative.backend      = SpeculativeBackend::None;
        options.speculative.draft_tokens = 0;
        options.speculative.automatic    = true;
        try {
            Engine engine(options);
            const SpeculativeOptions& chosen = engine.options().speculative;
            expect(chosen.backend == SpeculativeBackend::Mtp &&
                       chosen.draft_tokens == SpeculativeOptions::kAutomaticNanoDraftTokens &&
                       chosen.lookup_ngram == SpeculativeOptions::kAutomaticLookupNgram,
                   name + ": automatic drafting resolves MTP with the automatic widths");
            expect(engine.options().embedding_residency == EmbeddingResidency::Host,
                   name + ": Auto with resolved automatic MTP resolves Host");
            const RequestOptions request = greedy_logprobs(24);
            const auto reply =
                engine.generate(engine.prepare_tokens(raw_prompt(16, 7), false), request);
            expect_reply(reply, 24, name, "automatic MTP greedy raw prompt");
            expect(reply.speculative.enabled && reply.speculative.rounds > 0 &&
                       reply.speculative.drafted_tokens > 0 &&
                       reply.speculative.accepted_tokens > 0,
                   name + ": the request runs accepted automatic MTP rounds");
            expect(!engine.has_failed(), name + ": the Engine has not failed");
            std::cout << nlohmann::json{{"kind", "auto_placement"},
                                        {"placement", "host"},
                                        {"automatic", true},
                                        {"tokens", tokens_text(reply.generated_token_ids)},
                                        {"rounds", reply.speculative.rounds}}
                             .dump()
                      << std::endl;
        } catch (const std::exception& error) {
            const std::string message = error.what();
            if (!host_pinning_load_failure(message)) { throw; }
            std::cout << nlohmann::json{{"kind", "auto_placement_skipped"},
                                        {"placement", "host"},
                                        {"what", "automatic MTP"},
                                        {"reason", message}}
                             .dump()
                      << std::endl;
        }
    }
    {
        const auto run = [&](EmbeddingResidency place, const std::string& name) {
            EngineOptions options = make_options(artifact, ids, split, experts, place,
                                                 CudaGraphMode::On, 1, 512);
            options.speculative.backend      = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = 2;
            options.speculative.automatic    = false;
            Engine engine(options);
            expect(engine.options().embedding_residency == place,
                   name + ": Engine reports the requested embedding placement");
            expect(engine.options().speculative.backend == SpeculativeBackend::Mtp &&
                       engine.options().speculative.draft_tokens == 2,
                   name + ": Engine reports explicit MTP with two drafts");
            const RequestOptions request = greedy_logprobs(16);
            const auto reply =
                engine.generate(engine.prepare_tokens(raw_prompt(24, 7), false), request);
            expect_reply(reply, 16, name, "MTP greedy raw prompt");
            expect(reply.speculative.enabled && reply.speculative.rounds > 0,
                   name + ": the request runs MTP rounds");
            expect(!engine.has_failed(), name + ": the Engine has not failed");
            std::cout << nlohmann::json{{"kind", "auto_placement"},
                                        {"placement", embedding_name(place)},
                                        {"mtp", true},
                                        {"tokens", tokens_text(reply.generated_token_ids)}}
                             .dump()
                      << std::endl;
            return reply;
        };
        const auto file = run(EmbeddingResidency::File, "explicit File MTP");
        const auto host = run(EmbeddingResidency::Host, "explicit Host MTP");
        compare_reply(file, "explicit File MTP", host, "explicit Host MTP",
                      "MTP greedy raw prompt");
        compare_speculative(file, "explicit File MTP", host, "explicit Host MTP",
                            "MTP greedy raw prompt");
    }
}

std::optional<GenerationResult> run_auto_mtp(const char* artifact, const std::vector<int>& ids,
                                             const std::vector<double>& split,
                                             ExpertResidency experts,
                                             EmbeddingResidency embedding) {
    const std::string name =
        std::string("auto MTP ") + std::string(embedding_name(embedding)) + " graphs on";
    // Host experts need enough host pinning; 512-token context lowers the load-time estimate.
    EngineOptions options            = make_options(artifact, ids, split, experts, embedding,
                                                    CudaGraphMode::On, 1, 512);
    options.speculative.backend      = SpeculativeBackend::None;
    options.speculative.draft_tokens = 0;
    options.speculative.automatic    = true;
    try {
        Engine engine(options);
        const SpeculativeOptions& chosen = engine.options().speculative;
        expect(chosen.backend == SpeculativeBackend::Mtp &&
                   chosen.draft_tokens == SpeculativeOptions::kAutomaticNanoDraftTokens &&
                   chosen.lookup_ngram == SpeculativeOptions::kAutomaticLookupNgram,
               name + ": Engine chooses MTP with the automatic widths");
        const RequestOptions request = greedy_logprobs(24);
        const auto start = std::chrono::steady_clock::now();
        auto reply =
            engine.generate(engine.prepare_tokens(raw_prompt(16, 7), false), request);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        expect_reply(reply, 24, name, "automatic MTP");
        expect(reply.speculative.enabled && reply.speculative.rounds > 0 &&
                   reply.speculative.drafted_tokens > 0 &&
                   reply.speculative.accepted_tokens > 0,
               name + ": the request runs accepted automatic MTP rounds");
        expect(!engine.has_failed(), name + ": the Engine has not failed");
        std::cout << nlohmann::json{{"kind", "auto_mtp"},
                                    {"placement", embedding_name(embedding)},
                                    {"tokens", tokens_text(reply.generated_token_ids)},
                                    {"rounds", reply.speculative.rounds},
                                    {"drafted", reply.speculative.drafted_tokens},
                                    {"accepted", reply.speculative.accepted_tokens},
                                    {"ms", ms}}
                         .dump()
                  << std::endl;
        return reply;
    } catch (const std::exception& error) {
        const std::string message = error.what();
        if (!host_pinning_load_failure(message)) { throw; }
        std::cout << nlohmann::json{{"kind", "auto_mtp_skipped"},
                                    {"placement", embedding_name(embedding)},
                                    {"reason", message}}
                         .dump()
                  << std::endl;
        return std::nullopt;
    }
}

std::optional<GenerationResult> run_vision_mtp(const char* artifact, const std::vector<int>& ids,
                                               const std::vector<double>& split,
                                               ExpertResidency experts,
                                               EmbeddingResidency embedding,
                                               CudaGraphMode graphs, const char* image_path) {
    const std::string name =
        "vision MTP " + std::string(embedding_name(embedding)) + " graphs " +
        std::string(graph_name(graphs));
    const std::vector<std::uint8_t> image = read_bytes(image_path);
    expect(!image.empty(), name + ": the image file reads");
    if (image.empty()) { return std::nullopt; }
    EngineOptions options            = make_options(artifact, ids, split, experts, embedding,
                                                    graphs, 1);
    options.enable_vision            = true;
    options.speculative.backend      = SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 2;
    options.speculative.automatic    = false;
    Engine engine(options);
    const RequestOptions request = greedy_logprobs(16, false);
    const auto start = std::chrono::steady_clock::now();
    auto reply = engine.generate(
        engine.prepare(chat("Describe this image in one sentence.", false, &image)), request);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count();
    expect(!reply.generated_token_ids.empty() && !reply.content_logprobs.empty(),
           name + ": the image prompt publishes tokens and logprobs");
    expect(reply.speculative.enabled && reply.speculative.rounds > 0 &&
               reply.speculative.drafted_tokens > 0 &&
               reply.speculative.accepted_tokens > 0,
           name + ": the image request runs accepted MTP rounds");
    expect(!engine.has_failed(), name + ": the Engine has not failed");
    std::cout << nlohmann::json{{"kind", "vision_mtp"},
                                {"placement", embedding_name(embedding)},
                                {"graphs", graph_name(graphs)},
                                {"tokens", tokens_text(reply.generated_token_ids)},
                                {"rounds", reply.speculative.rounds},
                                {"accepted", reply.speculative.accepted_tokens},
                                {"ms", ms}}
                     .dump()
              << std::endl;
    return reply;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP Mistral 5 embedding placements: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    std::vector<int> ids;
    std::vector<double> split;
    ExpertResidency experts;
    try {
        ids     = dense_devices();
        split   = tensor_split_from_env();
        experts = experts_from_env();
        if (split.empty()) { split.assign(ids.size(), 1.0); }
    } catch (const std::exception& error) {
        std::cerr << "FAIL environment: " << error.what() << '\n';
        return 1;
    }
    int device_count = 0;
    const cudaError_t count_error = cudaGetDeviceCount(&device_count);
    if (count_error != cudaSuccess) {
        if (ninfer::test::cuda_unavailable(count_error)) {
            std::cout << "SKIP Mistral 5 embedding placements: CUDA unavailable\n";
            return 77;
        }
        std::cerr << "FAIL cudaGetDeviceCount: " << cudaGetErrorString(count_error) << '\n';
        return 1;
    }
    if (std::any_of(ids.begin(), ids.end(),
                    [&](int id) { return id < 0 || id >= device_count; })) {
        std::cout << "SKIP Mistral 5 embedding placements: requested devices unavailable\n";
        return 77;
    }
    std::cout << "Mistral 5 embedding placements: " << ids.size() << " devices, experts "
              << (experts == ExpertResidency::Host ? "host" : "disk")
              << ", graphs on/off, no drafting\n";

    try {
        {
            const std::string name = "explicit File embedding on another family";
            EngineOptions options;
            options.artifact_path       = std::filesystem::temp_directory_path() /
                                    "ninfer-mistral5-embedding-non-mistral5-test.ninfer";
            options.embedding_residency = EmbeddingResidency::File;
            bool rejected               = false;
            try {
                Engine engine(options);
            } catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find(
                               "--embedding-residency file applies to Mistral 5 Nano artifacts") !=
                           std::string::npos;
            }
            expect(rejected, name + ": Engine rejects explicit File for a non-Mistral 5 artifact");
        }

        const bool has_mtp = artifact::Reader(artifact).directory().components.contains("mtp");

        check_auto_placement(artifact, ids, split, experts, has_mtp);

        // Context-lookup verification with target embeddings in host or file storage. With two
        // concurrent requests the round verifies both rows through the pair-verify graph.
        for (const std::uint32_t concurrency : {1U, 2U}) {
            const auto host =
                run_lookup(artifact, ids, split, experts, EmbeddingResidency::Host,
                           CudaGraphMode::On, concurrency);
            const auto file =
                run_lookup(artifact, ids, split, experts, EmbeddingResidency::File,
                           CudaGraphMode::On, concurrency);
            const std::string host_name =
                "lookup host graphs on concurrency " + std::to_string(concurrency);
            const std::string file_name =
                "lookup file graphs on concurrency " + std::to_string(concurrency);
            compare_lookup(host, host_name, file, file_name);
        }

        if (!has_mtp) {
            std::cout << nlohmann::json{{"kind", "skip"},
                                        {"what", "MTP, auto-MTP and vision+MTP drafting"},
                                        {"reason", "artifact has no mtp component"}}
                             .dump()
                      << std::endl;
        } else {
            for (std::uint32_t drafts = 1; drafts <= 3; ++drafts) {
                const auto host = run_mtp(artifact, ids, split, experts,
                                          EmbeddingResidency::Host, CudaGraphMode::On, drafts);
                const auto host_off = run_mtp(artifact, ids, split, experts,
                                              EmbeddingResidency::Host, CudaGraphMode::Off,
                                              drafts);
                const auto file_on = run_mtp(artifact, ids, split, experts,
                                             EmbeddingResidency::File, CudaGraphMode::On, drafts);
                const auto file_off = run_mtp(artifact, ids, split, experts,
                                              EmbeddingResidency::File, CudaGraphMode::Off, drafts);
                const std::string host_name = "mtp host graphs on drafts " +
                                              std::to_string(drafts);
                const std::string host_off_name = "mtp host graphs off drafts " +
                                                  std::to_string(drafts);
                const std::string file_on_name = "mtp file graphs on drafts " +
                                                 std::to_string(drafts);
                const std::string file_off_name = "mtp file graphs off drafts " +
                                                  std::to_string(drafts);
                compare_mtp(host, host_name, host_off, host_off_name);
                compare_mtp(host, host_name, file_on, file_on_name);
                compare_mtp(file_on, file_on_name, file_off, file_off_name);
            }

            // Three concurrent MTP requests at two drafts verify widths (2, 2, 2): host and
            // file embeddings, graphs on against graphs off and against each other.
            {
                constexpr std::uint32_t drafts      = 2;
                constexpr std::uint32_t concurrency = 3;
                const auto host = run_mtp(artifact, ids, split, experts,
                                          EmbeddingResidency::Host, CudaGraphMode::On, drafts,
                                          concurrency);
                const auto host_off = run_mtp(artifact, ids, split, experts,
                                              EmbeddingResidency::Host, CudaGraphMode::Off, drafts,
                                              concurrency);
                const auto file_on = run_mtp(artifact, ids, split, experts,
                                             EmbeddingResidency::File, CudaGraphMode::On, drafts,
                                             concurrency);
                const auto file_off = run_mtp(artifact, ids, split, experts,
                                              EmbeddingResidency::File, CudaGraphMode::Off, drafts,
                                              concurrency);
                const std::string host_name     = "mtp host graphs on drafts 2 concurrency 3";
                const std::string host_off_name = "mtp host graphs off drafts 2 concurrency 3";
                const std::string file_on_name  = "mtp file graphs on drafts 2 concurrency 3";
                const std::string file_off_name = "mtp file graphs off drafts 2 concurrency 3";
                compare_mtp(host, host_name, host_off, host_off_name);
                compare_mtp(host, host_name, file_on, file_on_name);
                compare_mtp(file_on, file_on_name, file_off, file_off_name);
            }

            // Automatic drafting at concurrency 1 with host experts chooses MTP; both embedding
            // placements must give the same tokens and logprobs. A host that cannot pin the
            // experts reports the load-time message instead of failing the parity test.
            const auto auto_host = run_auto_mtp(artifact, ids, split, experts,
                                                EmbeddingResidency::Host);
            const auto auto_file = run_auto_mtp(artifact, ids, split, experts,
                                                EmbeddingResidency::File);
            if (auto_host && auto_file) {
                compare_reply(*auto_file, "auto MTP file", *auto_host, "auto MTP host",
                              "automatic MTP");
                compare_speculative(*auto_file, "auto MTP file", *auto_host, "auto MTP host",
                                    "automatic MTP");
            } else {
                std::cout << nlohmann::json{{"kind", "auto_mtp_parity_skipped"},
                                            {"host_ran", auto_host.has_value()},
                                            {"file_ran", auto_file.has_value()}}
                                 .dump()
                          << std::endl;
            }

            if (const char* image = std::getenv("NINFER_MISTRAL5_IMAGE")) {
                if (artifact::Reader(artifact).directory().components.contains("vision")) {
                    const auto vision_host =
                        run_vision_mtp(artifact, ids, split, experts,
                                       EmbeddingResidency::Host, CudaGraphMode::On, image);
                    const auto vision_file =
                        run_vision_mtp(artifact, ids, split, experts,
                                       EmbeddingResidency::File, CudaGraphMode::On, image);
                    if (vision_host && vision_file) {
                        compare_reply(*vision_file, "vision MTP file", *vision_host,
                                      "vision MTP host", "image MTP");
                        compare_speculative(*vision_file, "vision MTP file", *vision_host,
                                            "vision MTP host", "image MTP");
                    }
                } else {
                    std::cout << nlohmann::json{{"kind", "skip"},
                                                {"what", "vision+MTP"},
                                                {"reason", "artifact has no vision component"}}
                                     .dump()
                              << std::endl;
                }
            } else {
                std::cout << nlohmann::json{{"kind", "skip"},
                                            {"what", "vision+MTP"},
                                            {"reason", "NINFER_MISTRAL5_IMAGE unset"}}
                                 .dump()
                          << std::endl;
            }
        }

        constexpr std::array<CudaGraphMode, 2> modes{CudaGraphMode::On, CudaGraphMode::Off};
        constexpr std::array<EmbeddingResidency, 3> places{EmbeddingResidency::Device,
                                                            EmbeddingResidency::Host,
                                                            EmbeddingResidency::File};
        std::array<std::vector<PlacementReplies>, modes.size()> results;
        std::array<std::vector<std::string>, modes.size()> names;
        for (std::size_t m = 0; m < modes.size(); ++m) {
            results[m].reserve(places.size());
            names[m].reserve(places.size());
            for (const EmbeddingResidency place : places) {
                names[m].push_back(std::string(embedding_name(place)) + " graphs " +
                                   std::string(graph_name(modes[m])));
                results[m].push_back(run_placement(artifact, ids, split, experts, place, modes[m]));
            }
            compare_replies(results[m][0], names[m][0], results[m][1], names[m][1]);
            compare_replies(results[m][0], names[m][0], results[m][2], names[m][2]);
        }
        for (std::size_t p = 0; p < places.size(); ++p) {
            compare_replies(results[0][p], names[0][p], results[1][p], names[1][p]);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL Mistral 5 embedding placements: " << error.what() << '\n';
        return 1;
    }

    if (failures) {
        std::cerr << "FAILED Mistral 5 embedding placements: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "PASS Mistral 5 embedding placements\n";
    return 0;
}
