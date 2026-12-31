// Mistral 5 dense tensor parallelism: the divided draft head in the executor, on a real
// artifact (skipped without one or its proposal/head binding):
//   NINFER_MISTRAL5_ARTIFACT        a .ninfer of the family
//   NINFER_MISTRAL5_DENSE_DEVICES   comma-separated device ids (default 0,1)
//   NINFER_MISTRAL5_EXPERTS         device, host or disk places the routed experts (default disk)
//   NINFER_MISTRAL5_EMBEDDING       device (default), host or file places the token embedding
//   NINFER_MISTRAL5_LORA            optional, a LoRA adapter of the artifact
//   NINFER_MISTRAL5_IMAGE           optional, an image file for the vision checks
//   NINFER_MISTRAL5_VISION_RESIDENCY resident (default) or overlay (streamed from pinned memory)
#include "artifact/reader.h"
#include "core/device.h"
#include "dense_test_support.h"
#include "models/mistral5/executor.h"
#include "models/mistral5/lora.h"
#include "models/mistral5/model.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "ninfer/ops/linear.h"
#include "real_load.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace mistral5 = ninfer::models::mistral5;
namespace qwen     = ninfer::models::qwen3_5;

using namespace ninfer::dense_test;

mistral5::Options make_options(bool dense_parallel, bool cuda_graphs, std::uint32_t mtp_tokens,
                               bool train_vision) {
    mistral5::Options options;
    options.max_context        = 2048;
    options.sequences          = 3;
    options.prefill_chunk      = 256;
    options.lookup_tokens      = 4;
    options.trail_rows         = 8;
    options.mtp_tokens         = mtp_tokens;
    options.holds              = true;
    options.image_blocks       = true;
    options.image_cells        = train_vision ? 1024U : 0U;
    options.expert_parallel    = true;
    options.expert_cache_bytes = 0;
    options.dense_parallel     = dense_parallel;
    options.cuda_graphs        = cuda_graphs;
    return options;
}

struct DraftResult {
    std::vector<int> tokens;
    std::vector<float> confidence;
};

DraftResult run_draft(mistral5::Executor& executor, std::span<const std::uint32_t> slots,
                      std::span<const int> anchors, std::uint32_t steps, float floor = 0.0F,
                      bool joint = false) {
    DraftResult out;
    out.tokens.resize(slots.size() * steps);
    out.confidence.resize(slots.size() * steps);
    executor.draft(slots, anchors, steps, std::span<int>(out.tokens),
                   std::span<float>(out.confidence), floor, joint);
    return out;
}

DraftResult run_one(mistral5::Executor& executor, std::uint32_t slot, int anchor,
                    std::uint32_t steps, float floor = 0.0F, bool joint = false) {
    const std::array<std::uint32_t, 1> slots{slot};
    const std::array<int, 1> anchors{anchor};
    return run_draft(executor, std::span<const std::uint32_t>(slots),
                     std::span<const int>(anchors), steps, floor, joint);
}

void expect_equal_draft(const DraftResult& a, const DraftResult& b, const std::string& what) {
    expect(a.tokens == b.tokens, what + " tokens are equal");
    expect(a.confidence == b.confidence, what + " confidences are equal");
}

void expect_valid_draft(const DraftResult& draft, int domain, const std::string& label) {
    for (std::size_t i = 0; i < draft.tokens.size(); ++i) {
        expect(draft.tokens[i] >= 0 && draft.tokens[i] < domain,
               label + " token " + std::to_string(i) + " is in the vocabulary");
        const float p = draft.confidence[i];
        expect(std::isfinite(p) && p >= 0.0F && p <= 1.0001F,
               label + " confidence " + std::to_string(i) + " is a finite probability");
    }
}

void expect_zero_tail(const DraftResult& draft, std::size_t from, const std::string& label) {
    for (std::size_t i = from; i < draft.tokens.size(); ++i) {
        expect(draft.tokens[i] == 0,
               label + " tail token " + std::to_string(i) + " is zero");
        expect(draft.confidence[i] == 0.0F,
               label + " tail confidence " + std::to_string(i) + " is zero");
    }
}

std::vector<std::uint8_t> read_bytes(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 dense draft: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    std::vector<int> ids;
    ExpertResidency place;
    EmbeddingResidency embedding;
    try {
        ids       = dense_devices();
        place     = experts_place();
        embedding = test::embedding_residency_from_env();
    } catch (const std::exception& error) {
        std::cerr << "FAIL environment: " << error.what() << '\n';
        return 1;
    }
    const char* lora_path  = std::getenv("NINFER_MISTRAL5_LORA");
    const char* image_path = std::getenv("NINFER_MISTRAL5_IMAGE");
    bool stream_vision     = false;
    if (image_path != nullptr) {
        const char* residency = std::getenv("NINFER_MISTRAL5_VISION_RESIDENCY");
        if (residency != nullptr && std::string_view(residency) == "overlay") {
            stream_vision = true;
        } else if (residency != nullptr && std::string_view(residency) != "resident") {
            std::cerr << "FAIL NINFER_MISTRAL5_VISION_RESIDENCY is resident or overlay\n";
            return 1;
        }
    }
    const bool train_vision = image_path != nullptr;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess ||
        std::any_of(ids.begin(), ids.end(), [&](int id) { return id < 0 || id >= device_count; })) {
        std::cout << "SKIP Mistral 5 dense draft: requested devices unavailable\n";
        return 77;
    }
    auto reader = std::make_shared<artifact::Reader>(artifact_path);
    if (reader->directory().bindings.find("proposal/head") ==
        reader->directory().bindings.end()) {
        std::cout << "SKIP Mistral 5 dense draft: artifact has no proposal/head binding\n";
        return 77;
    }
    std::cout << "Mistral 5 dense draft devices " << ids.size() << ", experts "
              << (place == ExpertResidency::Disk ? "disk"
                  : place == ExpertResidency::Host ? "host"
                                                   : "device")
              << ", embedding " << test::embedding_residency_name(embedding)
              << ", vision " << (train_vision ? (stream_vision ? "streamed" : "resident") : "off")
              << '\n';

    DeviceContext device(ids);
    device.bind_to_current_thread();
    const std::vector<double> dense_split(ids.size(), 1.0);
    const std::vector<double> expert_split =
        place == ExpertResidency::Device ? std::vector<double>(ids.size(), 1.0)
                                         : std::vector<double>{};
    const auto load_dense = [&](bool draft_head) {
        return mistral5::load(*reader, artifact_path, place, {}, /*mtp*/ true, draft_head,
                              train_vision, stream_vision, embedding, device, nullptr,
                              expert_split, {}, dense_split, {}, {}, 0, false,
                              std::shared_ptr<const artifact::Reader>(reader));
    };

    // Baseline: dense load without the stored draft head; the executor's peer workspace holds no
    // split draft buffers.
    std::vector<std::uint64_t> baseline(ids.size(), 0);
    {
        auto model = load_dense(false);
        expect(model != nullptr, "dense baseline model loads");
        if (model) {
            std::shared_ptr<const mistral5::Lora> baseline_lora;
            if (lora_path != nullptr) {
                auto loaded = mistral5::load_lora({{.path = lora_path, .scale = 1.0F}}, *model);
                baseline_lora = std::make_shared<const mistral5::Lora>(std::move(loaded.edits));
                if (!baseline_lora || baseline_lora->adapters == 0) {
                    std::cerr << "FAIL Mistral 5 dense draft baseline loaded no LoRA adapter\n";
                    return 1;
                }
            }
            auto options     = make_options(true, false, 3, train_vision);
            options.lora     = baseline_lora;
            mistral5::Executor executor(*model, device, std::move(options));
            for (std::size_t r = 1; r < ids.size(); ++r) {
                baseline[r] = executor.rank_memory(r).workspace_bytes;
            }
        }
    }
    if (failures != 0) {
        std::cerr << "FAILED Mistral 5 dense draft: baseline load failed\n";
        return 1;
    }
    std::cout << "Mistral 5 dense draft: baseline workspace recorded" << std::flush;

    // Split draft head: peer workspace grows by its hidden-state input and per-rank linear
    // workspace; eager and graph drafts are bit-identical with all slots, floors, snapshots,
    // branches and the target path checked against the whole-rank reference.
    {
        auto model = load_dense(true);
        expect(model != nullptr, "dense draft-head model loads");
        if (model) {
            expect(model->mtp.has_value(), "dense draft-head load keeps the MTP block");
            if (model->mtp) {
                expect(!model->mtp->head.has_value(),
                       "dense draft-head load leaves the whole draft head unset");
                expect(model->mtp->head_shares.size() == model->shares.size(),
                       "dense draft-head load has one head piece per rank");
                if (model->mtp->head_shares.size() == model->shares.size()) {
                    const int hidden = model->hidden();
                    {
                        mistral5::Executor executor(*model, device,
                                                    make_options(true, false, 3, train_vision));
                        for (std::size_t r = 1; r < ids.size(); ++r) {
                            const std::int64_t rows = model->shares[r].head_end -
                                                      model->shares[r].head_begin;
                            const std::size_t capacity = std::max<std::size_t>(
                                ops::linear_workspace_capacity_bytes(
                                    model->mtp->head_shares[r].qtype, rows, hidden,
                                    ops::LinearPolicy::AllowA8, 1, 1),
                                std::size_t{256});
                            const std::uint64_t expected =
                                baseline[r] + std::size_t(hidden) * sizeof(std::uint16_t) +
                                capacity;
                            const std::uint64_t actual = executor.rank_memory(r).workspace_bytes;
                            if (actual != expected) {
                                std::cout << "draft head peer " << r << " workspace " << actual
                                          << ", expected " << expected << " (baseline "
                                          << baseline[r] << ", draft_input "
                                          << std::size_t(hidden) * sizeof(std::uint16_t)
                                          << ", head capacity " << capacity << ")\n";
                            }
                            expect(actual == expected,
                                   "split draft head peer " + std::to_string(r) +
                                       " workspace equals baseline plus split buffers");
                        }
                    }

                    std::shared_ptr<const mistral5::Lora> lora;
                    if (lora_path != nullptr) {
                        auto loaded = mistral5::load_lora({{.path = lora_path, .scale = 1.0F}}, *model);
                        lora = std::make_shared<const mistral5::Lora>(std::move(loaded.edits));
                        if (!lora || lora->adapters == 0) {
                            std::cerr << "FAIL Mistral 5 dense draft loaded no LoRA adapter\n";
                            return 1;
                        }
                    }
                    std::cout << "\nMistral 5 dense draft lora " << (lora ? "on" : "off") << std::endl;
                    const int domain = int(model->resources().public_token_count);
                    const std::vector<float> lora_on(lora ? lora->adapters : 0, 1.0F);
                    const std::vector<float> lora_off(lora ? lora->adapters : 0, 0.0F);
                    const std::array<std::uint64_t, 2> lora_key_on{0x5151ULL, 0x6262ULL};
                    const std::array<std::uint64_t, 2> lora_key_off{0ULL, 0ULL};

                    std::vector<std::int32_t> parity_prompt;
                    std::vector<float> parity_prompt_logits, parity_verify_logits,
                        parity_decode_logits, lora_off_dense;
                    std::vector<std::int32_t> parity_verify_tokens;
                    std::vector<int> parity_drafts;
                    int parity_anchor    = 0;
                    std::uint32_t parity_kept = 0;
                    std::int32_t parity_follow = 0;
                    const std::vector<std::int32_t> lora_prompt = tokens(24, 250);

                    {
                        mistral5::Options eager_options =
                            make_options(true, false, 3, train_vision);
                        eager_options.lora   = lora;
                        mistral5::Options graph_options =
                            make_options(true, true, 3, train_vision);
                        graph_options.lora = lora;
                        mistral5::Executor eager(*model, device, std::move(eager_options));
                        mistral5::Executor graph(*model, device, std::move(graph_options));
                        std::cout << "Mistral 5 dense draft: split executors constructed" << std::endl;
                        eager.warm_up();
                        std::cout << "Mistral 5 dense draft: eager warm_up done" << std::endl;
                        graph.warm_up();
                        std::cout << "Mistral 5 dense draft: graph warm_up done" << std::endl;

                        if (lora) {
                            for (std::uint32_t slot = 0; slot < 3; ++slot) {
                                eager.set_lora(slot, lora_on, lora_key_on);
                                graph.set_lora(slot, lora_on, lora_key_on);
                            }
                        }

                        std::array<std::vector<std::int32_t>, 3> prompts;
                        std::array<int, 3> anchors{};
                        std::array<std::vector<float>, 3> prompt_logits;
                        for (std::uint32_t slot = 0; slot < 3; ++slot) {
                            prompts[slot] = tokens(24 + 7 * slot, 210 + slot);
                            eager.reset(slot);
                            graph.reset(slot);
                            if (lora) {
                                eager.set_lora(slot, lora_on, lora_key_on);
                                graph.set_lora(slot, lora_on, lora_key_on);
                            }
                            eager.forward(slot, prompts[slot], 1);
                            graph.forward(slot, prompts[slot], 1);
                            const auto eager_logits  = host_logits(eager, 1);
                            const auto graph_logits  = host_logits(graph, 1);
                            expect(eager_logits.size() == std::size_t(mistral5::vocab),
                                   "dense draft prompt logits cover the vocabulary");
                            compare_rows("split prompt slot " + std::to_string(slot) +
                                             " eager vs graph",
                                         eager_logits, graph_logits, 1, domain, 0.0);
                            anchors[slot] =
                                argmax(row_of(eager_logits, 1, 0), domain);
                            prompt_logits[slot] = eager_logits;
                        }

                        std::array<std::array<DraftResult, 4>, 3> base;
                        for (std::uint32_t slot = 0; slot < 3; ++slot) {
                            for (std::uint32_t steps = 1; steps <= 3; ++steps) {
                                const std::array<std::uint32_t, 1> slots{slot};
                                const std::array<int, 1> slot_anchors{anchors[slot]};
                                DraftResult e = run_draft(eager, slots, slot_anchors, steps);
                                DraftResult g = run_draft(graph, slots, slot_anchors, steps);
                                const std::string label =
                                    "slot " + std::to_string(slot) + " steps " +
                                    std::to_string(steps);
                                expect_equal_draft(e, g, "eager vs graph " + label);
                                expect_valid_draft(e, domain, "split draft " + label);
                                base[slot][steps] = std::move(e);
                            }
                        }

                        for (int slot = 2; slot >= 0; --slot) {
                            for (int steps = 3; steps >= 1; --steps) {
                                const std::array<std::uint32_t, 1> slots{
                                    std::uint32_t(slot)};
                                const std::array<int, 1> slot_anchors{anchors[slot]};
                                DraftResult e = run_draft(eager, slots, slot_anchors,
                                                          std::uint32_t(steps));
                                DraftResult g = run_draft(graph, slots, slot_anchors,
                                                          std::uint32_t(steps));
                                const std::string label =
                                    "slot " + std::to_string(slot) + " steps " +
                                    std::to_string(steps);
                                expect_equal_draft(e, g, "repeated eager vs graph " + label);
                                expect(e.tokens == base[slot][steps].tokens &&
                                           e.confidence == base[slot][steps].confidence,
                                       "repeated alternating-slot draft " + label +
                                           " reproduces the first pass bit for bit");
                            }
                        }

                        {
                            const std::array<std::uint32_t, 1> slots{1};
                            const std::array<int, 1> slot_anchors{anchors[1]};
                            DraftResult e = run_draft(eager, slots, slot_anchors, 2);
                            DraftResult g = run_draft(graph, slots, slot_anchors, 2);
                            expect_equal_draft(e, g, "immediate repeat slot 1 eager vs graph");
                            expect(e.tokens == base[1][2].tokens &&
                                       e.confidence == base[1][2].confidence,
                                   "immediate repeated draft is bit-identical");
                        }

                        for (std::uint32_t slot = 0; slot < 3; ++slot) {
                            int alternate = (anchors[slot] + 137 + int(slot) * 911) % domain;
                            if (alternate == anchors[slot]) { alternate = (alternate + 1) % domain; }
                            const std::array<std::uint32_t, 1> slots{slot};
                            const std::array<int, 1> slot_anchors{alternate};
                            DraftResult e =
                                run_draft(eager, slots, slot_anchors, 2);
                            DraftResult g =
                                run_draft(graph, slots, slot_anchors, 2);
                            DraftResult e2 =
                                run_draft(eager, slots, slot_anchors, 2);
                            const std::string label = "slot " + std::to_string(slot);
                            expect_equal_draft(e, g,
                                               "varied-anchor eager vs graph " + label);
                            expect(e.tokens == e2.tokens && e.confidence == e2.confidence,
                                   "varied-anchor draft repeats exactly " + label);
                            expect_valid_draft(e, domain,
                                               "varied-anchor split draft " + label);
                        }

                        for (const bool joint : {false, true}) {
                            for (const float floor : {0.0F, 1.0F}) {
                                DraftResult e = run_one(eager, 0, anchors[0], 3, floor, joint);
                                DraftResult g = run_one(graph, 0, anchors[0], 3, floor, joint);
                                const std::string label =
                                    std::string("floor ") + std::to_string(floor) +
                                    (joint ? " joint" : " plain");
                                expect_equal_draft(e, g, label + " eager vs graph");
                                expect_valid_draft(e, domain, label + " split draft");
                                if (floor == 0.0F) {
                                    expect(e.tokens == base[0][3].tokens &&
                                               e.confidence == base[0][3].confidence,
                                           label + " matches the unfloored draft");
                                } else {
                                    expect_zero_tail(e, 1, label);
                                    expect_zero_tail(g, 1, label + " graph");
                                    expect(e.confidence[0] > 0.0F,
                                           label + " keeps a positive first probability");
                                }
                            }
                        }

                        {
                            bool threw = false;
                            const std::array<std::uint32_t, 1> one{0};
                            const std::array<int, 1> anchor{anchors[0]};
                            std::array<int, 4> drafts{};
                            std::array<float, 4> confidence{};
                            try {
                                eager.draft(one, anchor, 4, std::span<int>(drafts),
                                            std::span<float>(confidence));
                            } catch (const std::invalid_argument& error) {
                                threw = true;
                                expect(std::string_view(error.what()).find("draft steps") !=
                                           std::string_view::npos,
                                       "split draft steps guard names draft steps");
                            } catch (const std::exception& error) {
                                expect(false, std::string("wrong exception for draft steps: ") +
                                                  error.what());
                            }
                            expect(threw, "split draft rejects steps above mtp_tokens");
                        }

                        // Verify the anchor and its drafts, commit the kept prefix, then decode.
                        {
                            const auto& drafts3 = base[0][3];
                            expect(drafts3.tokens.size() == 3, "three-draft result has 3 tokens");
                            const std::array<std::uint32_t, 1> slot0{0};
                            const std::array<std::int32_t, 4> verify_tokens{
                                anchors[0], drafts3.tokens[0], drafts3.tokens[1],
                                drafts3.tokens[2]};
                            const std::array<std::uint32_t, 1> width{4};
                            eager.verify(slot0, verify_tokens, width);
                            graph.verify(slot0, verify_tokens, width);
                            const auto verify_eager = host_logits(eager, 4);
                            const auto verify_graph = host_logits(graph, 4);
                            compare_rows("split verify anchor and three drafts eager vs graph",
                                         verify_eager, verify_graph, 4, domain, 0.0);
                            expect(eager.position(0) == prompts[0].size() + 4 &&
                                       graph.position(0) == eager.position(0),
                                   "split verify advances slot 0 by its width");
                            std::uint32_t accepted = 0;
                            for (std::uint32_t i = 0; i < 3; ++i) {
                                if (argmax(row_of(verify_eager, 4, i), domain) ==
                                    drafts3.tokens[i]) {
                                    ++accepted;
                                } else {
                                    break;
                                }
                            }
                            const std::array<std::uint32_t, 1> keep{1 + accepted};
                            eager.commit(slot0, keep);
                            graph.commit(slot0, keep);
                            expect(eager.position(0) == prompts[0].size() + 1 + accepted &&
                                       graph.position(0) == eager.position(0),
                                   "split commit keeps the accepted prefix");
                            const std::array<std::int32_t, 1> follow{tokens(1, 231)[0]};
                            eager.decode(slot0, follow);
                            graph.decode(slot0, follow);
                            const auto decode_eager = host_logits(eager, 1);
                            const auto decode_graph = host_logits(graph, 1);
                            compare_rows("split decode after verify/commit eager vs graph",
                                         decode_eager, decode_graph, 1, domain, 0.0);
                            expect(eager.position(0) == prompts[0].size() + accepted + 2 &&
                                       graph.position(0) == eager.position(0),
                                   "split decode advances after verify/commit");

                            parity_prompt        = prompts[0];
                            parity_prompt_logits = prompt_logits[0];
                            parity_verify_tokens.assign(verify_tokens.begin(),
                                                        verify_tokens.end());
                            parity_verify_logits = verify_eager;
                            parity_drafts.assign(drafts3.tokens.begin(), drafts3.tokens.end());
                            parity_kept          = 1 + accepted;
                            parity_anchor        = anchors[0];
                            parity_follow        = follow[0];
                            parity_decode_logits = decode_eager;
                        }

                        // Snapshot/restore preserves draft outputs; branch and rewind rollbacks
                        // leave deterministic, finite drafts.
                        {
                            const auto prompt = tokens(28, 240);
                            const std::array<std::uint32_t, 1> slot0{0};
                            eager.reset(0);
                            graph.reset(0);
                            if (lora) {
                                eager.set_lora(0, lora_on, lora_key_on);
                                graph.set_lora(0, lora_on, lora_key_on);
                            }
                            eager.forward(0, prompt, 1);
                            graph.forward(0, prompt, 1);
                            const auto eager_logits = host_logits(eager, 1);
                            const auto graph_logits = host_logits(graph, 1);
                            compare_rows("snapshot prompt eager vs graph", eager_logits,
                                         graph_logits, 1, domain, 0.0);
                            const int anchor = argmax(row_of(eager_logits, 1, 0), domain);

                            const DraftResult before_e = run_one(eager, 0, anchor, 3);
                            const DraftResult before_g = run_one(graph, 0, anchor, 3);
                            expect_equal_draft(before_e, before_g,
                                               "pre-snapshot draft eager vs graph");
                            expect_valid_draft(before_e, domain,
                                               "pre-snapshot split draft");

                            mistral5::Snapshot snap_eager, snap_graph;
                            eager.snapshot(0, snap_eager);
                            graph.snapshot(0, snap_graph);
                            const std::array<std::int32_t, 1> advance{tokens(1, 241)[0]};
                            eager.decode(slot0, advance);
                            graph.decode(slot0, advance);
                            eager.restore(0, snap_eager);
                            graph.restore(0, snap_graph);
                            expect(eager.position(0) == prompt.size() &&
                                       graph.position(0) == prompt.size(),
                                   "snapshot restore returns slot 0 to the prompt end");
                            const DraftResult restored_e = run_one(eager, 0, anchor, 3);
                            const DraftResult restored_g = run_one(graph, 0, anchor, 3);
                            expect_equal_draft(restored_e, restored_g,
                                               "restored draft eager vs graph");
                            expect(restored_e.tokens == before_e.tokens &&
                                       restored_e.confidence == before_e.confidence,
                                   "snapshot restore preserves draft outputs bit for bit");
                            expect(restored_g.tokens == before_g.tokens &&
                                       restored_g.confidence == before_g.confidence,
                                   "graph snapshot restore preserves draft outputs bit for bit");

                            const auto branch_tokens = tokens(7, 242);
                            const std::array<std::uint32_t, 2> lengths{2, 5};
                            eager.forward_branches(0, branch_tokens, lengths);
                            graph.forward_branches(0, branch_tokens, lengths);
                            expect(eager.position(0) == prompt.size() &&
                                       graph.position(0) == prompt.size(),
                                   "forward_branches leaves slot 0 at the branch point");
                            const DraftResult branch_e1 = run_one(eager, 0, anchor, 3);
                            const DraftResult branch_e2 = run_one(eager, 0, anchor, 3);
                            const DraftResult branch_g1 = run_one(graph, 0, anchor, 3);
                            const DraftResult branch_g2 = run_one(graph, 0, anchor, 3);
                            expect_equal_draft(branch_e1, branch_e2,
                                               "eager draft after branches repeats");
                            expect_equal_draft(branch_g1, branch_g2,
                                               "graph draft after branches repeats");
                            expect_equal_draft(branch_e1, branch_g1,
                                               "draft after branches eager vs graph");
                            expect_valid_draft(branch_e1, domain,
                                               "draft after branches is finite");

                            eager.reset(0);
                            graph.reset(0);
                            if (lora) {
                                eager.set_lora(0, lora_on, lora_key_on);
                                graph.set_lora(0, lora_on, lora_key_on);
                            }
                            eager.forward(0, prompt, 1);
                            graph.forward(0, prompt, 1);
                            const int rewind_anchor = argmax(
                                row_of(host_logits(eager, 1), 1, 0), domain);
                            const std::uint32_t held_at = eager.position(0);
                            eager.hold(0, held_at);
                            graph.hold(0, held_at);
                            for (int i = 0; i < 2; ++i) {
                                const std::array<std::int32_t, 1> token{
                                    tokens(1, 243 + std::uint32_t(i))[0]};
                                eager.decode(slot0, token);
                                graph.decode(slot0, token);
                            }
                            expect(eager.rewind(0, 2) && graph.rewind(0, 2),
                                   "hold/rewind of two tokens succeeds on both executors");
                            expect(eager.position(0) == held_at &&
                                       graph.position(0) == held_at,
                                   "rewind returns slot 0 to the held position");
                            const DraftResult rewind_e1 =
                                run_one(eager, 0, rewind_anchor, 3);
                            const DraftResult rewind_e2 =
                                run_one(eager, 0, rewind_anchor, 3);
                            const DraftResult rewind_g1 =
                                run_one(graph, 0, rewind_anchor, 3);
                            const DraftResult rewind_g2 =
                                run_one(graph, 0, rewind_anchor, 3);
                            expect_equal_draft(rewind_e1, rewind_e2,
                                               "eager draft after rewind repeats");
                            expect_equal_draft(rewind_g1, rewind_g2,
                                               "graph draft after rewind repeats");
                            expect_equal_draft(rewind_e1, rewind_g1,
                                               "draft after rewind eager vs graph");
                            expect_valid_draft(rewind_e1, domain,
                                               "draft after rewind is finite");
                        }

                        // Optional LoRA: nonzero scales run the split eager/graph drafts, and
                        // scale 0 stays deterministic beside the nonzero difference.
                        if (lora) {
                            eager.reset(0);
                            graph.reset(0);
                            eager.set_lora(0, lora_off, lora_key_off);
                            graph.set_lora(0, lora_off, lora_key_off);
                            eager.forward(0, lora_prompt, 1);
                            graph.forward(0, lora_prompt, 1);
                            const auto off_eager  = host_logits(eager, 1);
                            const auto off_graph  = host_logits(graph, 1);
                            compare_rows("LoRA scale 0 split prompt eager vs graph", off_eager,
                                         off_graph, 1, domain, 0.0);
                            lora_off_dense = off_eager;
                            const int off_anchor =
                                argmax(row_of(off_eager, 1, 0), domain);
                            const DraftResult off_e =
                                run_one(eager, 0, off_anchor, 3);
                            const DraftResult off_g =
                                run_one(graph, 0, off_anchor, 3);
                            expect_equal_draft(off_e, off_g,
                                               "LoRA scale 0 split draft eager vs graph");
                            expect_valid_draft(off_e, domain,
                                               "LoRA scale 0 split draft");

                            eager.reset(0);
                            graph.reset(0);
                            eager.set_lora(0, lora_on, lora_key_on);
                            graph.set_lora(0, lora_on, lora_key_on);
                            eager.forward(0, lora_prompt, 1);
                            graph.forward(0, lora_prompt, 1);
                            const auto on_eager = host_logits(eager, 1);
                            const auto on_graph = host_logits(graph, 1);
                            compare_rows("LoRA scale 1 split prompt eager vs graph", on_eager,
                                         on_graph, 1, domain, 0.0);
                            const double delta = largest_difference(on_eager, lora_off_dense);
                            std::cout << "LoRA scale 1 against scale 0 split max |logit "
                                         "difference|: "
                                      << delta << '\n';
                            expect(delta > 0.0,
                                   "LoRA nonzero scale changes split logits against scale 0");
                            const int on_anchor =
                                argmax(row_of(on_eager, 1, 0), domain);
                            const DraftResult on_e1 =
                                run_one(eager, 0, on_anchor, 3);
                            const DraftResult on_e2 =
                                run_one(eager, 0, on_anchor, 3);
                            const DraftResult on_g =
                                run_one(graph, 0, on_anchor, 3);
                            expect_equal_draft(on_e1, on_e2,
                                               "LoRA scale 1 eager draft repeats");
                            expect_equal_draft(on_e1, on_g,
                                               "LoRA scale 1 draft eager vs graph");
                            expect_valid_draft(on_e1, domain,
                                               "LoRA scale 1 split draft");
                        }

                        // Three-slot verification (2,2,2) with MTP trails and a steered
                        // fallback when LoRA scales are nonzero.
                        {
                            const std::array<std::uint32_t, 3> slots3{0, 1, 2};
                            const std::array<std::uint32_t, 3> widths3{2, 2, 2};
                            const std::array<std::uint32_t, 3> kept3{1, 2, 1};
                            const auto verify_tokens = tokens(6, 320);
                            std::array<std::vector<std::int32_t>, 3> triple_prompts;
                            for (std::uint32_t slot = 0; slot < 3; ++slot) {
                                triple_prompts[slot] = tokens(24 + 7 * slot, 310 + slot);
                            }
                            const auto run_triple = [&](const std::string& label, bool steered) {
                                for (std::uint32_t slot = 0; slot < 3; ++slot) {
                                    eager.reset(slot);
                                    graph.reset(slot);
                                    if (lora) {
                                        const auto& scales = steered ? lora_on : lora_off;
                                        const auto& key = steered ? lora_key_on : lora_key_off;
                                        eager.set_lora(slot, scales, key);
                                        graph.set_lora(slot, scales, key);
                                    }
                                    eager.forward(slot, triple_prompts[slot], 1);
                                    graph.forward(slot, triple_prompts[slot], 1);
                                }
                                eager.verify(slots3, verify_tokens, widths3);
                                graph.verify(slots3, verify_tokens, widths3);
                                for (std::uint32_t slot = 0; slot < 3; ++slot) {
                                    expect(eager.position(slot) ==
                                               triple_prompts[slot].size() + 2 &&
                                               graph.position(slot) == eager.position(slot),
                                           label + " advances slot " +
                                               std::to_string(slot));
                                }
                                const auto verify_eager = host_logits(eager, 6);
                                const auto verify_graph = host_logits(graph, 6);
                                compare_rows(label, verify_eager, verify_graph, 6, domain, 0.0);
                                std::array<int, 3> anchors{};
                                for (std::uint32_t slot = 0; slot < 3; ++slot) {
                                    anchors[slot] =
                                        argmax(row_of(verify_eager, 6, slot * 2), domain);
                                }
                                eager.commit(slots3, kept3);
                                graph.commit(slots3, kept3);
                                for (std::uint32_t slot = 0; slot < 3; ++slot) {
                                    expect(eager.position(slot) ==
                                               triple_prompts[slot].size() + kept3[slot] &&
                                               graph.position(slot) == eager.position(slot),
                                           label + " commit keeps slot " +
                                               std::to_string(slot));
                                }
                                const auto follow = tokens(3, 321);
                                eager.decode(slots3, follow);
                                graph.decode(slots3, follow);
                                compare_rows(label + " decode", host_logits(eager, 3),
                                             host_logits(graph, 3), 3, domain, 0.0);
                                for (std::uint32_t slot = 0; slot < 3; ++slot) {
                                    expect(eager.position(slot) ==
                                               triple_prompts[slot].size() + kept3[slot] + 1 &&
                                               graph.position(slot) == eager.position(slot),
                                           label + " decode advances slot " +
                                               std::to_string(slot));
                                }
                                const DraftResult draft_e = run_draft(eager, slots3, anchors, 2);
                                const DraftResult draft_g = run_draft(graph, slots3, anchors, 2);
                                expect_equal_draft(draft_e, draft_g, label + " MTP drafts");
                                expect_valid_draft(draft_e, domain, label + " MTP drafts");
                            };
                            run_triple("triple verify 2,2,2 eager vs graph", false);
                            if (lora) {
                                run_triple("steered triple verify 2,2,2 eager vs graph", true);
                            }
                        }

                        // Optional vision: encode an image prompt, then draft from its anchor on
                        // the split eager and graph executors.
                        if (image_path != nullptr && model->vision) {
                            const auto image = read_bytes(image_path);
                            expect(!image.empty(), "vision image file reads");
                            if (!image.empty()) {
                                auto frontend = qwen::make_frontend(
                                    model->resources(),
                                    {.architecture             = models::Architecture::Mistral5,
                                     .vision_enabled           = true,
                                     .max_context              = 2048,
                                     .vision_max_merged_tokens = 1024});
                                PromptInput input;
                                ChatMessage user;
                                user.role = ChatRole::User;
                                MessagePart media;
                                media.kind        = MessagePartKind::Media;
                                media.media.kind  = MediaKind::Image;
                                media.media.bytes = image;
                                user.parts.push_back(std::move(media));
                                MessagePart text;
                                text.kind = MessagePartKind::Text;
                                text.text = "Describe this image in one sentence.";
                                user.parts.push_back(std::move(text));
                                input.messages.push_back(std::move(user));
                                const auto prepared = frontend.prepare(std::move(input));
                                const auto& data =
                                    qwen::PreparedPromptAccess::view(prepared);
                                expect(data.vision_items.size() == 1,
                                       "split vision prompt carries one image item");
                                const auto prompt_ids =
                                    std::span<const std::int32_t>(data.token_ids);
                                expect(!prompt_ids.empty() && prompt_ids.size() <= 2048,
                                       "split vision prompt fits the executor context");
                                if (!prompt_ids.empty() && prompt_ids.size() <= 2048) {
                                    eager.reset(0);
                                    graph.reset(0);
                                    if (lora) {
                                        eager.set_lora(0, lora_on, lora_key_on);
                                        graph.set_lora(0, lora_on, lora_key_on);
                                    }
                                    eager.set_media(0, data);
                                    graph.set_media(0, data);
                                    const auto feed = [&](mistral5::Executor& executor) {
                                        for (std::size_t at = 0; at < prompt_ids.size();
                                             at += 64) {
                                            const auto part = prompt_ids.subspan(
                                                at, std::min<std::size_t>(64,
                                                                          prompt_ids.size() - at));
                                            const bool last =
                                                at + part.size() == prompt_ids.size();
                                            executor.forward(0, part, last ? 1 : 0);
                                        }
                                    };
                                    feed(eager);
                                    feed(graph);
                                    expect(eager.position(0) == prompt_ids.size() &&
                                               graph.position(0) == prompt_ids.size(),
                                           "split vision prompt leaves both executors at the "
                                           "prompt end");
                                    const auto eager_logits = host_logits(eager, 1);
                                    const auto graph_logits = host_logits(graph, 1);
                                    compare_rows("split vision prompt eager vs graph",
                                                 eager_logits, graph_logits, 1, domain, 0.0);
                                    const int image_anchor =
                                        argmax(row_of(eager_logits, 1, 0), domain);
                                    const DraftResult image_e1 =
                                        run_one(eager, 0, image_anchor, 3);
                                    const DraftResult image_e2 =
                                        run_one(eager, 0, image_anchor, 3);
                                    const DraftResult image_g =
                                        run_one(graph, 0, image_anchor, 3);
                                    expect_equal_draft(image_e1, image_e2,
                                                       "split image draft repeats");
                                    expect_equal_draft(image_e1, image_g,
                                                       "split image draft eager vs graph");
                                    expect_valid_draft(image_e1, domain,
                                                       "split image draft");
                                }
                            }
                        }
                    }

                    // A split-loaded model's scale-0 LoRA path equals the same split executor
                    // without an adapter, bit for bit.
                    if (lora) {
                        mistral5::Options plain_options =
                            make_options(true, false, 3, train_vision);
                        plain_options.lora = nullptr;
                        mistral5::Executor plain(*model, device, std::move(plain_options));
                        plain.warm_up();
                        plain.reset(0);
                        plain.forward(0, lora_prompt, 1);
                        expect(identical(lora_off_dense, host_logits(plain, 1), domain),
                               "split LoRA scale 0 equals the split executor without adapter "
                               "bit for bit");
                    }

                    // Whole-rank target-only reference on the same split-loaded model, with the
                    // same prompt/verify/commit/decode operations.
                    {
                        mistral5::Options whole_options =
                            make_options(false, false, 0, train_vision);
                        whole_options.lora = lora;
                        mistral5::Executor whole(*model, device, std::move(whole_options));
                        whole.warm_up();
                        const std::array<std::uint32_t, 1> slot0{0};
                        whole.reset(0);
                        if (lora) { whole.set_lora(0, lora_on, lora_key_on); }
                        whole.forward(0, parity_prompt, 1);
                        const auto whole_prompt = host_logits(whole, 1);
                        compare_rows("whole target prompt", parity_prompt_logits, whole_prompt,
                                     1, domain);
                        expect(whole.position(0) == parity_prompt.size(),
                               "whole target prompt ends at the prompt position");

                        const std::array<std::uint32_t, 1> width{4};
                        whole.verify(slot0, parity_verify_tokens, width);
                        const auto whole_verify = host_logits(whole, 4);
                        compare_rows("whole target verify", parity_verify_logits, whole_verify,
                                     4, domain);
                        expect(whole.position(0) == parity_prompt.size() + 4,
                               "whole target verify advances by the verification width");
                        const std::array<std::uint32_t, 1> keep{parity_kept};
                        whole.commit(slot0, keep);
                        expect(whole.position(0) == parity_prompt.size() + parity_kept,
                               "whole target commit keeps the same prefix");
                        const std::array<std::int32_t, 1> follow{parity_follow};
                        whole.decode(slot0, follow);
                        const auto whole_decode = host_logits(whole, 1);
                        compare_rows("whole target decode after verify/commit",
                                     parity_decode_logits, whole_decode, 1, domain);
                        expect(whole.position(0) == parity_prompt.size() + parity_kept + 1,
                               "whole target decode advances after verify/commit");

                        if (lora) {
                            whole.reset(0);
                            whole.set_lora(0, lora_off, lora_key_off);
                            whole.forward(0, lora_prompt, 1);
                            compare_rows("LoRA scale 0 dense against whole", lora_off_dense,
                                         host_logits(whole, 1), 1, domain);
                        }

                        // Direct-API drafting with mtp_tokens=0 must reject cleanly instead of
                        // dereferencing an unallocated draft readback buffer.
                        {
                            bool threw = false;
                            const std::array<int, 1> anchors{parity_anchor};
                            std::array<int, 2> drafts{};
                            std::array<float, 2> confidence{};
                            try {
                                whole.draft(slot0, anchors, 2, std::span<int>(drafts),
                                            std::span<float>(confidence));
                            } catch (const std::logic_error& error) {
                                threw = true;
                                expect(std::string_view(error.what()).find("mtp_tokens") !=
                                           std::string_view::npos,
                                       "mtp_tokens=0 draft guard names mtp_tokens");
                            } catch (const std::exception& error) {
                                expect(false,
                                       std::string("wrong exception for mtp_tokens=0 draft: ") +
                                           error.what());
                            }
                            expect(threw, "mtp_tokens=0 executor rejects drafting cleanly");
                        }
                    }

                    // A whole-rank executor with drafting enabled refuses the divided draft
                    // head with the dense tensor-parallelism message.
                    {
                        mistral5::Options whole_options =
                            make_options(false, false, 2, train_vision);
                        whole_options.lora = lora;
                        mistral5::Executor whole(*model, device, std::move(whole_options));
                        whole.reset(0);
                        if (lora) { whole.set_lora(0, lora_on, lora_key_on); }
                        whole.forward(0, parity_prompt, 1);
                        const std::array<std::uint32_t, 1> one{0};
                        const std::array<int, 1> anchors{
                            argmax(row_of(host_logits(whole, 1), 1, 0), domain)};
                        std::array<int, 2> drafts{};
                        std::array<float, 2> confidence{};
                        bool threw = false;
                        try {
                            whole.draft(one, anchors, 2, std::span<int>(drafts),
                                        std::span<float>(confidence));
                        } catch (const std::logic_error& error) {
                            threw = true;
                            expect(std::string_view(error.what()) ==
                                       "Mistral 5: a divided draft head needs dense tensor "
                                       "parallelism",
                                   "whole-rank split draft guard names dense tensor parallelism");
                        } catch (const std::exception& error) {
                            expect(false, std::string("wrong exception for whole-rank split "
                                                      "draft: ") +
                                              error.what());
                        }
                        expect(threw, "whole-rank executor refuses a divided draft head");
                    }
                }
            }
        }
    }

    if (failures) {
        std::cerr << "FAILED Mistral 5 dense draft: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "PASS Mistral 5 dense draft\n";
    return 0;
}
