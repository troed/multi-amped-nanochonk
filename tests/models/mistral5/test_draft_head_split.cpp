// Mistral 5 dense tensor parallelism: the proposal/head binding's per-rank row selections
// (artifact/selection.h), including odd row shares and rejected layouts or bindings.
#include "artifact/fixture.h"
#include "artifact/reader.h"
#include "artifact/schema.h"
#include "artifact/selection.h"
#include "models/mistral5/model.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::artifact_fixture;
namespace m = ninfer::models::mistral5;

Json tensor(const char* id, std::vector<std::uint64_t> shape, const char* format,
            const char* layout, std::uint64_t offset, std::uint64_t bytes) {
    return {{"id", id},         {"kind", "tensor"}, {"shape", shape}, {"format", format},
            {"layout", layout}, {"offset", offset}, {"bytes", bytes}};
}

void reset(Fixture& fixture, std::uint64_t payload_bytes) {
    fixture.root = {
        {"components", {{"text", {{"config", Json::object()}}}}},
        {"objects", Json::array()},
        {"bindings", Json::object()},
        {"uses", Json::array()},
        {"files", Json::array({{{"path", nullptr}, {"payload_bytes", payload_bytes}}})},
        {"metadata", Json::object()},
    };
    fixture.payload.assign(payload_bytes, std::byte{0});
}

m::TensorShare share(std::uint64_t begin, std::uint64_t end) {
    m::TensorShare out{};
    out.head_begin = static_cast<int>(begin);
    out.head_end   = static_cast<int>(end);
    return out;
}

template <class Fn>
void rejects_with_hint(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const artifact::ArtifactError& error) {
        const std::string text = error.what();
        require(text.find("proposal/head") != std::string::npos &&
                    text.find("--full-draft-head") != std::string::npos,
                message);
        return;
    }
    throw std::runtime_error(message);
}

void odd_row_shares() {
    Fixture fixture;
    reset(fixture, 7 * 18);
    fixture.root["objects"].push_back(
        tensor("head", {7, 32}, "gguf_q4_0", "gguf_blocks_v1", 0, 7 * 18));
    fixture.root["bindings"]["proposal/head"] = {{"object", "head"}};
    fixture.write();

    const artifact::Reader reader(fixture.entry);
    const std::vector<m::TensorShare> shares{share(0, 2), share(2, 5), share(5, 7)};
    const auto selections = m::draft_head_selections(reader, shares, 7, 32);
    require(selections.size() == shares.size(), "one selection per share");
    const std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> expected_rows{
        {{0, 2}}, {{2, 5}}, {{5, 7}}};
    const std::vector<std::uint64_t> expected_bytes{2 * 18, 3 * 18, 2 * 18};
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> expected_columns{{0, 32}};
    const auto& geometry = reader.geometry(reader.find("head"));
    std::uint64_t total  = 0;
    for (std::size_t r = 0; r < selections.size(); ++r) {
        require(selections[r].rows == expected_rows[r], "odd share row selection differs");
        require(selections[r].columns == expected_columns, "column selection differs");
        const auto piece = artifact::selected_geometry(geometry, selections[r]);
        require(piece.bytes == expected_bytes[r], "selected piece byte size differs");
        total += piece.bytes;
    }
    require(total == geometry.bytes && geometry.bytes == 7 * 18,
            "selected pieces sum to the stored head bytes");
}

void multi_part_binding_is_rejected() {
    Fixture fixture;
    reset(fixture, 7 * 18);
    fixture.root["objects"].push_back(
        tensor("head-a", {4, 32}, "gguf_q4_0", "gguf_blocks_v1", 0, 4 * 18));
    fixture.root["objects"].push_back(
        tensor("head-b", {3, 32}, "gguf_q4_0", "gguf_blocks_v1", 4 * 18, 3 * 18));
    fixture.root["bindings"]["proposal/head"] = {
        {"parts",
         Json::array({{{"object", "head-a"}, {"range", {0, 4 * 32}}},
                      {{"object", "head-b"}, {"range", {0, 3 * 32}}}})}};
    fixture.write();

    const artifact::Reader reader(fixture.entry);
    const std::vector<m::TensorShare> shares{share(0, 3), share(3, 7)};
    rejects_with_hint([&] { (void)m::draft_head_selections(reader, shares, 7, 32); },
                      "multi-part proposal/head must name proposal/head and --full-draft-head");
}

void unselectable_layout_is_rejected() {
    Fixture fixture;
    reset(fixture, 64 * 17);
    fixture.root["objects"].push_back(
        tensor("head", {64, 32}, "gguf_mxfp4", "column_tiles_m64_v1", 0, 64 * 17));
    fixture.root["bindings"]["proposal/head"] = {{"object", "head"}};
    fixture.write();

    const artifact::Reader reader(fixture.entry);
    const std::vector<m::TensorShare> shares{share(0, 32), share(32, 64)};
    rejects_with_hint([&] { (void)m::draft_head_selections(reader, shares, 64, 32); },
                      "column-tiled proposal/head must name proposal/head and --full-draft-head");
}

void mismatched_geometry_is_rejected() {
    Fixture fixture;
    reset(fixture, 6 * 18);
    fixture.root["objects"].push_back(
        tensor("head", {6, 32}, "gguf_q4_0", "gguf_blocks_v1", 0, 6 * 18));
    fixture.root["bindings"]["proposal/head"] = {{"object", "head"}};
    fixture.write();

    const artifact::Reader reader(fixture.entry);
    const std::vector<m::TensorShare> shares{share(0, 2), share(2, 7)};
    rejects_with_hint([&] { (void)m::draft_head_selections(reader, shares, 7, 32); },
                      "a proposal/head of the wrong size must name proposal/head and --full-draft-head");
}

} // namespace

int main() {
    try {
        odd_row_shares();
        multi_part_binding_is_rejected();
        unselectable_layout_is_rejected();
        mismatched_geometry_is_rejected();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS Mistral 5 draft head split\n";
    return 0;
}
