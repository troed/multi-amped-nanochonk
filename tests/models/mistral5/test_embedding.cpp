// FileEmbedding validates a Mistral 5 BF16 token table binding and gathers its rows either from
// the artifact's read-only mapping or through the reader fallback.
#include "artifact/fixture.h"
#include "models/mistral5/embedding.h"
#include "runtime/engine/embedding_policy.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::artifact_fixture;
namespace m = ninfer::models::mistral5;

constexpr const char* kTable = "text/tok_embeddings/weight";
constexpr std::uint32_t kRows = 4, kHidden = 8, kElements = kRows * kHidden, kBytes = kElements * 2;

std::vector<std::byte> table_bytes() {
    std::vector<std::byte> bytes(kBytes);
    for (std::uint32_t i = 0; i < kBytes; ++i) { bytes[i] = std::byte((0x20 + i * 3) & 0xff); }
    return bytes;
}

void reset(Fixture& fixture, std::uint64_t payload_bytes = kBytes) {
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

Json tensor(const char* id, std::vector<std::uint64_t> shape, const char* format,
            const char* layout, std::uint64_t offset, std::uint64_t bytes) {
    return {{"id", id},         {"kind", "tensor"}, {"shape", shape}, {"format", format},
            {"layout", layout}, {"offset", offset}, {"bytes", bytes}};
}

void add_table(Fixture& fixture, std::uint64_t offset, const std::vector<std::byte>& bytes,
               std::vector<std::uint64_t> shape = {kRows, kHidden}, const char* format = "bf16",
               const char* layout = "contiguous_le_v1", std::uint64_t declared_bytes = kBytes) {
    const auto available = fixture.payload.size() - std::size_t(offset);
    std::copy_n(bytes.begin(), std::min(bytes.size(), available),
                fixture.payload.begin() + std::ptrdiff_t(offset));
    fixture.root["objects"].push_back(
        tensor("table", shape, format, layout, offset, declared_bytes));
    fixture.root["bindings"][kTable] = {{"object", "table"}};
}

void single_file(Fixture& fixture, const std::vector<std::byte>& bytes) {
    reset(fixture);
    add_table(fixture, 0, bytes);
}

const artifact::Binding& table_binding(const artifact::Reader& reader) {
    const auto& bindings = reader.directory().bindings;
    const auto found     = bindings.find(kTable);
    require(found != bindings.end(), "fixture has no token table binding");
    return found->second;
}

template <class Fn>
void rejects_artifact_naming(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const artifact::ArtifactError& error) {
        if (std::string(error.what()).find(kTable) != std::string::npos) { return; }
        throw std::runtime_error(message);
    }
    throw std::runtime_error(message);
}

std::vector<std::byte> expected_rows(const std::vector<std::byte>& bytes,
                                     std::span<const std::int32_t> ids) {
    std::vector<std::byte> result;
    for (const auto id : ids) {
        const auto begin = bytes.begin() + std::ptrdiff_t(id) * kHidden * 2;
        result.insert(result.end(), begin, begin + kHidden * 2);
    }
    return result;
}

void single_file_table() {
    Fixture fixture;
    const auto bytes = table_bytes();
    single_file(fixture, bytes);
    fixture.write();

    auto reader                = std::make_shared<artifact::Reader>(fixture.entry);
    require(m::file_embedding_suits(*reader), "single-file BF16 table did not suit file residency");
    const auto& binding        = table_binding(*reader);
    const auto object          = reader->find("table");
    const auto table           = m::FileEmbedding::open(reader, object, binding, kRows, kHidden);
    require(table.reader == reader, "FileEmbedding did not retain the reader");
    require(table.offset == 0 && table.bytes == kBytes, "FileEmbedding table range changed");
    require(table.rows == kRows && table.row_bytes == kHidden * 2,
            "FileEmbedding row geometry changed");
#ifndef _WIN32
    require(static_cast<bool>(table.mapping) && table.mapping.bytes == kBytes,
            "single-file table was not mapped");
#endif
    if (table.mapping) {
        require(table.mapped_rows == table.mapping.data.get(),
                "FileEmbedding mapped pointer differs from its mapping");
    } else {
        require(table.mapped_rows == nullptr, "unmapped table kept a mapped pointer");
    }

    const std::array<std::int32_t, 3> ids{3, 1, 3};
    std::vector<std::byte> gathered(ids.size() * table.row_bytes);
    table.gather(ids, gathered);
    require(gathered == expected_rows(bytes, ids), "FileEmbedding gathered other rows");
    table.gather(std::span<const std::int32_t>{}, std::span<std::byte>{});

    const std::array<std::int32_t, 1> negative{-1};
    const std::array<std::int32_t, 1> beyond{kRows};
    const std::array<std::int32_t, 2> mixed{0, kRows};
    std::vector<std::byte> row(kHidden * 2);
    for (const auto bad : {negative, beyond}) {
        bool exact = false;
        try {
            table.gather(bad, row);
        } catch (const std::invalid_argument& error) {
            exact = std::string(error.what()) == "Invalid Mistral 5 token";
        }
        require(exact, "gather accepted or misreported an invalid token id");
    }
    std::vector<std::byte> two_rows(2 * kHidden * 2);
    rejects<std::invalid_argument>([&] { table.gather(mixed, two_rows); },
                                   "gather accepted an out-of-range token id");
    std::vector<std::byte> short_destination(2 * kHidden * 2 - 1);
    std::vector<std::byte> long_destination(2 * kHidden * 2 + 1);
    const std::array<std::int32_t, 2> pair{0, 1};
    rejects<std::invalid_argument>([&] { table.gather(pair, short_destination); },
                                   "gather accepted a short destination");
    rejects<std::invalid_argument>([&] { table.gather(pair, long_destination); },
                                   "gather accepted a long destination");
    rejects<std::invalid_argument>(
        [&] { table.gather(std::span<const std::int32_t>{}, short_destination); },
        "gather accepted a nonempty destination for no ids");

    const artifact::Binding none;
    rejects<std::invalid_argument>(
        [&] {
            (void)m::FileEmbedding::open(nullptr, artifact::ObjectHandle{}, none, kRows, kHidden);
        },
        "open accepted a null reader");

    m::FileEmbedding kept;
    {
        auto owner = std::make_shared<artifact::Reader>(fixture.entry);
        const auto& owner_binding = table_binding(*owner);
        kept = m::FileEmbedding::open(owner, owner->find("table"), owner_binding, kRows, kHidden);
    }
    require(kept.reader != nullptr, "FileEmbedding dropped its reader");
    const std::array<std::int32_t, 2> later{2, 0};
    std::vector<std::byte> after(2 * kept.row_bytes);
    kept.gather(later, after);
    require(after == expected_rows(bytes, later), "retained reader lost the table");
}

void multi_part_and_partial_tables() {
    Fixture fixture;
    const auto bytes = table_bytes();
    single_file(fixture, bytes);
    fixture.root["bindings"][kTable] = {
        {"parts",
         Json::array({{{"object", "table"}, {"range", {0, 16}}},
                      {{"object", "table"}, {"range", {16, 32}}}})}};
    fixture.write();
    {
        auto reader = std::make_shared<artifact::Reader>(fixture.entry);
        require(!m::file_embedding_suits(*reader), "multi-part table suited file residency");
        const auto object   = reader->find("table");
        const auto& binding = table_binding(*reader);
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(reader, object, binding, kRows, kHidden); },
            "open accepted a multi-part table");
    }

    Fixture partial;
    single_file(partial, bytes);
    partial.root["bindings"][kTable] = {
        {"parts", Json::array({{{"object", "table"}, {"range", {0, 16}}}})}};
    partial.write();
    auto reader = std::make_shared<artifact::Reader>(partial.entry);
    require(!m::file_embedding_suits(*reader), "partial table suited file residency");
    const auto object   = reader->find("table");
    const auto& binding = table_binding(*reader);
    rejects_artifact_naming(
        [&] { (void)m::FileEmbedding::open(reader, object, binding, kRows, kHidden); },
        "open accepted a partial table binding");
}

void wrong_format_and_size_tables() {
    const auto bytes = table_bytes();

    {
        Fixture fixture;
        reset(fixture, 128);
        add_table(fixture, 0, bytes, {kRows, kHidden}, "fp32", "contiguous_le_v1", 128);
        fixture.write();
        artifact::Reader reader(fixture.entry);
        require(!m::file_embedding_suits(reader), "FP32 table suited file residency");
        const auto object   = reader.find("table");
        const auto& binding = table_binding(reader);
        auto owner          = std::make_shared<artifact::Reader>(fixture.entry);
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(owner, object, binding, kRows, kHidden); },
            "open accepted an FP32 table");
    }

    {
        Fixture fixture;
        single_file(fixture, bytes);
        fixture.root["objects"][0]["layout"] = "row_split_k128_v1";
        fixture.write();
        artifact::Reader reader(fixture.entry);
        require(!m::file_embedding_suits(reader), "non-contiguous table suited file residency");
        const auto object   = reader.find("table");
        const auto& binding = table_binding(reader);
        auto owner          = std::make_shared<artifact::Reader>(fixture.entry);
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(owner, object, binding, kRows, kHidden); },
            "open accepted a non-contiguous table");
    }

    {
        Fixture fixture;
        reset(fixture, 32);
        add_table(fixture, 0, bytes, {kRows, kHidden}, "bf16", "contiguous_le_v1", 32);
        fixture.write();
        artifact::Reader reader(fixture.entry);
        require(!m::file_embedding_suits(reader), "mis-sized object suited file residency");
        const auto object   = reader.find("table");
        const auto& binding = table_binding(reader);
        auto owner          = std::make_shared<artifact::Reader>(fixture.entry);
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(owner, object, binding, kRows, kHidden); },
            "open accepted an object whose bytes differ from its geometry");
    }

    {
        Fixture fixture;
        single_file(fixture, bytes);
        fixture.root["objects"][0] = tensor("table", {kRows, 4}, "bf16", "contiguous_le_v1", 0, 32);
        fixture.write();
        artifact::Reader reader(fixture.entry);
        const auto object   = reader.find("table");
        const auto& binding = table_binding(reader);
        auto owner          = std::make_shared<artifact::Reader>(fixture.entry);
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(owner, object, binding, kRows, kHidden); },
            "open accepted a table with another width");
    }

    {
        Fixture fixture;
        single_file(fixture, bytes);
        fixture.root["objects"][0] =
            tensor("table", {kElements}, "bf16", "contiguous_le_v1", 0, kBytes);
        fixture.write();
        artifact::Reader reader(fixture.entry);
        require(!m::file_embedding_suits(reader), "rank-1 table suited file residency");
        const auto object   = reader.find("table");
        const auto& binding = table_binding(reader);
        auto owner          = std::make_shared<artifact::Reader>(fixture.entry);
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(owner, object, binding, kRows, kHidden); },
            "open accepted a rank-1 table");
    }

    {
        Fixture fixture;
        single_file(fixture, bytes);
        fixture.write();
        artifact::Reader reader(fixture.entry);
        const auto object   = reader.find("table");
        const auto& binding = table_binding(reader);
        auto owner          = std::make_shared<artifact::Reader>(fixture.entry);
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(owner, object, binding, 2, kHidden); },
            "open accepted a row count other than the table shape");
        rejects_artifact_naming(
            [&] { (void)m::FileEmbedding::open(owner, object, binding, kRows, 4); },
            "open accepted a hidden width other than the table shape");
    }
}

void missing_binding_table() {
    Fixture fixture;
    reset(fixture);
    add_table(fixture, 0, table_bytes());
    fixture.root["bindings"] = Json::object();
    fixture.write();
    artifact::Reader reader(fixture.entry);
    require(!m::file_embedding_suits(reader), "table without its binding suited file residency");
}

void cross_file_table() {
    Fixture fixture;
    reset(fixture, kBytes);
    const auto bytes = table_bytes();
    std::copy(bytes.begin(), bytes.end(), fixture.payload.begin());
    fixture.root["files"] =
        Json::array({{{"path", nullptr}, {"payload_bytes", kBytes / 2}},
                     {{"path", "table-part.bin"}, {"payload_bytes", kBytes / 2}}});
    fixture.root["objects"].push_back(
        tensor("table", {kRows, kHidden}, "bf16", "contiguous_le_v1", 0, kBytes));
    fixture.root["bindings"][kTable] = {{"object", "table"}};
    fixture.write();

    {
        artifact::Reader reader(fixture.entry);
        require(!m::file_embedding_suits(reader), "cross-file table suited file residency");
    }

    m::FileEmbedding table;
    {
        auto owner = std::make_shared<artifact::Reader>(fixture.entry);
        const auto& binding = table_binding(*owner);
        table = m::FileEmbedding::open(owner, owner->find("table"), binding, kRows, kHidden);
    }
    require(!static_cast<bool>(table.mapping) && table.mapped_rows == nullptr,
            "cross-file table was mapped");
    require(table.offset == 0 && table.bytes == kBytes && table.rows == kRows &&
                table.row_bytes == kHidden * 2,
            "cross-file table geometry changed");
    const std::array<std::int32_t, 3> ids{3, 1, 3};
    std::vector<std::byte> gathered(ids.size() * table.row_bytes);
    table.gather(ids, gathered);
    require(gathered == expected_rows(bytes, ids), "cross-file gather read other rows");
}

void throwing_mapping_falls_back() {
    Fixture fixture;
    reset(fixture, 256 + kBytes);
    const auto bytes = table_bytes();
    fixture.root["files"] =
        Json::array({{{"path", nullptr}, {"payload_bytes", 256}},
                     {{"path", "table-part.bin"}, {"payload_bytes", kBytes}}});
    fixture.root["objects"].push_back({{"id", "dummy"},
                                       {"kind", "resource"},
                                       {"encoding", "raw_bytes_v1"},
                                       {"offset", 0},
                                       {"bytes", 256}});
    std::copy(bytes.begin(), bytes.end(), fixture.payload.begin() + 256);
    fixture.root["objects"].push_back(
        tensor("table", {kRows, kHidden}, "bf16", "contiguous_le_v1", 256, kBytes));
    fixture.root["bindings"][kTable] = {{"object", "table"}};
    fixture.write();

    auto reader = std::make_shared<artifact::Reader>(fixture.entry);
    const auto object = reader->find("table");
    const auto& binding = table_binding(*reader);
    std::filesystem::remove(fixture.directory / "table-part.bin");

    const auto table = m::FileEmbedding::open(reader, object, binding, kRows, kHidden);
    require(!static_cast<bool>(table.mapping) && table.mapped_rows == nullptr,
            "a throwing map_range failed open or kept a mapping");
    require(table.offset == 256 && table.bytes == kBytes, "fallback table range changed");
    const std::array<std::int32_t, 2> ids{1, 3};
    std::vector<std::byte> gathered(ids.size() * table.row_bytes);
    bool missing_file_rejected = false;
    try {
        table.gather(ids, gathered);
    } catch (const artifact::ArtifactError&) {
        missing_file_rejected = true;
    }
    require(missing_file_rejected,
            "gather succeeded after the mapped table's continuation file was deleted");
}

void tied_table() {
    Fixture fixture;
    const auto bytes = table_bytes();
    single_file(fixture, bytes);
    fixture.root["bindings"]["text/output/weight"] = {{"object", "table"}};
    fixture.write();
    artifact::Reader reader(fixture.entry);
    require(!m::file_embedding_suits(reader), "tied table suited file residency");
    const auto object   = reader.find("table");
    const auto& binding = table_binding(reader);
    auto owner          = std::make_shared<artifact::Reader>(fixture.entry);
    rejects_artifact_naming(
        [&] { (void)m::FileEmbedding::open(owner, object, binding, kRows, kHidden); },
        "open accepted a tied table");
}

void auto_policy() {
    const std::array backends{
        SpeculativeBackend::None,   SpeculativeBackend::Mtp,   SpeculativeBackend::DFlash,
        SpeculativeBackend::DFlash2, SpeculativeBackend::DSpark, SpeculativeBackend::DSpine,
        SpeculativeBackend::DMtp,
    };
    for (const SpeculativeBackend backend : backends) {
        for (const bool file_suits : {false, true}) {
            require(runtime::resolve_mistral5_embedding(false, backend, file_suits) ==
                        EmbeddingResidency::Device,
                    "auto policy with device experts did not select device");
            const auto expected = backend == SpeculativeBackend::Mtp
                                      ? EmbeddingResidency::Host
                                  : file_suits ? EmbeddingResidency::File
                                               : EmbeddingResidency::Host;
            require(runtime::resolve_mistral5_embedding(true, backend, file_suits) == expected,
                    "auto policy with off-device experts selected another placement");
        }
    }
}

} // namespace

int main() {
    try {
        single_file_table();
        multi_part_and_partial_tables();
        wrong_format_and_size_tables();
        missing_binding_table();
        cross_file_table();
        tied_table();
        throwing_mapping_falls_back();
        auto_policy();
        std::cout << "Mistral 5 file embedding checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
