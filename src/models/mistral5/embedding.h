#pragma once

#include "artifact/reader.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ninfer::models::mistral5 {

// A Mistral 5 token embedding table that stays in the artifact's files. Its rows are read from
// the retained artifact mapping when one is available, or through the reader otherwise.
struct FileEmbedding {
    std::shared_ptr<const artifact::Reader> reader;
    artifact::MappedRange mapping;
    std::uint64_t offset = 0, bytes = 0;
    std::uint32_t rows = 0, row_bytes = 0;
    const std::byte* mapped_rows = nullptr;

    static FileEmbedding open(std::shared_ptr<const artifact::Reader> reader,
                              artifact::ObjectHandle object, const artifact::Binding& binding,
                              std::uint32_t rows, std::uint32_t hidden);
    void gather(std::span<const std::int32_t> ids, std::span<std::byte> destination) const;
};

// True when the artifact's `text/tok_embeddings/weight` table is one contiguous BF16 binding
// whose range is one mappable segment of one file.
[[nodiscard]] bool file_embedding_suits(const artifact::Reader& reader);

} // namespace ninfer::models::mistral5
