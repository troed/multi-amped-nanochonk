#include "models/mistral5/embedding.h"

#include "artifact/schema.h"
#include "core/qtype.h"
#include "core/weight_view.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ninfer::models::mistral5 {
namespace {

constexpr std::string_view kTable = "text/tok_embeddings/weight";

struct TableRange {
    std::uint64_t offset  = 0;
    std::uint64_t bytes   = 0;
    std::uint64_t rows    = 0;
    std::uint64_t row_bytes = 0;
    std::uint64_t elements  = 0;
};

[[noreturn]] void fail(std::string_view reason) {
    throw artifact::ArtifactError("Mistral 5 file embedding " + std::string(kTable) + " " +
                                  std::string(reason));
}

bool tied_to_another_binding(const artifact::Reader& reader, artifact::ObjectHandle object) {
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (name == kTable) { continue; }
        for (const auto& part : binding.parts) {
            if (part.object == object) { return true; }
        }
    }
    return false;
}

// Validates the table object, its geometry and its binding. Throws ArtifactError naming the
// table for every mismatch.
TableRange validate_table(const artifact::Reader& reader, artifact::ObjectHandle object,
                          const artifact::Binding& binding) {
    const artifact::Object* item = nullptr;
    try {
        item = &reader.directory().object(object);
    } catch (const std::exception& error) {
        fail(std::string("object: ") + error.what());
    }
    if (!std::holds_alternative<artifact::TensorObject>(*item)) {
        fail("must be a tensor object");
    }
    WeightGeometry geometry;
    try {
        geometry = reader.geometry(object);
    } catch (const std::exception& error) {
        fail(std::string("geometry: ") + error.what());
    }
    if (geometry.format != QType::BF16 || geometry.layout != QuantLayout::Contiguous) {
        fail("must be a contiguous BF16 table");
    }
    if (geometry.shape.size() != 2) { fail("must have a two-dimensional rows x hidden shape"); }
    const auto rows    = geometry.shape[0];
    const auto hidden  = geometry.shape[1];
    if (!rows || !hidden || rows > std::numeric_limits<std::uint32_t>::max() ||
        hidden > std::numeric_limits<std::uint32_t>::max() / 2) {
        fail("has dimensions outside the supported row geometry");
    }
    const auto elements = artifact::checked_mul(rows, hidden, kTable);
    const auto bytes    = artifact::checked_mul(elements, 2, kTable);
    if (geometry.elements != elements || geometry.bytes != bytes) {
        fail("geometry element or byte count differs from its shape");
    }
    if (artifact::object_bytes(*item) != bytes) {
        fail("stored object bytes differ from its geometry");
    }
    if (binding.parts.size() != 1) { fail("binding must have exactly one part"); }
    const auto& part = binding.parts.front();
    if (part.object != object) { fail("binding part names another object"); }
    if (part.begin != 0 || part.end != elements) {
        fail("binding part must cover the whole table from element 0");
    }
    if (binding.elements != elements) { fail("binding must cover the whole table"); }
    if (tied_to_another_binding(reader, object)) {
        fail("must be untied from every other binding");
    }
    return {artifact::object_offset(*item), artifact::object_bytes(*item), rows, hidden * 2,
            elements};
}

} // namespace

FileEmbedding FileEmbedding::open(std::shared_ptr<const artifact::Reader> reader,
                                  artifact::ObjectHandle object,
                                  const artifact::Binding& binding, std::uint32_t rows,
                                  std::uint32_t hidden) {
    if (!reader) {
        throw std::invalid_argument("Mistral 5 file embedding " + std::string(kTable) +
                                    " requires a reader");
    }
    if (!rows || !hidden) { fail("needs positive rows and hidden dimensions"); }
    const auto table = validate_table(*reader, object, binding);
    if (table.rows != rows || table.elements != std::uint64_t(rows) * hidden ||
        table.row_bytes != std::uint64_t(hidden) * 2) {
        fail("geometry does not match the model's rows x hidden embedding shape");
    }

    FileEmbedding out;
    out.reader    = std::move(reader);
    out.offset    = table.offset;
    out.bytes     = table.bytes;
    out.rows      = rows;
    out.row_bytes = static_cast<std::uint32_t>(table.row_bytes);
    try {
        out.mapping = out.reader->map_range(out.offset, out.bytes);
    } catch (const artifact::ArtifactError&) {
        // A broken continuation or unmappable range keeps the reader fallback; other failures
        // propagate.
        out.mapping = {};
    }
    if (out.mapping && out.mapping.bytes == out.bytes) {
        out.mapped_rows = out.mapping.data.get();
    } else {
        out.mapping = {};
    }
    return out;
}

void FileEmbedding::gather(std::span<const std::int32_t> ids,
                           std::span<std::byte> destination) const {
    const auto row_bytes_size = std::size_t(row_bytes);
    if ((row_bytes_size == 0 && (!ids.empty() || !destination.empty())) ||
        (row_bytes_size != 0 &&
         (ids.size() > std::numeric_limits<std::size_t>::max() / row_bytes_size ||
          ids.size() * row_bytes_size != destination.size()))) {
        throw std::invalid_argument(
            "Mistral 5 embedding destination size does not match the token count");
    }
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::uint64_t>(id) >= rows) {
            throw std::invalid_argument("Invalid Mistral 5 token");
        }
    }
    if (ids.empty()) { return; }
    if (!reader && !mapped_rows) {
        throw std::invalid_argument("Mistral 5 file embedding has no reader");
    }
#if !defined(_WIN32) && defined(MADV_WILLNEED)
    // A prefill gathers many random rows from a MADV_RANDOM mapping, where each page faults
    // synchronously. With a sizeable batch, start best-effort readahead for every row's page
    // range before copying so their storage reads overlap; decode batches keep the cheap path.
    if (mapped_rows && ids.size() >= 64) {
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page > 0) {
            const auto alignment = static_cast<std::uintptr_t>(page);
            for (const auto id : ids) {
                const auto begin = reinterpret_cast<std::uintptr_t>(
                    mapped_rows + static_cast<std::uint64_t>(id) * row_bytes_size);
                const auto end   = begin + row_bytes_size;
                const auto first = begin - begin % alignment;
                const auto last  = end + (alignment - end % alignment) % alignment;
                (void)::madvise(reinterpret_cast<void*>(first), last - first, MADV_WILLNEED);
            }
        }
    }
#endif
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto row = destination.subspan(i * row_bytes_size, row_bytes_size);
        const auto id  = static_cast<std::uint64_t>(ids[i]);
        if (mapped_rows) {
            std::memcpy(row.data(), mapped_rows + id * row_bytes_size, row_bytes_size);
        } else {
            reader->read_into(offset + id * row_bytes_size, row);
        }
    }
}

bool file_embedding_suits(const artifact::Reader& reader) {
    try {
        const auto& bindings = reader.directory().bindings;
        const auto found     = bindings.find(kTable);
        if (found == bindings.end() || found->second.parts.size() != 1) { return false; }
        const auto object  = found->second.parts.front().object;
        const auto table   = validate_table(reader, object, found->second);
        return reader.can_map_range(table.offset, table.bytes);
    } catch (const std::exception&) {
        return false;
    }
}

} // namespace ninfer::models::mistral5
