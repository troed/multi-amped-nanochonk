#pragma once

// Loads a Mistral 5 Nano artifact for the tests on real artifacts: the routed experts where
// `place` says, no MTP, draft head or vision tower. The token embedding placement defaults to
// Device; NINFER_MISTRAL5_EMBEDDING=device|host|file selects another placement.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/mistral5/model.h"

#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ninfer::test {

inline EmbeddingResidency embedding_residency_from_env() {
    const char* place = std::getenv("NINFER_MISTRAL5_EMBEDDING");
    if (place == nullptr || std::string_view(place) == "device") {
        return EmbeddingResidency::Device;
    }
    if (std::string_view(place) == "host") { return EmbeddingResidency::Host; }
    if (std::string_view(place) == "file") { return EmbeddingResidency::File; }
    throw std::invalid_argument("NINFER_MISTRAL5_EMBEDDING is device, host or file");
}

inline const char* embedding_residency_name(EmbeddingResidency place) {
    switch (place) {
    case EmbeddingResidency::Device: return "device";
    case EmbeddingResidency::Host: return "host";
    case EmbeddingResidency::File: return "file";
    case EmbeddingResidency::Auto: return "auto";
    }
    return "unknown";
}

inline std::unique_ptr<models::mistral5::Model>
load_mistral5(const std::shared_ptr<const artifact::Reader>& reader, const char* path,
              ExpertResidency place, EmbeddingResidency embedding, DeviceContext& device) {
    return models::mistral5::load(*reader, path, place, {}, false, false, false, false, embedding,
                                  device, nullptr, {}, {}, {}, {}, {}, 0, false, reader);
}

inline std::unique_ptr<models::mistral5::Model>
load_mistral5(const std::shared_ptr<const artifact::Reader>& reader, const char* path,
              ExpertResidency place, DeviceContext& device) {
    return load_mistral5(reader, path, place, embedding_residency_from_env(), device);
}

} // namespace ninfer::test
