#pragma once

#include "ninfer/model_enums.h"

namespace ninfer::runtime {

// Mistral 5's automatic token-embedding placement. Device experts keep the table on the GPU.
// With host or disk experts the table stays off the device: File when the resolved speculative
// backend is not MTP and the table maps directly from one artifact file, Host otherwise (MTP
// drafts read GPU-generated token rows on the round's critical path, and the reader fallback is
// slower than the mapped host table).
[[nodiscard]] inline EmbeddingResidency
resolve_mistral5_embedding(bool experts_off_device, SpeculativeBackend backend,
                           bool file_suits) noexcept {
    if (!experts_off_device) { return EmbeddingResidency::Device; }
    if (backend != SpeculativeBackend::Mtp && file_suits) { return EmbeddingResidency::File; }
    return EmbeddingResidency::Host;
}

} // namespace ninfer::runtime
