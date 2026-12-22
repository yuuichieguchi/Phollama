#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace phollama {

// Shared pure helpers for multimodal sentinel keys and segment-safe prefix caching.
namespace vision_sched {

constexpr uint32_t kMediaSentinelBit = 0x80000000u;

inline bool is_media_sentinel(uint32_t tok) {
    return (tok & kMediaSentinelBit) != 0u;
}

inline bool contains_media_sentinel(const std::vector<uint32_t>& toks) {
    for (uint32_t t : toks) {
        if (is_media_sentinel(t)) return true;
    }
    return false;
}

inline uint32_t make_media_sentinel(uint64_t chunk_hash, size_t idx) {
    uint64_t h = chunk_hash ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return kMediaSentinelBit | static_cast<uint32_t>(h & 0x7FFFFFFFu);
}

// Walk LCP back whenever cutting at `lcp` would leave part of a media sentinel run split.
inline size_t snap_lcp_outside_sentinels(const std::vector<uint32_t>& toks, size_t lcp) {
    lcp = std::min(lcp, toks.size());
    if (lcp > 0 && lcp < toks.size() && is_media_sentinel(toks[lcp])) {
        while (lcp > 0 && is_media_sentinel(toks[lcp - 1])) {
            --lcp;
        }
    }
    return lcp;
}

inline int32_t slot_pos_for_cut(const std::vector<int32_t>& cell_next_pos, size_t common) {
    if (common == 0) return 0;
    if (cell_next_pos.empty()) return static_cast<int32_t>(common);
    if (common <= cell_next_pos.size()) return cell_next_pos[common - 1];
    return cell_next_pos.back() + static_cast<int32_t>(common - cell_next_pos.size());
}

} // namespace vision_sched

struct EmbeddedVisionProbe {
    bool has_vision = false;
    std::string projector_type;   // "qwen3vl_merger", "qwen2.5vl_merger", "qwen2vl_merger", "muse-glimmer", "deepseek41v"
    std::string family;           // "qwen4_vl", "qwen3_vl", "qwen2_vl", "qwen2_5_vl", "muse_glimmer", "deepseek41v"
    size_t vision_tensor_count = 0;
    uint64_t vision_weight_bytes = 0;
    std::string reason_if_unsupported;
};

struct EmbeddedVisionMaterializeResult {
    bool ok = false;
    bool cache_hit = false;
    bool is_ephemeral = false;    // true when allow_disk_cache=false wrote a temp file to unlink on shutdown
    std::string mmproj_path;
    std::string projector_type;
    size_t tensor_count = 0;
    uint64_t file_bytes = 0;
    std::string error;
};

EmbeddedVisionProbe probe_embedded_safetensors_vision(const std::string& path_or_manifest);

EmbeddedVisionMaterializeResult materialize_embedded_safetensors_mmproj(
    const std::string& path_or_manifest,
    const std::string& cache_dir_override = "",
    bool allow_disk_cache = true,
    bool verbose = false);

} // namespace phollama
