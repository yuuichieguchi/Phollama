#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace phollama {

// Tracks exponentially decayed MoE expert co-activation patterns (intra-layer and cross-layer)
// to guide expert cache seeding and speculative prefetching.
class MoeCoactivationTracker {
public:
    explicit MoeCoactivationTracker(float decay = 0.995f, size_t max_edges_per_key = 32);

    // Record the active top-K experts selected for one token at `layer`.
    void record_layer_selection(uint32_t layer, const std::vector<uint32_t>& active_experts);

    // Record a batch of token selections (flattened [n_tokens, n_used]) from the MoE cache hot path.
    void record_layer_selection_batch(uint32_t layer, const int32_t* ids, size_t n_ids, int32_t n_used);

    // Predict co-activated experts for `layer` given currently selected experts (intra-layer)
    // and optional transitions from `layer - 1` (cross-layer).
    std::vector<uint32_t> predict_coactivated(uint32_t layer,
                                              const std::vector<uint32_t>& active_experts,
                                              size_t budget) const;

    // Predict experts likely to activate in `next_layer` given `prev_layer_active_experts`
    // using decayed cross-layer transition edges plus frequency tie-breaking.
    std::vector<uint32_t> predict_next_layer(uint32_t next_layer,
                                             const std::vector<uint32_t>& prev_layer_active_experts,
                                             size_t budget) const;

    // Return globally hottest experts for `layer` ordered by decayed activation score.
    std::vector<uint32_t> seed_hot_experts(uint32_t layer, size_t budget) const;

    // Persist/reload compact binary `.phca` profile (magic 'PHCA', version 1, FNV-1a checksum).
    bool save_to_file(const std::string& path) const;
    bool load_from_file(const std::string& path);

    size_t layer_count() const;
    uint64_t total_observations() const;
    void clear();

private:
    struct LayerState {
        std::unordered_map<uint32_t, float> freq;
        std::unordered_map<uint64_t, float> intra_edges; // key = (min(a,b) << 32) | max(a,b)
        std::unordered_map<uint64_t, float> cross_edges; // key = (prev_expert << 32) | next_expert
    };

    void decay_and_prune_locked(LayerState& st);

    float decay_ = 0.995f;
    size_t max_edges_per_key_ = 32;
    uint64_t total_obs_ = 0;
    uint32_t last_layer_ = UINT32_MAX;
    std::vector<uint32_t> last_experts_;
    std::unordered_map<uint32_t, LayerState> layers_;
    mutable std::mutex mutex_;
};

// Optional batched file reader: uses Linux io_uring when built with PHOLLAMA_HAS_IO_URING=1,
// falling back transparently to positional pread/ifstream on other platforms.
struct BatchReadItem {
    uint64_t offset = 0;
    void* dst = nullptr;
    size_t length = 0;
    int64_t bytes_read = -1;
};

bool io_uring_backend_available() noexcept;
bool read_file_batch_async_or_pread(const std::string& path,
                                    std::vector<BatchReadItem>& items,
                                    std::string* err_out = nullptr);

} // namespace phollama
