#pragma once

#include "phollama/phuf.hpp"
#include "phollama/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

enum class InferenceMode {
    RecGen,  // Section 2.3.3: Retains ONLY top-level KV^{(L)}, updates from bottleneck reconstruction
    HierGen, // Section 2.3.2: Retains all encoder KV^{(1..L)} and re-encodes generated meta-contexts bottom-up
};

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    uint32_t top_k = 40;
    uint32_t max_tokens = 256;
    uint64_t seed = 12345;
    std::vector<std::string> stop_sequences;
    InferenceMode mode = InferenceMode::RecGen;
};

struct GenerationStats {
    InferenceMode mode = InferenceMode::RecGen;
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    size_t global_kv_bytes = 0;
    size_t local_kv_bytes = 0;
    size_t vanilla_equivalent_kv_bytes = 0;
    double kv_reduction_ratio = 1.0;

    double tokens_per_sec() const {
        return (decode_ms > 0.0) ? (static_cast<double>(completion_tokens) * 1000.0 / decode_ms) : 0.0;
    }
};

struct GenerationResult {
    std::string text;
    std::vector<uint32_t> token_ids;
    std::string finish_reason = "stop"; // "stop" | "length"
    GenerationStats stats;
};

struct TransformerLayerWeights {
    const float* attn_norm = nullptr;
    WeightView wq;
    WeightView wk;
    WeightView wv;
    WeightView wo;
    const float* ffn_norm = nullptr;
    WeightView w_gate;
    WeightView w_up;
    WeightView w_down;
};

struct EncoderLevelWeights {
    bool has_linear_chunker = false;
    WeightView chunker;
    std::vector<TransformerLayerWeights> layers;
    const float* norm = nullptr;
};

struct DecoderLevelWeights {
    const float* start_latent = nullptr; // \widehat{X}_0^{(l)} \in R^{D_l}
    WeightView converter;                // U^{(l)}: [R_l * d_target, D_l]
    const float* step_seed = nullptr;    // Initial query vector for continuous latent decoder (l >= 2)
    WeightView token_embed;              // Token embedder [vocab, D_1] for l == 1
    std::vector<TransformerLayerWeights> layers;
    const float* norm = nullptr;
};

struct KVCache {
    uint32_t n_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    size_t length = 0; // Cached sequence positions

    // Per layer: flat [capacity_or_len * n_kv_heads * head_dim]
    std::vector<std::vector<float>> keys;
    std::vector<std::vector<float>> values;

    void init(uint32_t layers, uint32_t kv_heads, uint32_t hdim, size_t reserve_tokens = 0);
    void clear();
    size_t memory_bytes() const;
};

struct MemoryEstimate {
    size_t context_tokens = 0;
    size_t recgen_global_kv_bytes = 0;
    size_t hiergen_global_kv_bytes = 0;
    size_t local_decoder_kv_bytes = 0;
    size_t vanilla_transformer_kv_bytes = 0;
};

class PhotonEngine {
public:
    explicit PhotonEngine(const PhufFile& model_file);

    const PhotonConfig& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return model_file_.tokenizer(); }
    const PhufFile& model_file() const { return model_file_; }

    // Theoretical per-session KV cache footprint at sequence length T
    MemoryEstimate estimate_kv_memory(size_t context_tokens) const;

    // Thread-safe stateless generation (creates an isolated session KV state per request)
    GenerationResult generate(const std::vector<uint32_t>& prompt_tokens,
                              const SamplingParams& params,
                              const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const;

    // Expose step-by-step meta-context top-level states X_g^{(L)} for Theorem A.6 verification
    std::vector<std::vector<float>> trace_top_level_states(const std::vector<uint32_t>& prompt_tokens,
                                                           size_t num_meta_steps,
                                                           InferenceMode mode,
                                                           uint64_t seed = 42) const;

private:
    const PhufFile& model_file_;
    PhotonConfig cfg_;

    WeightView embed_0_;
    std::vector<EncoderLevelWeights> encoders_; // index 0 => l=1, index L-1 => l=L
    std::vector<DecoderLevelWeights> decoders_; // index 0 => l=1, index L-1 => l=L
    WeightView lm_head_;

    void bind_weights();

    void run_transformer_stack(const float* x_in,
                               size_t seq_len,
                               uint32_t d_model,
                               uint32_t d_ff,
                               uint32_t n_heads,
                               uint32_t n_kv_heads,
                               uint32_t head_dim,
                               const std::vector<TransformerLayerWeights>& layers,
                               const float* final_norm,
                               KVCache& kv_cache,
                               float* x_out) const;

    // Chunk C_l vectors of dim d_in into 1 vector of dim d_out (Eq. 4)
    void apply_chunker(size_t level_idx, const float* chunk_inputs, size_t num_chunks, float* out) const;

    // Run bottom-up encoder hierarchy across `num_meta` contiguous meta-contexts (num_meta * B tokens)
    void encode_meta_contexts(const uint32_t* tokens,
                              size_t num_meta,
                              std::vector<KVCache>& enc_caches,
                              std::vector<float>& top_states_out) const;
};

} // namespace phollama
