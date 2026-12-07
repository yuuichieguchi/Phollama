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
    RecGen,  // Section 2.3.3: Retains ONLY top-level KV^{(L)} after full multi-resolution prefill
    HierGen, // Section 2.3.2: Retains all encoder KV^{(1..L)} and re-encodes generated chunks bottom-up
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
    std::string finish_reason = "stop";
    GenerationStats stats;
};

struct TransformerLayerWeights {
    const float* attn_norm = nullptr;
    WeightView wq;
    const float* bq = nullptr;
    WeightView wk;
    const float* bk = nullptr;
    WeightView wv;
    const float* bv = nullptr;
    WeightView wo;
    const float* bo = nullptr;
    const float* ffn_norm = nullptr;
    WeightView w_gate;
    WeightView w_up;
    WeightView w_down;
};

struct EncoderLevelWeights {
    bool has_linear_chunker = false;
    WeightView chunker;
    const float* chunker_bias = nullptr;
    std::vector<TransformerLayerWeights> layers;
    const float* norm = nullptr;
};

struct DecoderLevelWeights {
    const float* start_latent = nullptr; // \widehat{X}_0^{(l)} \in R^{D_l}
    WeightView converter;                // U^{(l)}: [R_l * d_target, D_l]
    const float* converter_bias = nullptr;
    const float* step_seed = nullptr;    // Initial query vector for continuous latent decoder (l >= 2)
    WeightView token_embed;              // Token embedder [vocab, D_1] for l == 1
    std::vector<TransformerLayerWeights> layers;
    const float* norm = nullptr;
};

struct KVCache {
    uint32_t n_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    size_t length = 0;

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

    MemoryEstimate estimate_kv_memory(size_t context_tokens) const;

    GenerationResult generate(const std::vector<uint32_t>& prompt_tokens,
                              const SamplingParams& params,
                              const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const;

    std::vector<std::vector<float>> trace_top_level_states(const std::vector<uint32_t>& prompt_tokens,
                                                           size_t num_meta_steps,
                                                           InferenceMode mode,
                                                           uint64_t seed = 42) const;

private:
    const PhufFile& model_file_;
    PhotonConfig cfg_;

    WeightView embed_0_;
    std::vector<EncoderLevelWeights> encoders_;
    std::vector<DecoderLevelWeights> decoders_;
    WeightView lm_head_;

    void bind_weights();

    float effective_rope_theta(size_t level_idx) const {
        float t = cfg_.levels[level_idx].rope_theta;
        return (t > 0.0f) ? t : cfg_.rope_theta;
    }

    float effective_rope_scale(size_t level_idx) const {
        float s = cfg_.levels[level_idx].rope_scale;
        return (s > 0.0f) ? s : 1.0f;
    }

    void run_transformer_stack(const float* x_in,
                               size_t seq_len,
                               uint32_t d_model,
                               uint32_t d_ff,
                               uint32_t n_heads,
                               uint32_t n_kv_heads,
                               uint32_t head_dim,
                               float rope_theta,
                               float rope_scale,
                               const std::vector<TransformerLayerWeights>& layers,
                               const float* final_norm,
                               KVCache& kv_cache,
                               float* x_out) const;

    void apply_chunker(size_t level_idx, const float* chunk_inputs, size_t num_chunks, float* out) const;

    // Multi-resolution full-prompt prefill: encodes ALL floor(T / C_{\le l}) completed chunks at EVERY level l!
    // Populates:
    //  - enc_caches[0..L-1]
    //  - prev_latents[l] = exact preceding encoder state X^{(l+1)}_{M_{l+1}-1} (or start_latent if M_{l+1} == 0)
    //  - tail_chunks[l] = completed level-(l+1) encoder states inside the incomplete parent chunk [rem_chunks, D_{l+1}]
    void prefill_multi_resolution(const std::vector<uint32_t>& prompt_tokens,
                                  std::vector<KVCache>& enc_caches,
                                  std::vector<std::vector<float>>& prev_latents,
                                  std::vector<std::vector<float>>& tail_chunks) const;

    void encode_meta_contexts(const uint32_t* tokens,
                              size_t num_meta,
                              std::vector<KVCache>& enc_caches,
                              std::vector<std::vector<float>>& prev_latents) const;
};

} // namespace phollama
