#pragma once

#include "phollama/engine.hpp"
#include "phollama/phuf.hpp"
#include "phollama/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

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

class PhotonEngine final : public InferenceEngine {
public:
    explicit PhotonEngine(const PhufFile& model_file);
    explicit PhotonEngine(std::unique_ptr<PhufFile> owned_file,
                          uint32_t context_override = 0,
                          std::string alias = "");

    const PhotonConfig& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return model_file_.tokenizer(); }
    const PhufFile& model_file() const { return model_file_; }

    const ModelMetadata& metadata() const override { return metadata_; }

    std::vector<uint32_t> tokenize(std::string_view text, bool add_bos = false) const override {
        return model_file_.tokenizer().encode(text, add_bos);
    }

    std::string detokenize(const std::vector<uint32_t>& ids, bool skip_special = true) const override {
        return model_file_.tokenizer().decode(ids, skip_special);
    }

    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const JsonArray& tools = {},
                            bool add_generation_prompt = true) const override {
        return model_file_.tokenizer().format_chat(messages, tools, add_generation_prompt);
    }

    ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
        return model_file_.tokenizer().parse_assistant_output(raw_text);
    }

    std::vector<std::string> default_stop_sequences() const override {
        return {"<|im_end|>"};
    }

    MemoryEstimate estimate_kv_memory(size_t context_tokens) const;

    GenerationResult generate(const std::vector<uint32_t>& prompt_tokens,
                              const SamplingParams& params,
                              const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const override;

    bool eval_next_logits(const std::vector<uint32_t>& context_tokens,
                          std::vector<float>& logits_out,
                          double* step_ms_out = nullptr,
                          size_t* cached_tokens_out = nullptr,
                          const std::atomic<bool>* cancel_flag = nullptr) const override;

    bool is_eog_token(uint32_t token_id) const override {
        return token_id == tokenizer().eos_id() || token_id == tokenizer().im_end_id();
    }

    std::string inspect_report() const override;

    std::vector<std::vector<float>> trace_top_level_states(const std::vector<uint32_t>& prompt_tokens,
                                                           size_t num_meta_steps,
                                                           InferenceMode mode,
                                                           uint64_t seed = 42) const;

private:
    std::unique_ptr<PhufFile> owned_file_;
    const PhufFile& model_file_;
    PhotonConfig cfg_;
    ModelMetadata metadata_;

    WeightView embed_0_;
    std::vector<EncoderLevelWeights> encoders_;
    std::vector<DecoderLevelWeights> decoders_;
    WeightView lm_head_;

    struct PrecomputedRopeTable {
        size_t half_dim = 0;
        size_t capacity_pos = 0;
        float theta = 10000.0f;
        float scale = 1.0f;
        std::vector<float> cos_data;
        std::vector<float> sin_data;

        void ensure(size_t required_pos);
    };
    mutable std::vector<PrecomputedRopeTable> enc_rope_tables_;
    mutable std::vector<PrecomputedRopeTable> dec_rope_tables_;

    void init_metadata(uint32_t context_override, const std::string& alias);
    void bind_weights();
    void init_rope_tables();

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
                               PrecomputedRopeTable* rope_tab,
                               const std::vector<TransformerLayerWeights>& layers,
                               const float* final_norm,
                               KVCache& kv_cache,
                               float* x_out) const;

    void apply_chunker(size_t level_idx, const float* chunk_inputs, size_t num_chunks, float* out) const;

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
