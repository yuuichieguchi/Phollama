#include "phollama/photon.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

namespace phollama {

void KVCache::init(uint32_t layers, uint32_t kv_heads, uint32_t hdim, size_t reserve_tokens) {
    n_layers = layers;
    n_kv_heads = kv_heads;
    head_dim = hdim;
    length = 0;
    keys.assign(layers, {});
    values.assign(layers, {});
    if (reserve_tokens > 0) {
        size_t cap = reserve_tokens * kv_heads * hdim;
        for (uint32_t l = 0; l < layers; ++l) {
            keys[l].reserve(cap);
            values[l].reserve(cap);
        }
    }
}

void KVCache::clear() {
    length = 0;
    for (auto& k : keys) k.clear();
    for (auto& v : values) v.clear();
}

size_t KVCache::memory_bytes() const {
    size_t total = 0;
    for (size_t l = 0; l < keys.size(); ++l) {
        total += (keys[l].size() + values[l].size()) * sizeof(float);
    }
    return total;
}

PhotonEngine::PhotonEngine(const PhufFile& model_file)
    : model_file_(model_file), cfg_(model_file.config()) {
    if (cfg_.levels.empty()) {
        throw std::runtime_error("PhotonEngine requires at least 1 hierarchy level");
    }
    bind_weights();
}

void PhotonEngine::bind_weights() {
    embed_0_ = model_file_.get_weight_2d("embed_0.weight", cfg_.vocab_size, cfg_.d_embed_0);

    size_t L = cfg_.levels.size();
    encoders_.resize(L);
    decoders_.resize(L);

    auto load_block = [&](const std::string& prefix, uint32_t d_model, uint32_t d_ff,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim) {
        TransformerLayerWeights b;
        uint32_t q_dim = n_heads * head_dim;
        uint32_t kv_dim = n_kv_heads * head_dim;
        b.attn_norm = model_file_.get_f32_1d(prefix + ".attn_norm.weight", d_model);
        b.wq = model_file_.get_weight_2d(prefix + ".wq.weight", q_dim, d_model);
        b.wk = model_file_.get_weight_2d(prefix + ".wk.weight", kv_dim, d_model);
        b.wv = model_file_.get_weight_2d(prefix + ".wv.weight", kv_dim, d_model);
        b.wo = model_file_.get_weight_2d(prefix + ".wo.weight", d_model, q_dim);
        b.ffn_norm = model_file_.get_f32_1d(prefix + ".ffn_norm.weight", d_model);
        b.w_gate = model_file_.get_weight_2d(prefix + ".w_gate.weight", d_ff, d_model);
        b.w_up = model_file_.get_weight_2d(prefix + ".w_up.weight", d_ff, d_model);
        b.w_down = model_file_.get_weight_2d(prefix + ".w_down.weight", d_model, d_ff);
        return b;
    };

    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        uint32_t d_prev = (idx == 0) ? cfg_.d_embed_0 : cfg_.levels[idx - 1].d_model;
        std::string p = "enc." + std::to_string(idx + 1);

        EncoderLevelWeights& ew = encoders_[idx];
        ew.has_linear_chunker = lv.chunker_has_linear;
        if (lv.chunker_has_linear) {
            ew.chunker = model_file_.get_weight_2d(p + ".chunker.weight", lv.d_model,
                                                   static_cast<size_t>(lv.chunk_size) * d_prev);
        } else if (lv.chunk_size * d_prev != lv.d_model) {
            throw std::runtime_error("Concatenate chunker at level " + std::to_string(idx + 1) +
                                     " requires chunk_size * d_prev == d_model");
        }
        ew.layers.resize(lv.n_enc_layers);
        for (uint32_t i = 0; i < lv.n_enc_layers; ++i) {
            ew.layers[i] = load_block(p + ".layers." + std::to_string(i),
                                      lv.d_model, lv.d_ff, lv.n_heads, lv.n_kv_heads, lv.head_dim);
        }
        ew.norm = model_file_.get_f32_1d(p + ".norm.weight", lv.d_model);
    }

    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        uint32_t d_target = (idx == 0) ? lv.d_model : cfg_.levels[idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;
        std::string p = "dec." + std::to_string(idx + 1);

        DecoderLevelWeights& dw = decoders_[idx];
        dw.start_latent = model_file_.get_f32_1d(p + ".start_latent", lv.d_model);
        dw.converter = model_file_.get_weight_2d(p + ".converter.weight",
                                                 static_cast<size_t>(lv.converter_tokens) * d_target,
                                                 lv.d_model);
        if (idx == 0) {
            dw.token_embed = model_file_.get_weight_2d("dec.1.token_embed.weight", cfg_.vocab_size, d_target);
        } else {
            dw.step_seed = model_file_.get_optional_f32_1d(p + ".step_seed", d_target);
        }

        dw.layers.resize(lv.n_dec_layers);
        for (uint32_t i = 0; i < lv.n_dec_layers; ++i) {
            dw.layers[i] = load_block(p + ".layers." + std::to_string(i),
                                      d_target, lv.d_ff, lv.n_heads, lv.n_kv_heads, dec_head_dim);
        }
        dw.norm = model_file_.get_f32_1d(p + ".norm.weight", d_target);
    }

    lm_head_ = model_file_.get_weight_2d("lm_head.weight", cfg_.vocab_size, cfg_.levels[0].d_model);
}

MemoryEstimate PhotonEngine::estimate_kv_memory(size_t context_tokens) const {
    MemoryEstimate est;
    est.context_tokens = context_tokens;

    size_t total_equiv_layers = 0;
    for (size_t idx = 0; idx < cfg_.levels.size(); ++idx) {
        const auto& lv = cfg_.levels[idx];
        size_t stride = cfg_.cumulative_chunk_size(idx + 1);
        size_t units = (context_tokens + stride - 1) / stride;
        size_t per_pos_bytes = 2ULL * lv.n_kv_heads * lv.head_dim * sizeof(float);
        size_t enc_level_kv = units * lv.n_enc_layers * per_pos_bytes;

        est.hiergen_global_kv_bytes += enc_level_kv;
        if (idx + 1 == cfg_.levels.size()) {
            est.recgen_global_kv_bytes = enc_level_kv;
        }

        uint32_t d_target = (idx == 0) ? lv.d_model : cfg_.levels[idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;
        size_t window = lv.converter_tokens + lv.chunk_size;
        est.local_decoder_kv_bytes += window * lv.n_dec_layers * 2ULL * lv.n_kv_heads * dec_head_dim * sizeof(float);

        total_equiv_layers += lv.n_enc_layers + lv.n_dec_layers;
    }

    const auto& lv1 = cfg_.levels[0];
    est.vanilla_transformer_kv_bytes =
        context_tokens * total_equiv_layers * 2ULL * lv1.n_kv_heads * lv1.head_dim * sizeof(float);
    return est;
}

void PhotonEngine::run_transformer_stack(const float* x_in,
                                         size_t seq_len,
                                         uint32_t d_model,
                                         uint32_t d_ff,
                                         uint32_t n_heads,
                                         uint32_t n_kv_heads,
                                         uint32_t head_dim,
                                         const std::vector<TransformerLayerWeights>& layers,
                                         const float* final_norm,
                                         KVCache& kv_cache,
                                         float* x_out) const {
    if (seq_len == 0) return;
    const size_t start_pos = kv_cache.length;
    const size_t total_len = start_pos + seq_len;
    const uint32_t q_dim = n_heads * head_dim;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t group_size = n_heads / n_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> cur(x_in, x_in + seq_len * d_model);
    std::vector<float> normed(seq_len * d_model);
    std::vector<float> q(seq_len * q_dim);
    std::vector<float> k(seq_len * kv_dim);
    std::vector<float> v(seq_len * kv_dim);
    std::vector<float> attn_out(seq_len * q_dim);
    std::vector<float> proj_out(seq_len * d_model);
    std::vector<float> gate(seq_len * d_ff);
    std::vector<float> up(seq_len * d_ff);
    std::vector<float> swiglu(seq_len * d_ff);
    std::vector<float> scores(total_len);

    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& lw = layers[l];
        rmsnorm_forward(cur.data(), lw.attn_norm, seq_len, d_model, cfg_.rms_norm_eps, normed.data());

        linear_forward(normed.data(), seq_len, d_model, lw.wq, nullptr, q.data());
        linear_forward(normed.data(), seq_len, d_model, lw.wk, nullptr, k.data());
        linear_forward(normed.data(), seq_len, d_model, lw.wv, nullptr, v.data());

        rope_inplace(q.data(), seq_len, n_heads, head_dim, start_pos, cfg_.rope_theta);
        rope_inplace(k.data(), seq_len, n_kv_heads, head_dim, start_pos, cfg_.rope_theta);

        auto& k_cache = kv_cache.keys[l];
        auto& v_cache = kv_cache.values[l];
        k_cache.insert(k_cache.end(), k.begin(), k.end());
        v_cache.insert(v_cache.end(), v.begin(), v.end());

        // Causal Multi-Head / Grouped-Query Attention
        for (size_t s = 0; s < seq_len; ++s) {
            size_t causal_limit = start_pos + s + 1;
            for (uint32_t h = 0; h < n_heads; ++h) {
                uint32_t kv_h = h / group_size;
                const float* q_vec = q.data() + (s * n_heads + h) * head_dim;

                for (size_t t = 0; t < causal_limit; ++t) {
                    const float* k_vec = k_cache.data() + (t * n_kv_heads + kv_h) * head_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) dot += q_vec[d] * k_vec[d];
                    scores[t] = dot * inv_sqrt_d;
                }
                softmax_inplace(scores.data(), causal_limit);

                float* out_vec = attn_out.data() + (s * n_heads + h) * head_dim;
                std::fill(out_vec, out_vec + head_dim, 0.0f);
                for (size_t t = 0; t < causal_limit; ++t) {
                    float w = scores[t];
                    const float* v_vec = v_cache.data() + (t * n_kv_heads + kv_h) * head_dim;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        out_vec[d] += w * v_vec[d];
                    }
                }
            }
        }

        linear_forward(attn_out.data(), seq_len, q_dim, lw.wo, nullptr, proj_out.data());
        for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];

        rmsnorm_forward(cur.data(), lw.ffn_norm, seq_len, d_model, cfg_.rms_norm_eps, normed.data());
        linear_forward(normed.data(), seq_len, d_model, lw.w_gate, nullptr, gate.data());
        linear_forward(normed.data(), seq_len, d_model, lw.w_up, nullptr, up.data());
        swiglu_forward(gate.data(), up.data(), seq_len * d_ff, swiglu.data());
        linear_forward(swiglu.data(), seq_len, d_ff, lw.w_down, nullptr, proj_out.data());
        for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];
    }

    kv_cache.length = total_len;
    rmsnorm_forward(cur.data(), final_norm, seq_len, d_model, cfg_.rms_norm_eps, x_out);
}

void PhotonEngine::apply_chunker(size_t level_idx, const float* chunk_inputs, size_t num_chunks, float* out) const {
    const auto& lv = cfg_.levels[level_idx];
    const auto& ew = encoders_[level_idx];
    uint32_t d_prev = (level_idx == 0) ? cfg_.d_embed_0 : cfg_.levels[level_idx - 1].d_model;
    size_t concat_dim = static_cast<size_t>(lv.chunk_size) * d_prev;

    if (!ew.has_linear_chunker) {
        std::memcpy(out, chunk_inputs, num_chunks * concat_dim * sizeof(float));
        return;
    }
    linear_forward(chunk_inputs, num_chunks, concat_dim, ew.chunker, nullptr, out);
}

void PhotonEngine::encode_meta_contexts(const uint32_t* tokens,
                                        size_t num_meta,
                                        std::vector<KVCache>& enc_caches,
                                        std::vector<float>& top_states_out) const {
    if (num_meta == 0) return;
    const size_t B = cfg_.meta_context_size();
    const size_t total_tokens = num_meta * B;

    // Level 0 token embeddings X^{(0)} \in R^{total_tokens * d_embed_0}
    std::vector<float> cur_stream(total_tokens * cfg_.d_embed_0);
    for (size_t i = 0; i < total_tokens; ++i) {
        uint32_t tid = tokens[i] < cfg_.vocab_size ? tokens[i] : 0;
        decode_weight_row(embed_0_, tid, cur_stream.data() + i * cfg_.d_embed_0);
    }

    size_t cur_units = total_tokens;
    for (size_t idx = 0; idx < cfg_.levels.size(); ++idx) {
        const auto& lv = cfg_.levels[idx];
        const auto& ew = encoders_[idx];
        size_t next_units = cur_units / lv.chunk_size;

        std::vector<float> chunked(next_units * lv.d_model);
        apply_chunker(idx, cur_stream.data(), next_units, chunked.data());

        std::vector<float> contextualized(next_units * lv.d_model);
        run_transformer_stack(chunked.data(),
                              next_units,
                              lv.d_model,
                              lv.d_ff,
                              lv.n_heads,
                              lv.n_kv_heads,
                              lv.head_dim,
                              ew.layers,
                              ew.norm,
                              enc_caches[idx],
                              contextualized.data());
        cur_stream = std::move(contextualized);
        cur_units = next_units;
    }

    top_states_out = std::move(cur_stream); // [num_meta, D_L]
}

namespace {

uint32_t sample_logits(const float* logits,
                       size_t vocab_size,
                       const SamplingParams& params,
                       std::mt19937_64& rng) {
    if (params.temperature <= 1e-5f || params.top_k == 1) {
        return static_cast<uint32_t>(
            std::max_element(logits, logits + vocab_size) - logits);
    }

    struct Cand {
        uint32_t id;
        float logit;
    };
    std::vector<Cand> cands(vocab_size);
    for (size_t i = 0; i < vocab_size; ++i) {
        cands[i] = {static_cast<uint32_t>(i), logits[i] / params.temperature};
    }

    size_t k = (params.top_k > 0 && params.top_k < vocab_size) ? params.top_k : vocab_size;
    if (k < vocab_size) {
        std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k), cands.end(),
                          [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
        cands.resize(k);
    } else {
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
    }

    float max_l = cands[0].logit;
    float sum = 0.0f;
    for (auto& c : cands) {
        c.logit = std::exp(c.logit - max_l);
        sum += c.logit;
    }
    for (auto& c : cands) c.logit /= sum;

    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        float cum = 0.0f;
        size_t cutoff = cands.size();
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].logit;
            if (cum >= params.top_p) {
                cutoff = i + 1;
                break;
            }
        }
        cands.resize(std::max<size_t>(1, cutoff));
        float renorm = 0.0f;
        for (const auto& c : cands) renorm += c.logit;
        for (auto& c : cands) c.logit /= renorm;
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float acc = 0.0f;
    for (const auto& c : cands) {
        acc += c.logit;
        if (r <= acc) return c.id;
    }
    return cands.back().id;
}

} // namespace

GenerationResult PhotonEngine::generate(const std::vector<uint32_t>& prompt_tokens,
                                        const SamplingParams& params,
                                        const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    auto t_start = std::chrono::steady_clock::now();

    GenerationResult result;
    result.stats.mode = params.mode;

    std::vector<uint32_t> prompt = prompt_tokens;
    if (prompt.empty()) {
        prompt.push_back(tokenizer().bos_id());
    }
    result.stats.prompt_tokens = prompt.size();

    const size_t L = cfg_.levels.size();
    const size_t B = cfg_.meta_context_size();

    // Initialize encoder KV caches
    std::vector<KVCache> enc_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        enc_caches[idx].init(lv.n_enc_layers, lv.n_kv_heads, lv.head_dim);
    }

    // Reusable bounded local decoder KV caches (max window R_l + C_l)
    std::vector<KVCache> dec_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        uint32_t d_target = (idx == 0) ? lv.d_model : cfg_.levels[idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;
        dec_caches[idx].init(lv.n_dec_layers, lv.n_kv_heads, dec_head_dim, lv.converter_tokens + lv.chunk_size);
    }

    // 1. Hierarchical Prefill on all complete meta-contexts in the prompt
    const size_t full_metas = prompt.size() / B;
    const size_t rem_tokens = prompt.size() % B;

    // Current conditioning top-level latent X_g^{(L)} (uses learned start_latent when g == 0)
    std::vector<float> cur_top_latent(decoders_[L - 1].start_latent,
                                      decoders_[L - 1].start_latent + cfg_.levels[L - 1].d_model);

    if (full_metas > 0) {
        std::vector<float> all_top_states;
        encode_meta_contexts(prompt.data(), full_metas, enc_caches, all_top_states);
        const float* last_state = all_top_states.data() + (full_metas - 1) * cfg_.levels[L - 1].d_model;
        cur_top_latent.assign(last_state, last_state + cfg_.levels[L - 1].d_model);
    }

    // Section 2.3.3 (RecGen): Discard lower-level encoder KV caches 1..L-1 right after prefill!
    if (params.mode == InferenceMode::RecGen) {
        for (size_t idx = 0; idx + 1 < L; ++idx) {
            enc_caches[idx].clear();
            for (auto& k : enc_caches[idx].keys) k.shrink_to_fit();
            for (auto& v : enc_caches[idx].values) v.shrink_to_fit();
        }
    }

    auto t_after_prefill = std::chrono::steady_clock::now();
    result.stats.prefill_ms =
        std::chrono::duration<double, std::milli>(t_after_prefill - t_start).count();

    std::mt19937_64 rng(params.seed);
    size_t generated_count = 0;
    bool stop_triggered = false;
    size_t peak_local_kv_bytes = 0;

    // Recursive helper for top-down decoding of a single level-`level_idx` chunk.
    // For l == L, returns bottleneck reconstruction \widehat{X}^{(L-1)} [C_L, D_{L-1}] when L >= 2.
    std::vector<uint32_t> current_meta_tokens;
    current_meta_tokens.reserve(B);
    size_t meta_pos_in_first = 0; // Tracks teacher-forced remainder positions [0..rem_tokens)
    bool in_initial_partial_meta = (rem_tokens > 0);
    uint32_t pending_first_token_from_prompt = 0;
    bool has_pending_prompt_last = false;

    // Note on causal next-token prediction:
    // If prompt has exact multiple of B (rem_tokens == 0), `cur_top_latent` X_g^{(L)} summarizes t_{1:gB}
    // and directly conditions generation of t_{gB+1 : (g+1)B}!
    // If prompt has partial tail `rem_tokens` > 0 in meta-context g+1, positions 0..(rem_tokens-1) inside
    // meta-context g+1 are teacher-forced with prompt[full_metas*B + pos], and generation begins at `rem_tokens`!

    std::function<void(size_t, const float*, float*)> decode_level_chunk;
    decode_level_chunk = [&](size_t level_idx, const float* parent_latent, float* recon_out) {
        const auto& lv = cfg_.levels[level_idx];
        const auto& dw = decoders_[level_idx];
        uint32_t d_target = (level_idx == 0) ? lv.d_model : cfg_.levels[level_idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;

        // Converter U^{(l)}(parent_latent) -> [R_l, d_target]
        std::vector<float> u_prefix(static_cast<size_t>(lv.converter_tokens) * d_target);
        linear_forward(parent_latent, 1, lv.d_model, dw.converter, nullptr, u_prefix.data());

        if (level_idx == 0) {
            // Token-level local causal decoder G^{(1)} with bounded window R_1 + C_1
            KVCache& local_kv = dec_caches[0];
            local_kv.clear();

            std::vector<float> prefix_out(u_prefix.size());
            run_transformer_stack(u_prefix.data(),
                                  lv.converter_tokens,
                                  d_target,
                                  lv.d_ff,
                                  lv.n_heads,
                                  lv.n_kv_heads,
                                  dec_head_dim,
                                  dw.layers,
                                  dw.norm,
                                  local_kv,
                                  prefix_out.data());

            // Last prefix state predicts j=1 token in this chunk
            std::vector<float> last_hidden(
                prefix_out.data() + static_cast<size_t>(lv.converter_tokens - 1) * d_target,
                prefix_out.data() + static_cast<size_t>(lv.converter_tokens) * d_target);
            std::vector<float> logits(cfg_.vocab_size);
            std::vector<float> tok_emb(d_target);

            for (uint32_t j = 0; j < lv.chunk_size; ++j) {
                uint32_t chosen_token = 0;
                bool is_teacher_forced = in_initial_partial_meta && (meta_pos_in_first < rem_tokens);

                if (is_teacher_forced) {
                    chosen_token = prompt[full_metas * B + meta_pos_in_first];
                    ++meta_pos_in_first;
                } else if (!stop_triggered && generated_count < params.max_tokens) {
                    linear_forward(last_hidden.data(), 1, d_target, lm_head_, nullptr, logits.data());
                    // Mask pad/bos during normal sampling
                    if (tokenizer().pad_id() < cfg_.vocab_size) logits[tokenizer().pad_id()] = -1e9f;
                    chosen_token = sample_logits(logits.data(), cfg_.vocab_size, params, rng);

                    if (chosen_token == tokenizer().eos_id() || chosen_token == tokenizer().im_end_id()) {
                        stop_triggered = true;
                        result.finish_reason = "stop";
                    } else {
                        std::string piece = tokenizer().decode_token(chosen_token, true);
                        result.token_ids.push_back(chosen_token);
                        result.text += piece;
                        ++generated_count;

                        // Check user stop sequences
                        for (const auto& stop_seq : params.stop_sequences) {
                            if (!stop_seq.empty() && result.text.size() >= stop_seq.size() &&
                                result.text.compare(result.text.size() - stop_seq.size(),
                                                    stop_seq.size(), stop_seq) == 0) {
                                result.text.resize(result.text.size() - stop_seq.size());
                                stop_triggered = true;
                                result.finish_reason = "stop";
                                break;
                            }
                        }

                        if (!stop_triggered && on_token) {
                            if (!on_token(chosen_token, piece)) {
                                stop_triggered = true;
                                result.finish_reason = "stop";
                            }
                        }
                        if (generated_count >= params.max_tokens && !stop_triggered) {
                            stop_triggered = true;
                            result.finish_reason = "length";
                        }
                    }
                } else {
                    chosen_token = tokenizer().pad_id();
                }

                current_meta_tokens.push_back(chosen_token);
                if (recon_out != nullptr) {
                    std::memcpy(recon_out + j * d_target, last_hidden.data(), d_target * sizeof(float));
                }

                if (j + 1 < lv.chunk_size && (!stop_triggered || (in_initial_partial_meta && meta_pos_in_first < rem_tokens))) {
                    uint32_t safe_id = chosen_token < cfg_.vocab_size ? chosen_token : 0;
                    decode_weight_row(dw.token_embed, safe_id, tok_emb.data());
                    run_transformer_stack(tok_emb.data(),
                                          1,
                                          d_target,
                                          lv.d_ff,
                                          lv.n_heads,
                                          lv.n_kv_heads,
                                          dec_head_dim,
                                          dw.layers,
                                          dw.norm,
                                          local_kv,
                                          last_hidden.data());
                }
            }

            size_t cur_local = 0;
            for (const auto& dc : dec_caches) cur_local += dc.memory_bytes();
            peak_local_kv_bytes = std::max(peak_local_kv_bytes, cur_local);
            return;
        }

        // Higher-level continuous latent decoder G^{(l)} (l >= 2, Eq. 6):
        // Autoregressively produces C_l lower-level conditioning latents \widehat{X}^{(l-1)}_{I_g^{(l)}, 1..C_l}
        KVCache& local_kv = dec_caches[level_idx];
        local_kv.clear();

        std::vector<float> prefix_out(u_prefix.size());
        run_transformer_stack(u_prefix.data(),
                              lv.converter_tokens,
                              d_target,
                              lv.d_ff,
                              lv.n_heads,
                              lv.n_kv_heads,
                              dec_head_dim,
                              dw.layers,
                              dw.norm,
                              local_kv,
                              prefix_out.data());

        std::vector<float> step_query(d_target, 0.0f);
        if (dw.step_seed != nullptr) {
            std::memcpy(step_query.data(), dw.step_seed, d_target * sizeof(float));
        } else {
            std::memcpy(step_query.data(),
                        prefix_out.data() + static_cast<size_t>(lv.converter_tokens - 1) * d_target,
                        d_target * sizeof(float));
        }

        std::vector<float> lower_latents(static_cast<size_t>(lv.chunk_size) * d_target);
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            float* out_j = lower_latents.data() + static_cast<size_t>(j) * d_target;
            if (j == 0 && dw.step_seed == nullptr) {
                std::memcpy(out_j, step_query.data(), d_target * sizeof(float));
            } else {
                const float* q_in = (j == 0) ? step_query.data()
                                             : (lower_latents.data() + static_cast<size_t>(j - 1) * d_target);
                run_transformer_stack(q_in,
                                      1,
                                      d_target,
                                      lv.d_ff,
                                      lv.n_heads,
                                      lv.n_kv_heads,
                                      dec_head_dim,
                                      dw.layers,
                                      dw.norm,
                                      local_kv,
                                      out_j);
            }
        }

        if (recon_out != nullptr) {
            std::memcpy(recon_out, lower_latents.data(), lower_latents.size() * sizeof(float));
        }

        size_t cur_local = 0;
        for (const auto& dc : dec_caches) cur_local += dc.memory_bytes();
        peak_local_kv_bytes = std::max(peak_local_kv_bytes, cur_local);

        // Descend top-down into level_idx - 1 for each sub-chunk j = 1..C_l
        // Note: To preserve causal conditioning U_{g'-1}^{(l-1)} (Section 2.1.2), sub-chunk j=0 uses
        // either the previous sub-chunk latent or start_latent at the start of the sequence, and here
        // each generated \widehat{X}^{(l-1)}_j directly conditions its child chunk!
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            if (stop_triggered && !(in_initial_partial_meta && meta_pos_in_first < rem_tokens)) break;
            const float* child_cond = lower_latents.data() + static_cast<size_t>(j) * d_target;
            decode_level_chunk(level_idx - 1, child_cond, nullptr);
        }
    };

    (void)pending_first_token_from_prompt;
    (void)has_pending_prompt_last;

    // 2. Meta-context decoding loop
    const uint32_t top_d = cfg_.levels[L - 1].d_model;
    const uint32_t bottleneck_d = (L >= 2) ? cfg_.levels[L - 2].d_model : cfg_.levels[0].d_model;
    std::vector<float> bottleneck_recon(static_cast<size_t>(cfg_.levels[L - 1].chunk_size) * bottleneck_d);

    while (!stop_triggered && generated_count < params.max_tokens) {
        current_meta_tokens.clear();
        decode_level_chunk(L - 1, cur_top_latent.data(), bottleneck_recon.data());
        in_initial_partial_meta = false;

        if (stop_triggered || generated_count >= params.max_tokens) {
            break;
        }

        // Advance global state to step g + 1 for the next meta-context!
        if (params.mode == InferenceMode::RecGen && L >= 2) {
            // Equation (13): \widehat{A}_{g+1}^{(L)} = C^{(L)}(\widehat{X}^{(L-1)}_{I_{g+1}^{(L)}})
            std::vector<float> a_hat(top_d);
            apply_chunker(L - 1, bottleneck_recon.data(), 1, a_hat.data());
            const auto& top_lv = cfg_.levels[L - 1];
            const auto& top_ew = encoders_[L - 1];
            run_transformer_stack(a_hat.data(),
                                  1,
                                  top_lv.d_model,
                                  top_lv.d_ff,
                                  top_lv.n_heads,
                                  top_lv.n_kv_heads,
                                  top_lv.head_dim,
                                  top_ew.layers,
                                  top_ew.norm,
                                  enc_caches[L - 1],
                                  cur_top_latent.data());
        } else {
            // HierGen (or single-level L==1): Re-encode the newly generated B tokens bottom-up
            while (current_meta_tokens.size() < B) {
                current_meta_tokens.push_back(tokenizer().pad_id());
            }
            std::vector<float> next_top;
            encode_meta_contexts(current_meta_tokens.data(), 1, enc_caches, next_top);
            cur_top_latent = std::move(next_top);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    result.stats.decode_ms =
        std::chrono::duration<double, std::milli>(t_end - t_after_prefill).count();
    result.stats.completion_tokens = result.token_ids.size();

    size_t global_kv = 0;
    for (const auto& ec : enc_caches) global_kv += ec.memory_bytes();
    result.stats.global_kv_bytes = global_kv;
    result.stats.local_kv_bytes = peak_local_kv_bytes;

    size_t total_seq = result.stats.prompt_tokens + result.stats.completion_tokens;
    MemoryEstimate est = estimate_kv_memory(total_seq);
    result.stats.vanilla_equivalent_kv_bytes = est.vanilla_transformer_kv_bytes;
    size_t active_photon_kv = global_kv + peak_local_kv_bytes;
    result.stats.kv_reduction_ratio =
        (active_photon_kv > 0)
            ? (static_cast<double>(est.vanilla_transformer_kv_bytes) / static_cast<double>(active_photon_kv))
            : 1.0;

    return result;
}

std::vector<std::vector<float>> PhotonEngine::trace_top_level_states(const std::vector<uint32_t>& prompt_tokens,
                                                                     size_t num_meta_steps,
                                                                     InferenceMode mode,
                                                                     uint64_t seed) const {
    const size_t L = cfg_.levels.size();
    const size_t B = cfg_.meta_context_size();

    std::vector<uint32_t> aligned_prompt = prompt_tokens;
    while (aligned_prompt.empty() || (aligned_prompt.size() % B != 0)) {
        aligned_prompt.push_back(tokenizer().bos_id());
    }

    std::vector<KVCache> enc_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        enc_caches[idx].init(lv.n_enc_layers, lv.n_kv_heads, lv.head_dim);
    }
    std::vector<KVCache> dec_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        uint32_t d_target = (idx == 0) ? lv.d_model : cfg_.levels[idx - 1].d_model;
        dec_caches[idx].init(lv.n_dec_layers, lv.n_kv_heads, d_target / lv.n_heads);
    }

    std::vector<float> prefill_top;
    encode_meta_contexts(aligned_prompt.data(), aligned_prompt.size() / B, enc_caches, prefill_top);

    uint32_t top_d = cfg_.levels[L - 1].d_model;
    std::vector<float> cur_top(prefill_top.end() - top_d, prefill_top.end());

    if (mode == InferenceMode::RecGen) {
        for (size_t idx = 0; idx + 1 < L; ++idx) enc_caches[idx].clear();
    }

    std::vector<std::vector<float>> traced;
    traced.push_back(cur_top);

    SamplingParams sp;
    sp.temperature = 0.0f; // Deterministic argmax coupling (Theorem A.6)
    sp.top_k = 1;
    sp.seed = seed;
    std::mt19937_64 rng(seed);

    uint32_t bottleneck_d = (L >= 2) ? cfg_.levels[L - 2].d_model : cfg_.levels[0].d_model;
    std::vector<float> bottleneck_recon(static_cast<size_t>(cfg_.levels[L - 1].chunk_size) * bottleneck_d);
    std::vector<uint32_t> meta_tokens;

    std::function<void(size_t, const float*, float*)> decode_step;
    decode_step = [&](size_t level_idx, const float* parent_latent, float* recon_out) {
        const auto& lv = cfg_.levels[level_idx];
        const auto& dw = decoders_[level_idx];
        uint32_t d_target = (level_idx == 0) ? lv.d_model : cfg_.levels[level_idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;

        std::vector<float> u_prefix(static_cast<size_t>(lv.converter_tokens) * d_target);
        linear_forward(parent_latent, 1, lv.d_model, dw.converter, nullptr, u_prefix.data());

        KVCache& local_kv = dec_caches[level_idx];
        local_kv.clear();
        std::vector<float> prefix_out(u_prefix.size());
        run_transformer_stack(u_prefix.data(), lv.converter_tokens, d_target, lv.d_ff,
                              lv.n_heads, lv.n_kv_heads, dec_head_dim, dw.layers, dw.norm,
                              local_kv, prefix_out.data());

        if (level_idx == 0) {
            std::vector<float> last_h(prefix_out.end() - d_target, prefix_out.end());
            std::vector<float> logits(cfg_.vocab_size);
            std::vector<float> emb(d_target);
            for (uint32_t j = 0; j < lv.chunk_size; ++j) {
                linear_forward(last_h.data(), 1, d_target, lm_head_, nullptr, logits.data());
                uint32_t tok = sample_logits(logits.data(), cfg_.vocab_size, sp, rng);
                meta_tokens.push_back(tok);
                if (recon_out) std::memcpy(recon_out + j * d_target, last_h.data(), d_target * sizeof(float));
                if (j + 1 < lv.chunk_size) {
                    decode_weight_row(dw.token_embed, tok, emb.data());
                    run_transformer_stack(emb.data(), 1, d_target, lv.d_ff, lv.n_heads, lv.n_kv_heads,
                                          dec_head_dim, dw.layers, dw.norm, local_kv, last_h.data());
                }
            }
            return;
        }

        std::vector<float> lower(static_cast<size_t>(lv.chunk_size) * d_target);
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            const float* q_in = (j == 0)
                                    ? (dw.step_seed ? dw.step_seed
                                                    : (prefix_out.data() + (lv.converter_tokens - 1) * d_target))
                                    : (lower.data() + (j - 1) * d_target);
            run_transformer_stack(q_in, 1, d_target, lv.d_ff, lv.n_heads, lv.n_kv_heads,
                                  dec_head_dim, dw.layers, dw.norm, local_kv, lower.data() + j * d_target);
        }
        if (recon_out) std::memcpy(recon_out, lower.data(), lower.size() * sizeof(float));
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            decode_step(level_idx - 1, lower.data() + j * d_target, nullptr);
        }
    };

    for (size_t step = 0; step < num_meta_steps; ++step) {
        meta_tokens.clear();
        decode_step(L - 1, cur_top.data(), bottleneck_recon.data());

        if (mode == InferenceMode::RecGen && L >= 2) {
            std::vector<float> a_hat(top_d);
            apply_chunker(L - 1, bottleneck_recon.data(), 1, a_hat.data());
            const auto& top_lv = cfg_.levels[L - 1];
            const auto& top_ew = encoders_[L - 1];
            run_transformer_stack(a_hat.data(), 1, top_lv.d_model, top_lv.d_ff,
                                  top_lv.n_heads, top_lv.n_kv_heads, top_lv.head_dim,
                                  top_ew.layers, top_ew.norm, enc_caches[L - 1], cur_top.data());
        } else {
            std::vector<float> next_top;
            encode_meta_contexts(meta_tokens.data(), 1, enc_caches, next_top);
            cur_top = std::move(next_top);
        }
        traced.push_back(cur_top);
    }

    return traced;
}

} // namespace phollama
