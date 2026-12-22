#include "phollama/photon.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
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
    init_metadata(0, "");
    init_rope_tables();
}

PhotonEngine::PhotonEngine(std::unique_ptr<PhufFile> owned_file,
                           uint32_t context_override,
                           std::string alias)
    : owned_file_(std::move(owned_file)), model_file_(*owned_file_), cfg_(model_file_.config()) {
    if (!owned_file_) {
        throw std::runtime_error("PhotonEngine null owned PhufFile");
    }
    if (cfg_.levels.empty()) {
        throw std::runtime_error("PhotonEngine requires at least 1 hierarchy level");
    }
    bind_weights();
    init_metadata(context_override, alias);
    init_rope_tables();
}

void PhotonEngine::init_metadata(uint32_t context_override, const std::string& alias) {
    if (context_override > 0) {
        cfg_.max_context_tokens = context_override;
    }
    metadata_.model_name = alias.empty() ? cfg_.model_name : alias;
    metadata_.architecture = "photon";
    metadata_.format = "phuf";
    metadata_.quantization = dtype_name(model_file_.primary_dtype());
    metadata_.path = model_file_.path();
    metadata_.vocab_size = cfg_.vocab_size;
    metadata_.max_context_tokens = cfg_.max_context_tokens;
    metadata_.parameter_count = model_file_.total_parameter_count();
    metadata_.weight_bytes = model_file_.total_weight_bytes();
    metadata_.is_photon = true;
    metadata_.supports_prefix_cache = false;

    JsonObject extra;
    extra["levels"] = static_cast<int64_t>(cfg_.num_levels());
    extra["meta_context_size"] = static_cast<int64_t>(cfg_.meta_context_size());
    extra["dtype"] = metadata_.quantization;
    extra["d_embed_0"] = static_cast<int64_t>(cfg_.d_embed_0);
    metadata_.extra_details = std::move(extra);
}

std::string PhotonEngine::inspect_report() const {
    std::ostringstream oss;
    oss << "Model Name         : " << metadata_.model_name << "\n"
        << "Backend            : photon (native)\n"
        << "Architecture       : photon\n"
        << "Format             : phuf\n"
        << "Primary DType      : " << metadata_.quantization << "\n"
        << "Parameters         : " << metadata_.parameter_count << "\n"
        << "Weight Size        : " << format_bytes_human(metadata_.weight_bytes) << "\n"
        << "Vocab Size         : " << cfg_.vocab_size << "\n"
        << "Context Window     : " << cfg_.max_context_tokens << " tokens\n"
        << "Base Embed Dim D_0 : " << cfg_.d_embed_0 << "\n"
        << "Hierarchy Levels L : " << cfg_.num_levels()
        << " (Meta-context B = " << cfg_.meta_context_size() << " tokens)\n\n";

    for (size_t i = 0; i < cfg_.levels.size(); ++i) {
        const auto& lv = cfg_.levels[i];
        oss << "  Level l=" << (i + 1)
            << ": C_" << (i + 1) << "=" << lv.chunk_size
            << ", R_" << (i + 1) << "=" << lv.converter_tokens
            << ", D_" << (i + 1) << "=" << lv.d_model
            << ", FFN=" << lv.d_ff
            << ", Heads=" << lv.n_heads << " (KV=" << lv.n_kv_heads << ")"
            << ", EncLayers=" << lv.n_enc_layers
            << ", DecLayers=" << lv.n_dec_layers
            << ", Chunker=" << (lv.chunker_has_linear ? "concat+linear" : "concat") << "\n";
    }

    oss << "\nKV-Cache Footprint Comparison (RecGen vs HierGen vs Vanilla Transformer):\n";
    for (size_t ctx : {2048ULL, 32768ULL, 131072ULL, 1048576ULL}) {
        auto est = estimate_kv_memory(ctx);
        size_t rec_total = est.recgen_global_kv_bytes + est.local_decoder_kv_bytes;
        size_t hier_total = est.hiergen_global_kv_bytes + est.local_decoder_kv_bytes;
        double ratio = static_cast<double>(est.vanilla_transformer_kv_bytes) / static_cast<double>(rec_total);
        oss << "  Context " << std::setw(7) << ctx << " tok | "
            << "RecGen: " << std::setw(10) << format_bytes_human(rec_total) << " | "
            << "HierGen: " << std::setw(10) << format_bytes_human(hier_total) << " | "
            << "Vanilla: " << std::setw(10) << format_bytes_human(est.vanilla_transformer_kv_bytes)
            << " (" << std::fixed << std::setprecision(1) << ratio << "x smaller in RecGen)\n";
    }
    return oss.str();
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
        b.bq = model_file_.get_optional_f32_1d(prefix + ".wq.bias", q_dim);
        b.wk = model_file_.get_weight_2d(prefix + ".wk.weight", kv_dim, d_model);
        b.bk = model_file_.get_optional_f32_1d(prefix + ".wk.bias", kv_dim);
        b.wv = model_file_.get_weight_2d(prefix + ".wv.weight", kv_dim, d_model);
        b.bv = model_file_.get_optional_f32_1d(prefix + ".wv.bias", kv_dim);
        b.wo = model_file_.get_weight_2d(prefix + ".wo.weight", d_model, q_dim);
        b.bo = model_file_.get_optional_f32_1d(prefix + ".wo.bias", d_model);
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
            ew.chunker_bias = model_file_.get_optional_f32_1d(p + ".chunker.bias", lv.d_model);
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
        size_t conv_out = static_cast<size_t>(lv.converter_tokens) * d_target;
        dw.converter = model_file_.get_weight_2d(p + ".converter.weight", conv_out, lv.d_model);
        dw.converter_bias = model_file_.get_optional_f32_1d(p + ".converter.bias", conv_out);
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

void PhotonEngine::PrecomputedRopeTable::ensure(size_t required_pos) {
    if (required_pos <= capacity_pos || half_dim == 0) return;
    const size_t new_cap = std::max(required_pos, std::max<size_t>(64, capacity_pos * 2));
    cos_data.resize(new_cap * half_dim);
    sin_data.resize(new_cap * half_dim);
    const float head_dim_f = static_cast<float>(half_dim * 2);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 1.0f;
    std::vector<float> freqs(half_dim);
    for (size_t i = 0; i < half_dim; ++i) {
        freqs[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / head_dim_f);
    }
    for (size_t p = capacity_pos; p < new_cap; ++p) {
        const float pos = static_cast<float>(p) * inv_scale;
        float* c_row = cos_data.data() + p * half_dim;
        float* s_row = sin_data.data() + p * half_dim;
        for (size_t i = 0; i < half_dim; ++i) {
            const float angle = pos * freqs[i];
            c_row[i] = std::cos(angle);
            s_row[i] = std::sin(angle);
        }
    }
    capacity_pos = new_cap;
}

void PhotonEngine::init_rope_tables() {
    const size_t L = cfg_.levels.size();
    enc_rope_tables_.resize(L);
    dec_rope_tables_.resize(L);
    const size_t max_ctx = std::max<size_t>(cfg_.max_context_tokens, 512);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        const size_t stride = cfg_.cumulative_chunk_size(idx + 1);
        const size_t enc_cap = std::max<size_t>(64, (max_ctx + stride - 1) / stride + 16);
        enc_rope_tables_[idx].half_dim = lv.head_dim / 2;
        enc_rope_tables_[idx].theta = effective_rope_theta(idx);
        enc_rope_tables_[idx].scale = effective_rope_scale(idx);
        enc_rope_tables_[idx].ensure(enc_cap);

        const uint32_t d_target = (idx == 0) ? lv.d_model : cfg_.levels[idx - 1].d_model;
        const uint32_t dec_head_dim = d_target / lv.n_heads;
        const size_t dec_cap = static_cast<size_t>(lv.converter_tokens) + lv.chunk_size + 16;
        dec_rope_tables_[idx].half_dim = dec_head_dim / 2;
        dec_rope_tables_[idx].theta = effective_rope_theta(idx);
        dec_rope_tables_[idx].scale = 1.0f;
        dec_rope_tables_[idx].ensure(dec_cap);
    }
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

namespace {

struct PhotonStackScratch {
    std::vector<float> cur;
    std::vector<float> normed;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attn_out;
    std::vector<float> proj_out;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> swiglu;
    std::vector<float> scores;
};

} // namespace

void PhotonEngine::run_transformer_stack(const float* x_in,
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
                                         float* x_out) const {
    if (seq_len == 0) return;
    const size_t start_pos = kv_cache.length;
    const size_t total_len = start_pos + seq_len;
    const uint32_t q_dim = n_heads * head_dim;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t group_size = n_heads / n_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    static thread_local PhotonStackScratch sc;
    const size_t n_cur = seq_len * d_model;
    const size_t n_q   = seq_len * q_dim;
    const size_t n_kv  = seq_len * kv_dim;
    const size_t n_ff  = seq_len * d_ff;

    if (sc.cur.size() < n_cur) sc.cur.resize(n_cur);
    if (sc.normed.size() < n_cur) sc.normed.resize(n_cur);
    if (sc.q.size() < n_q) sc.q.resize(n_q);
    if (sc.k.size() < n_kv) sc.k.resize(n_kv);
    if (sc.v.size() < n_kv) sc.v.resize(n_kv);
    if (sc.attn_out.size() < n_q) sc.attn_out.resize(n_q);
    if (sc.proj_out.size() < n_cur) sc.proj_out.resize(n_cur);
    if (sc.gate.size() < n_ff) sc.gate.resize(n_ff);
    if (sc.up.size() < n_ff) sc.up.resize(n_ff);
    if (sc.swiglu.size() < n_ff) sc.swiglu.resize(n_ff);
    if (sc.scores.size() < total_len * group_size) sc.scores.resize(total_len * group_size);

    std::memcpy(sc.cur.data(), x_in, n_cur * sizeof(float));

    const float* cos_rows = nullptr;
    const float* sin_rows = nullptr;
    if (rope_tab != nullptr && rope_tab->half_dim == head_dim / 2 && total_len <= rope_tab->capacity_pos) {
        cos_rows = rope_tab->cos_data.data() + start_pos * rope_tab->half_dim;
        sin_rows = rope_tab->sin_data.data() + start_pos * rope_tab->half_dim;
    }

    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& lw = layers[l];
        rmsnorm_forward(sc.cur.data(), lw.attn_norm, seq_len, d_model, cfg_.rms_norm_eps, sc.normed.data());

        linear_forward(sc.normed.data(), seq_len, d_model, lw.wq, lw.bq, sc.q.data());
        linear_forward(sc.normed.data(), seq_len, d_model, lw.wk, lw.bk, sc.k.data());
        linear_forward(sc.normed.data(), seq_len, d_model, lw.wv, lw.bv, sc.v.data());

        if (cos_rows != nullptr) {
            rope_inplace_precomputed(sc.q.data(), seq_len, n_heads, head_dim, cos_rows, sin_rows);
            rope_inplace_precomputed(sc.k.data(), seq_len, n_kv_heads, head_dim, cos_rows, sin_rows);
        } else {
            rope_inplace(sc.q.data(), seq_len, n_heads, head_dim, start_pos, rope_theta, rope_scale);
            rope_inplace(sc.k.data(), seq_len, n_kv_heads, head_dim, start_pos, rope_theta, rope_scale);
        }

        auto& k_cache = kv_cache.keys[l];
        auto& v_cache = kv_cache.values[l];
        const size_t old_kv_sz = k_cache.size();
        k_cache.resize(old_kv_sz + n_kv);
        v_cache.resize(old_kv_sz + n_kv);
        std::memcpy(k_cache.data() + old_kv_sz, sc.k.data(), n_kv * sizeof(float));
        std::memcpy(v_cache.data() + old_kv_sz, sc.v.data(), n_kv * sizeof(float));

        for (size_t s = 0; s < seq_len; ++s) {
            const size_t causal_limit = start_pos + s + 1;
            for (uint32_t kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
                const uint32_t h_base = kv_h * group_size;
                for (size_t t = 0; t < causal_limit; ++t) {
                    const float* k_vec = k_cache.data() + (t * n_kv_heads + kv_h) * head_dim;
                    for (uint32_t g = 0; g < group_size; ++g) {
                        const float* q_vec = sc.q.data() + (s * n_heads + h_base + g) * head_dim;
                        sc.scores[g * causal_limit + t] = dot_f32_fast(q_vec, k_vec, head_dim) * inv_sqrt_d;
                    }
                }
                for (uint32_t g = 0; g < group_size; ++g) {
                    softmax_inplace(sc.scores.data() + g * causal_limit, causal_limit);
                    float* out_vec = sc.attn_out.data() + (s * n_heads + h_base + g) * head_dim;
                    std::memset(out_vec, 0, head_dim * sizeof(float));
                }
                for (size_t t = 0; t < causal_limit; ++t) {
                    const float* v_vec = v_cache.data() + (t * n_kv_heads + kv_h) * head_dim;
                    for (uint32_t g = 0; g < group_size; ++g) {
                        const float w = sc.scores[g * causal_limit + t];
                        float* out_vec = sc.attn_out.data() + (s * n_heads + h_base + g) * head_dim;
                        axpy_f32_fast(w, v_vec, out_vec, head_dim);
                    }
                }
            }
        }

        linear_forward(sc.attn_out.data(), seq_len, q_dim, lw.wo, lw.bo, sc.proj_out.data());
        add_inplace_f32_fast(sc.cur.data(), sc.proj_out.data(), n_cur);

        rmsnorm_forward(sc.cur.data(), lw.ffn_norm, seq_len, d_model, cfg_.rms_norm_eps, sc.normed.data());
        linear_forward(sc.normed.data(), seq_len, d_model, lw.w_gate, nullptr, sc.gate.data());
        linear_forward(sc.normed.data(), seq_len, d_model, lw.w_up, nullptr, sc.up.data());
        swiglu_forward(sc.gate.data(), sc.up.data(), n_ff, sc.swiglu.data());
        linear_forward(sc.swiglu.data(), seq_len, d_ff, lw.w_down, nullptr, sc.proj_out.data());
        add_inplace_f32_fast(sc.cur.data(), sc.proj_out.data(), n_cur);
    }

    kv_cache.length = total_len;
    rmsnorm_forward(sc.cur.data(), final_norm, seq_len, d_model, cfg_.rms_norm_eps, x_out);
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
    linear_forward(chunk_inputs, num_chunks, concat_dim, ew.chunker, ew.chunker_bias, out);
}

void PhotonEngine::prefill_multi_resolution(const std::vector<uint32_t>& prompt_tokens,
                                            std::vector<KVCache>& enc_caches,
                                            std::vector<std::vector<float>>& prev_latents,
                                            std::vector<std::vector<float>>& tail_chunks) const {
    const size_t L = cfg_.levels.size();
    prev_latents.resize(L);
    tail_chunks.assign(L, {});
    for (size_t idx = 0; idx < L; ++idx) {
        prev_latents[idx].assign(decoders_[idx].start_latent,
                                 decoders_[idx].start_latent + cfg_.levels[idx].d_model);
    }

    if (prompt_tokens.empty()) return;

    // Level 0 embeddings X^{(0)}_{0..T-1}
    size_t cur_units = prompt_tokens.size();
    std::vector<float> cur_stream(cur_units * cfg_.d_embed_0);
    for (size_t i = 0; i < cur_units; ++i) {
        uint32_t tid = prompt_tokens[i] < cfg_.vocab_size ? prompt_tokens[i] : 0;
        decode_weight_row(embed_0_, tid, cur_stream.data() + i * cfg_.d_embed_0);
    }

    // Store all computed encoder streams X^{(1)}, ..., X^{(L)} so we can extract exact boundary & tail latents
    std::vector<std::vector<float>> level_streams(L);
    std::vector<size_t> level_counts(L, 0);

    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        const auto& ew = encoders_[idx];
        size_t n_chunks = cur_units / lv.chunk_size;
        level_counts[idx] = n_chunks;
        if (n_chunks == 0) break;

        std::vector<float> chunked(n_chunks * lv.d_model);
        apply_chunker(idx, cur_stream.data(), n_chunks, chunked.data());

        std::vector<float> contextualized(n_chunks * lv.d_model);
        enc_rope_tables_[idx].ensure(enc_caches[idx].length + n_chunks);
        run_transformer_stack(chunked.data(),
                              n_chunks,
                              lv.d_model,
                              lv.d_ff,
                              lv.n_heads,
                              lv.n_kv_heads,
                              lv.head_dim,
                              effective_rope_theta(idx),
                              effective_rope_scale(idx),
                              &enc_rope_tables_[idx],
                              ew.layers,
                              ew.norm,
                              enc_caches[idx],
                              contextualized.data());

        level_streams[idx] = contextualized;
        cur_stream = std::move(contextualized);
        cur_units = n_chunks;
    }

    // Populate causal conditioning state right at the start of the active (incomplete or next) meta-context:
    // Let M_L = level_counts[L - 1] be the number of completed top-level meta-contexts.
    // At the start of meta-context g_L = M_L (token offset M_L * B):
    //   For each level `idx`: the chunk index at meta-context start is start_g = M_L * (B / C_{\le idx+1}).
    //   If start_g > 0, `prev_latents[idx]` is X^{(idx+1)}_{start_g - 1}; else `start_latent`.
    //   Any additional completed encoder chunks X^{(idx+1)}_{start_g .. M_{idx+1}-1} inside this active
    //   meta-context are stored in `tail_chunks[idx]` so the top-down pass uses the TRUE bottom-up encoder
    //   states for all already-completed prompt sub-chunks!
    const size_t full_metas = level_counts[L - 1];
    const size_t B = cfg_.meta_context_size();

    for (size_t idx = 0; idx < L; ++idx) {
        const uint32_t d = cfg_.levels[idx].d_model;
        const size_t stride = cfg_.cumulative_chunk_size(idx + 1);
        const size_t start_g = (full_metas * B) / stride;
        const size_t total_g = level_counts[idx];

        if (start_g > 0 && start_g <= total_g) {
            const float* p = level_streams[idx].data() + (start_g - 1) * d;
            prev_latents[idx].assign(p, p + d);
        }
        if (total_g > start_g) {
            size_t tail_cnt = total_g - start_g;
            const float* p = level_streams[idx].data() + start_g * d;
            tail_chunks[idx].assign(p, p + tail_cnt * d);
        }
    }
}

void PhotonEngine::encode_meta_contexts(const uint32_t* tokens,
                                        size_t num_meta,
                                        std::vector<KVCache>& enc_caches,
                                        std::vector<std::vector<float>>& prev_latents) const {
    if (num_meta == 0) return;
    const size_t B = cfg_.meta_context_size();
    const size_t total_tokens = num_meta * B;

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
        enc_rope_tables_[idx].ensure(enc_caches[idx].length + next_units);
        run_transformer_stack(chunked.data(),
                              next_units,
                              lv.d_model,
                              lv.d_ff,
                              lv.n_heads,
                              lv.n_kv_heads,
                              lv.head_dim,
                              effective_rope_theta(idx),
                              effective_rope_scale(idx),
                              &enc_rope_tables_[idx],
                              ew.layers,
                              ew.norm,
                              enc_caches[idx],
                              contextualized.data());

        const float* last_vec = contextualized.data() + (next_units - 1) * lv.d_model;
        prev_latents[idx].assign(last_vec, last_vec + lv.d_model);

        cur_stream = std::move(contextualized);
        cur_units = next_units;
    }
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
    result.stats.is_photon = true;
    result.stats.backend = "photon";
    result.stats.architecture = "photon";

    std::vector<uint32_t> prompt = prompt_tokens;
    if (prompt.empty()) {
        prompt.push_back(tokenizer().bos_id());
    }
    result.stats.prompt_tokens = prompt.size();

    const size_t L = cfg_.levels.size();
    const size_t B = cfg_.meta_context_size();

    std::vector<KVCache> enc_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        enc_caches[idx].init(lv.n_enc_layers, lv.n_kv_heads, lv.head_dim);
    }

    std::vector<KVCache> dec_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        uint32_t d_target = (idx == 0) ? lv.d_model : cfg_.levels[idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;
        dec_caches[idx].init(lv.n_dec_layers, lv.n_kv_heads, dec_head_dim, lv.converter_tokens + lv.chunk_size);
    }

    // 1. Exact Multi-Resolution Prefill across ALL levels (zero blind tail sub-chunks!)
    std::vector<std::vector<float>> prev_latents;
    std::vector<std::vector<float>> tail_chunks;
    prefill_multi_resolution(prompt, enc_caches, prev_latents, tail_chunks);

    const size_t full_metas = prompt.size() / B;
    const size_t rem_tokens = prompt.size() % B;

    // In RecGen, discard lower-level encoder KV caches 1..L-1 AFTER extracting all multi-resolution tail states!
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
    size_t decoded_count = 0;
    bool stop_triggered = false;
    size_t peak_local_kv_bytes = 0;

    // Thinking Budget & Answer Room live enforcement state
    bool saw_think_open = params.prompt_opens_think;
    bool in_think = params.prompt_opens_think;
    bool think_closed = false;
    bool budget_wrapup_injected = false;
    size_t think_open_end_offset = 0;
    size_t thinking_tokens = 0;
    std::deque<uint32_t> forced_wrapup_tokens;
    EntityGroundingTracker grounding_tracker;
    if (params.enable_entity_grounding && !params.tools_root.empty()) {
        EntityGroundingOptions gopts;
        gopts.tools_root = params.tools_root;
        gopts.forced_tool_name = params.forced_tool_name;
        gopts.edit_tools = params.grounded_edit_tools;
        gopts.prompt_opens_think = params.prompt_opens_think;
        grounding_tracker = EntityGroundingTracker(std::move(gopts));
    }
    std::vector<uint32_t> wrapup_tokens_pretokenized;
    if (params.reasoning_budget_tokens >= 0 || params.enable_answer_room || params.answer_room_tokens > 0) {
        std::string wrap_str = params.reasoning_budget_message.empty()
                                   ? "\n</think>\n\n"
                                   : ("\n" + params.reasoning_budget_message + "\n</think>\n\n");
        wrapup_tokens_pretokenized = tokenize(wrap_str, false);
        if (params.prompt_opens_think && params.reasoning_budget_tokens == 0) {
            budget_wrapup_injected = true;
            in_think = false;
            think_closed = true;
            result.stats.thinking_budget_forced_close = true;
            for (uint32_t wt : wrapup_tokens_pretokenized) {
                forced_wrapup_tokens.push_back(wt);
            }
        }
    }

    std::vector<uint32_t> current_meta_tokens;
    current_meta_tokens.reserve(B);
    size_t meta_token_cursor = 0; // Position [0..B) inside the current meta-context
    bool in_initial_partial_meta = (rem_tokens > 0);
    std::vector<size_t> tail_consumed(L, 0);

    // Top-down recursive chunk decoder enforcing:
    //  (a) Exact causal conditioning U_{g-1}^{(l)} = U^{(l)}(prev_latents[l]) (Section 2.1.2 Eq. 5-6)
    //  (b) Local RoPE reset 0..(R_l + C_l - 1) per chunk (bounded attention span)
    //  (c) Exact encoder state injection for any sub-chunks already completed in the prompt tail!
    std::vector<float> soft_emb;
    bool have_soft_emb = false;
    uint32_t soft_low_entropy_streak = 0;
    bool soft_converged = false;
    size_t soft_steps = 0;
    double soft_entropy_accum = 0.0;
    size_t extra_token_allowance = 0;

    if (params.live_control) {
        const bool already_closed = params.live_control->think_closed.load(std::memory_order_acquire);
        if (already_closed) {
            in_think = false;
            think_closed = true;
        }
        params.live_control->active.store(true, std::memory_order_release);
        params.live_control->in_think.store(in_think, std::memory_order_release);
        params.live_control->think_closed.store(think_closed, std::memory_order_release);
    }

    std::function<void(size_t, float*)> decode_level_chunk;
    decode_level_chunk = [&](size_t level_idx, float* recon_out) {
        const auto& lv = cfg_.levels[level_idx];
        const auto& dw = decoders_[level_idx];
        uint32_t d_target = (level_idx == 0) ? lv.d_model : cfg_.levels[level_idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;

        // Condition on exact preceding level-(level_idx+1) latent X_{g-1}^{(l)}
        std::vector<float> u_prefix(static_cast<size_t>(lv.converter_tokens) * d_target);
        linear_forward(prev_latents[level_idx].data(), 1, lv.d_model, dw.converter, dw.converter_bias, u_prefix.data());

        if (level_idx == 0) {
            // Fast-path: if this entire C_1 token chunk lies inside the prompt tail, its exact encoder state
            // was already computed during prefill_multi_resolution — advance cursor without blind guessing!
            if (in_initial_partial_meta && (meta_token_cursor + lv.chunk_size <= rem_tokens)) {
                for (uint32_t j = 0; j < lv.chunk_size; ++j) {
                    uint32_t tok = prompt[full_metas * B + meta_token_cursor++];
                    current_meta_tokens.push_back(tok);
                }
                return;
            }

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
                                  effective_rope_theta(0),
                                  1.0f, // Local bounded window never needs global position scaling
                                  &dec_rope_tables_[0],
                                  dw.layers,
                                  dw.norm,
                                  local_kv,
                                  prefix_out.data());

            std::vector<float> last_hidden(
                prefix_out.data() + static_cast<size_t>(lv.converter_tokens - 1) * d_target,
                prefix_out.data() + static_cast<size_t>(lv.converter_tokens) * d_target);
            static thread_local std::vector<float> logits;
            if (logits.size() < cfg_.vocab_size) logits.resize(cfg_.vocab_size);
            std::vector<float> tok_emb(d_target);

            for (uint32_t j = 0; j < lv.chunk_size; ++j) {
                uint32_t chosen_token = 0;
                bool is_teacher_forced = in_initial_partial_meta && (meta_token_cursor < rem_tokens);

                if (is_teacher_forced) {
                    chosen_token = prompt[full_metas * B + meta_token_cursor];
                    ++meta_token_cursor;
                } else if (!stop_triggered && generated_count < params.max_tokens + extra_token_allowance) {
                    ++meta_token_cursor;
                    if (params.live_control && params.live_control->has_pending()) {
                        std::vector<InterjectionItem> items;
                        params.live_control->drain(items);
                        for (const auto& it : items) {
                            if (think_closed && !it.allow_outside_think) continue;
                            std::string f = it.raw ? it.text : ("\n[User note: " + it.text + "]\n");
                            if (it.close_think) f += "\n</think>\n\n";
                            auto toks = tokenize(f, false);
                            for (uint32_t t : toks) forced_wrapup_tokens.push_back(t);
                            extra_token_allowance += toks.size();
                            params.live_control->applied_count.fetch_add(1u, std::memory_order_release);
                            params.live_control->spliced_tokens.fetch_add(toks.size(), std::memory_order_release);
                            result.stats.interjections_applied += 1;
                            result.stats.interjected_tokens += toks.size();
                            if (it.close_think) {
                                in_think = false;
                                think_closed = true;
                                params.live_control->in_think.store(false, std::memory_order_release);
                                params.live_control->think_closed.store(true, std::memory_order_release);
                            }
                        }
                    }
                    bool is_forced_wrapup = false;
                    have_soft_emb = false;
                    if (!forced_wrapup_tokens.empty()) {
                        chosen_token = forced_wrapup_tokens.front();
                        forced_wrapup_tokens.pop_front();
                        is_forced_wrapup = true;
                    } else {
                        linear_forward(last_hidden.data(), 1, d_target, lm_head_, nullptr, logits.data());
                        if (tokenizer().pad_id() < cfg_.vocab_size) logits[tokenizer().pad_id()] = -1e9f;
                        if (grounding_tracker.enabled() && grounding_tracker.is_constraining()) {
                            float best_logit = -1e8f;
                            uint32_t top_t = 0;
                            bool have_top = false;
                            for (uint32_t t = 0; t < cfg_.vocab_size; ++t) {
                                if (logits[t] > best_logit) {
                                    best_logit = logits[t];
                                    top_t = t;
                                    have_top = true;
                                }
                            }
                            const bool top_eog = have_top && (top_t == tokenizer().eos_id() ||
                                                              top_t == tokenizer().im_end_id() ||
                                                              top_t == tokenizer().pad_id());
                            const std::string top_pc = have_top ? tokenizer().decode_token(top_t, true) : std::string();
                            const bool want_close = !have_top || grounding_tracker.should_allow_close(top_pc, top_eog);
                            std::vector<uint8_t> keep(cfg_.vocab_size, 0);
                            auto run_filter = [&](bool allow_close) -> size_t {
                                bool valid_first[256];
                                grounding_tracker.compute_valid_first_bytes(valid_first, allow_close);
                                keep.assign(cfg_.vocab_size, 0);
                                size_t cnt = 0;
                                for (uint32_t t = 0; t < cfg_.vocab_size; ++t) {
                                    if (logits[t] <= -1e8f || t == tokenizer().eos_id() ||
                                        t == tokenizer().im_end_id() || t == tokenizer().pad_id()) {
                                        continue;
                                    }
                                    const std::string pc = tokenizer().decode_token(t, true);
                                    if (pc.empty() || !valid_first[static_cast<uint8_t>(pc[0])]) continue;
                                    if (grounding_tracker.can_accept_piece(pc, false, allow_close)) {
                                        keep[t] = 1;
                                        ++cnt;
                                    }
                                }
                                return cnt;
                            };
                            size_t survivors = run_filter(want_close);
                            if (survivors == 0 && !want_close) {
                                survivors = run_filter(true);
                            }
                            if (survivors == 0) {
                                grounding_tracker.drop_constraint();
                            } else {
                                for (uint32_t t = 0; t < cfg_.vocab_size; ++t) {
                                    if (!keep[t]) logits[t] = -1e9f;
                                }
                                grounding_tracker.note_masked_step();
                            }
                        }
                        chosen_token = sample_logits(logits.data(), cfg_.vocab_size, params, rng);
                        if (params.enable_soft_thinking && in_think && !think_closed && !soft_converged &&
                            forced_wrapup_tokens.empty() &&
                            chosen_token != tokenizer().eos_id() && chosen_token != tokenizer().im_end_id()) {
                            const uint32_t k_take = std::min<uint32_t>(
                                std::clamp<uint32_t>(params.soft_thinking_max_topk, 1u, 32u), cfg_.vocab_size);
                            std::vector<std::pair<float, uint32_t>> topk;
                            topk.reserve(cfg_.vocab_size);
                            for (uint32_t v = 0; v < cfg_.vocab_size; ++v) {
                                if (std::isfinite(logits[v]) && logits[v] > -1e8f) topk.emplace_back(logits[v], v);
                            }
                            if (!topk.empty()) {
                                const size_t ek = std::min<size_t>(k_take, topk.size());
                                std::partial_sort(topk.begin(), topk.begin() + static_cast<ptrdiff_t>(ek), topk.end(),
                                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                                const float temp = std::max(0.05f, params.temperature > 0.0f ? params.temperature : params.soft_thinking_temperature);
                                const float ml = topk[0].first;
                                std::vector<double> ws(ek, 0.0);
                                double wsum = 0.0;
                                for (size_t i = 0; i < ek; ++i) {
                                    ws[i] = std::exp(static_cast<double>((topk[i].first - ml) / temp));
                                    wsum += ws[i];
                                }
                                if (wsum > 0.0) {
                                    double H = 0.0;
                                    soft_emb.assign(d_target, 0.0f);
                                    std::vector<float> row(d_target);
                                    for (size_t i = 0; i < ek; ++i) {
                                        const double pi = ws[i] / wsum;
                                        if (pi > 1e-12) H -= pi * std::log(pi);
                                        decode_weight_row(dw.token_embed, topk[i].second, row.data());
                                        for (uint32_t d = 0; d < d_target; ++d) {
                                            soft_emb[d] += static_cast<float>(pi) * row[d];
                                        }
                                    }
                                    soft_entropy_accum += H;
                                    ++soft_steps;
                                    if (soft_steps >= 4 && H <= static_cast<double>(params.soft_thinking_entropy_threshold)) {
                                        if (++soft_low_entropy_streak >= params.soft_thinking_cold_stop_patience &&
                                            params.soft_thinking_cold_stop_patience > 0) {
                                            soft_converged = true;
                                            result.stats.soft_thinking_converged = true;
                                        }
                                    } else {
                                        soft_low_entropy_streak = 0;
                                    }
                                    if (!soft_converged) have_soft_emb = true;
                                }
                            }
                        }
                    }

                    ++decoded_count;
                    if (!is_forced_wrapup && (chosen_token == tokenizer().eos_id() || chosen_token == tokenizer().im_end_id())) {
                        stop_triggered = true;
                        result.finish_reason = "stop";
                    } else {
                        std::string piece = tokenizer().decode_token(chosen_token, true);
                        if (grounding_tracker.enabled()) grounding_tracker.accept_piece(piece);
                        result.token_ids.push_back(chosen_token);
                        result.text += piece;
                        ++generated_count;

                        if (!is_forced_wrapup && !think_closed && !budget_wrapup_injected) {
                            if (!saw_think_open) {
                                size_t open_pos = result.text.find("<think>");
                                if (open_pos != std::string::npos) {
                                    saw_think_open = true;
                                    in_think = true;
                                    think_open_end_offset = open_pos + 7;
                                    if (params.live_control) params.live_control->in_think.store(true, std::memory_order_release);
                                }
                            }
                            if (in_think) {
                                size_t close_pos = result.text.find("</think>", think_open_end_offset);
                                if (close_pos != std::string::npos) {
                                    in_think = false;
                                    think_closed = true;
                                    if (params.live_control) {
                                        params.live_control->in_think.store(false, std::memory_order_release);
                                        params.live_control->think_closed.store(true, std::memory_order_release);
                                    }
                                } else if (result.text.size() > think_open_end_offset || params.prompt_opens_think) {
                                    ++thinking_tokens;
                                    ++result.stats.thinking_tokens;
                                }
                            }
                        }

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

                        if (!stop_triggered && !is_forced_wrapup && in_think &&
                            !budget_wrapup_injected && !wrapup_tokens_pretokenized.empty()) {
                            bool hit_budget =
                                (params.reasoning_budget_tokens >= 0 &&
                                 thinking_tokens >= static_cast<size_t>(params.reasoning_budget_tokens));
                            size_t wrap_len = wrapup_tokens_pretokenized.size();
                            size_t desired_room = 0;
                            if (params.answer_room_tokens > 0) {
                                desired_room = params.answer_room_tokens;
                            } else if (params.enable_answer_room && params.max_tokens >= 16) {
                                desired_room = std::max<size_t>(4u, params.max_tokens / 4u);
                            }
                            size_t effective_reserve = (desired_room > 0) ? (wrap_len + desired_room) : 0;
                            bool hit_answer_room =
                                (effective_reserve > 0 &&
                                 params.max_tokens > effective_reserve &&
                                 generated_count + effective_reserve >= params.max_tokens);
                            if (hit_budget || hit_answer_room) {
                                budget_wrapup_injected = true;
                                in_think = false;
                                think_closed = true;
                                if (params.live_control) {
                                    params.live_control->in_think.store(false, std::memory_order_release);
                                    params.live_control->think_closed.store(true, std::memory_order_release);
                                }
                                result.stats.thinking_budget_forced_close = true;
                                for (uint32_t wt : wrapup_tokens_pretokenized) {
                                    forced_wrapup_tokens.push_back(wt);
                                }
                            }
                        }

                        if (generated_count >= params.max_tokens + extra_token_allowance && !stop_triggered) {
                            stop_triggered = true;
                            result.finish_reason = "length";
                        }
                    }
                } else {
                    ++meta_token_cursor;
                    chosen_token = tokenizer().pad_id();
                }

                current_meta_tokens.push_back(chosen_token);
                if (recon_out != nullptr) {
                    std::memcpy(recon_out + j * d_target, last_hidden.data(), d_target * sizeof(float));
                }

                if (j + 1 < lv.chunk_size && (!stop_triggered || (in_initial_partial_meta && meta_token_cursor < rem_tokens))) {
                    if (have_soft_emb && !is_teacher_forced) {
                        std::memcpy(tok_emb.data(), soft_emb.data(), d_target * sizeof(float));
                    } else {
                        uint32_t safe_id = chosen_token < cfg_.vocab_size ? chosen_token : 0;
                        decode_weight_row(dw.token_embed, safe_id, tok_emb.data());
                    }
                    run_transformer_stack(tok_emb.data(),
                                          1,
                                          d_target,
                                          lv.d_ff,
                                          lv.n_heads,
                                          lv.n_kv_heads,
                                          dec_head_dim,
                                          effective_rope_theta(0),
                                          1.0f,
                                          &dec_rope_tables_[0],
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

        // Higher-level continuous latent decoder G^{(l)} (level_idx >= 1, i.e., l >= 2)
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
                              effective_rope_theta(level_idx),
                              1.0f,
                              &dec_rope_tables_[level_idx],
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

        const size_t child_idx = level_idx - 1;
        const size_t avail_true_child_chunks =
            in_initial_partial_meta ? (tail_chunks[child_idx].size() / d_target) : 0;

        std::vector<float> lower_latents(static_cast<size_t>(lv.chunk_size) * d_target);
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            float* out_j = lower_latents.data() + static_cast<size_t>(j) * d_target;

            // If child chunk j was completely inside the prompt tail, teacher-force the local latent
            // stream with the TRUE bottom-up encoder state X^{(l-1)} instead of a blind prediction!
            bool has_true_encoder_latent =
                in_initial_partial_meta && (tail_consumed[child_idx] < avail_true_child_chunks);

            const float* q_in = (j == 0) ? step_query.data()
                                         : (lower_latents.data() + static_cast<size_t>(j - 1) * d_target);
            if (j == 0 && dw.step_seed == nullptr) {
                std::memcpy(out_j, step_query.data(), d_target * sizeof(float));
            } else {
                run_transformer_stack(q_in,
                                      1,
                                      d_target,
                                      lv.d_ff,
                                      lv.n_heads,
                                      lv.n_kv_heads,
                                      dec_head_dim,
                                      effective_rope_theta(level_idx),
                                      1.0f,
                                      &dec_rope_tables_[level_idx],
                                      dw.layers,
                                      dw.norm,
                                      local_kv,
                                      out_j);
            }

            if (has_true_encoder_latent) {
                const float* true_vec = tail_chunks[child_idx].data() + tail_consumed[child_idx] * d_target;
                std::memcpy(out_j, true_vec, d_target * sizeof(float));
                ++tail_consumed[child_idx];
            }
        }

        if (recon_out != nullptr) {
            std::memcpy(recon_out, lower_latents.data(), lower_latents.size() * sizeof(float));
        }

        size_t cur_local = 0;
        for (const auto& dc : dec_caches) cur_local += dc.memory_bytes();
        peak_local_kv_bytes = std::max(peak_local_kv_bytes, cur_local);

        // Descend into child level with STRICT causal shift:
        // Child sub-chunk j uses `prev_latents[child_idx]` (which holds X_{g'-1}), and AFTER decoding
        // sub-chunk j, `prev_latents[child_idx]` advances to `lower_latents[j]` (which holds X_{g'} or \widehat{X}_{g'})!
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            if (stop_triggered && !(in_initial_partial_meta && meta_token_cursor < rem_tokens)) break;
            decode_level_chunk(child_idx, nullptr);
            const float* finished_chunk_latent = lower_latents.data() + static_cast<size_t>(j) * d_target;
            prev_latents[child_idx].assign(finished_chunk_latent, finished_chunk_latent + d_target);
        }
    };

    const uint32_t top_d = cfg_.levels[L - 1].d_model;
    const uint32_t bottleneck_d = (L >= 2) ? cfg_.levels[L - 2].d_model : cfg_.levels[0].d_model;
    std::vector<float> bottleneck_recon(static_cast<size_t>(cfg_.levels[L - 1].chunk_size) * bottleneck_d);

    while (!stop_triggered && generated_count < params.max_tokens + extra_token_allowance) {
        current_meta_tokens.clear();
        meta_token_cursor = 0;
        decode_level_chunk(L - 1, bottleneck_recon.data());
        in_initial_partial_meta = false;

        if (stop_triggered || generated_count >= params.max_tokens + extra_token_allowance) {
            break;
        }

        if (params.mode == InferenceMode::RecGen && L >= 2) {
            std::vector<float> a_hat(top_d);
            apply_chunker(L - 1, bottleneck_recon.data(), 1, a_hat.data());
            const auto& top_lv = cfg_.levels[L - 1];
            const auto& top_ew = encoders_[L - 1];
            enc_rope_tables_[L - 1].ensure(enc_caches[L - 1].length + 1);
            run_transformer_stack(a_hat.data(),
                                  1,
                                  top_lv.d_model,
                                  top_lv.d_ff,
                                  top_lv.n_heads,
                                  top_lv.n_kv_heads,
                                  top_lv.head_dim,
                                  effective_rope_theta(L - 1),
                                  effective_rope_scale(L - 1),
                                  &enc_rope_tables_[L - 1],
                                  top_ew.layers,
                                  top_ew.norm,
                                  enc_caches[L - 1],
                                  prev_latents[L - 1].data());
        } else {
            while (current_meta_tokens.size() < B) {
                current_meta_tokens.push_back(tokenizer().pad_id());
            }
            // Note: if this was the partial initial meta-context in HierGen, enc_caches[0..L-2] already
            // encoded the completed tail sub-chunks; rebuild clean bottom-up step on remaining chunks:
            if (enc_caches[0].length * cfg_.levels[0].chunk_size > full_metas * B &&
                enc_caches[L - 1].length == full_metas) {
                // Realign lower encoder caches to meta boundary before encoding full meta-context
                for (size_t idx = 0; idx + 1 < L; ++idx) {
                    size_t stride = cfg_.cumulative_chunk_size(idx + 1);
                    size_t target_len = (full_metas * B) / stride;
                    size_t kv_row = static_cast<size_t>(cfg_.levels[idx].n_kv_heads) * cfg_.levels[idx].head_dim;
                    enc_caches[idx].length = target_len;
                    for (auto& k : enc_caches[idx].keys) k.resize(target_len * kv_row);
                    for (auto& v : enc_caches[idx].values) v.resize(target_len * kv_row);
                }
            }
            encode_meta_contexts(current_meta_tokens.data(), 1, enc_caches, prev_latents);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    result.stats.decode_ms =
        (decoded_count > 0)
            ? std::chrono::duration<double, std::milli>(t_end - t_after_prefill).count()
            : 0.0;
    result.stats.completion_tokens = result.token_ids.size();
    result.stats.decode_tokens = decoded_count;
    result.stats.has_decode_tokens = true;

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

    if (params.live_control) {
        params.live_control->active.store(false, std::memory_order_release);
    }
    if (soft_steps > 0) {
        result.stats.soft_thinking_steps = soft_steps;
        result.stats.soft_thinking_mean_entropy = soft_entropy_accum / static_cast<double>(soft_steps);
    }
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

    std::vector<std::vector<float>> prev_latents;
    std::vector<std::vector<float>> tail_chunks;
    prefill_multi_resolution(aligned_prompt, enc_caches, prev_latents, tail_chunks);

    if (mode == InferenceMode::RecGen) {
        for (size_t idx = 0; idx + 1 < L; ++idx) enc_caches[idx].clear();
    }

    std::vector<std::vector<float>> traced;
    traced.push_back(prev_latents[L - 1]);

    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.top_k = 1;
    sp.seed = seed;
    std::mt19937_64 rng(seed);

    uint32_t top_d = cfg_.levels[L - 1].d_model;
    uint32_t bottleneck_d = (L >= 2) ? cfg_.levels[L - 2].d_model : cfg_.levels[0].d_model;
    std::vector<float> bottleneck_recon(static_cast<size_t>(cfg_.levels[L - 1].chunk_size) * bottleneck_d);
    std::vector<uint32_t> meta_tokens;

    std::function<void(size_t, float*)> decode_step;
    decode_step = [&](size_t level_idx, float* recon_out) {
        const auto& lv = cfg_.levels[level_idx];
        const auto& dw = decoders_[level_idx];
        uint32_t d_target = (level_idx == 0) ? lv.d_model : cfg_.levels[level_idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;

        std::vector<float> u_prefix(static_cast<size_t>(lv.converter_tokens) * d_target);
        linear_forward(prev_latents[level_idx].data(), 1, lv.d_model, dw.converter, dw.converter_bias, u_prefix.data());

        KVCache& local_kv = dec_caches[level_idx];
        local_kv.clear();
        std::vector<float> prefix_out(u_prefix.size());
        run_transformer_stack(u_prefix.data(), lv.converter_tokens, d_target, lv.d_ff,
                              lv.n_heads, lv.n_kv_heads, dec_head_dim,
                              effective_rope_theta(level_idx), 1.0f, &dec_rope_tables_[level_idx],
                              dw.layers, dw.norm, local_kv, prefix_out.data());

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
                                          dec_head_dim, effective_rope_theta(0), 1.0f, &dec_rope_tables_[0],
                                          dw.layers, dw.norm, local_kv, last_h.data());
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
                                  dec_head_dim, effective_rope_theta(level_idx), 1.0f, &dec_rope_tables_[level_idx],
                                  dw.layers, dw.norm, local_kv, lower.data() + j * d_target);
        }
        if (recon_out) std::memcpy(recon_out, lower.data(), lower.size() * sizeof(float));
        const size_t child_idx = level_idx - 1;
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            decode_step(child_idx, nullptr);
            prev_latents[child_idx].assign(lower.data() + j * d_target, lower.data() + (j + 1) * d_target);
        }
    };

    for (size_t step = 0; step < num_meta_steps; ++step) {
        meta_tokens.clear();
        decode_step(L - 1, bottleneck_recon.data());

        if (mode == InferenceMode::RecGen && L >= 2) {
            std::vector<float> a_hat(top_d);
            apply_chunker(L - 1, bottleneck_recon.data(), 1, a_hat.data());
            const auto& top_lv = cfg_.levels[L - 1];
            const auto& top_ew = encoders_[L - 1];
            enc_rope_tables_[L - 1].ensure(enc_caches[L - 1].length + 1);
            run_transformer_stack(a_hat.data(), 1, top_lv.d_model, top_lv.d_ff,
                                  top_lv.n_heads, top_lv.n_kv_heads, top_lv.head_dim,
                                  effective_rope_theta(L - 1), effective_rope_scale(L - 1), &enc_rope_tables_[L - 1],
                                  top_ew.layers, top_ew.norm, enc_caches[L - 1], prev_latents[L - 1].data());
        } else {
            encode_meta_contexts(meta_tokens.data(), 1, enc_caches, prev_latents);
        }
        traced.push_back(prev_latents[L - 1]);
    }

    return traced;
}

bool PhotonEngine::eval_next_logits(const std::vector<uint32_t>& context_tokens,
                                    std::vector<float>& logits_out,
                                    double* step_ms_out,
                                    size_t* cached_tokens_out,
                                    const std::atomic<bool>* cancel_flag) const {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<uint32_t> prompt = context_tokens;
    if (prompt.empty()) {
        prompt.push_back(tokenizer().bos_id());
    }

    const size_t L = cfg_.levels.size();
    const size_t B = cfg_.meta_context_size();

    std::vector<KVCache> enc_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        enc_caches[idx].init(lv.n_enc_layers, lv.n_kv_heads, lv.head_dim);
    }

    std::vector<KVCache> dec_caches(L);
    for (size_t idx = 0; idx < L; ++idx) {
        const auto& lv = cfg_.levels[idx];
        uint32_t d_target = (idx == 0) ? lv.d_model : cfg_.levels[idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;
        dec_caches[idx].init(lv.n_dec_layers, lv.n_kv_heads, dec_head_dim, lv.converter_tokens + lv.chunk_size);
    }

    std::vector<std::vector<float>> prev_latents;
    std::vector<std::vector<float>> tail_chunks;
    prefill_multi_resolution(prompt, enc_caches, prev_latents, tail_chunks);

    const size_t full_metas = prompt.size() / B;
    const size_t rem_tokens = prompt.size() % B;
    const bool in_initial_partial_meta = (rem_tokens > 0);
    size_t meta_token_cursor = 0;
    std::vector<size_t> tail_consumed(L, 0);
    bool got_logits = false;
    logits_out.assign(cfg_.vocab_size, 0.0f);

    std::function<void(size_t)> descend;
    descend = [&](size_t level_idx) {
        if (got_logits) return;
        const auto& lv = cfg_.levels[level_idx];
        const auto& dw = decoders_[level_idx];
        uint32_t d_target = (level_idx == 0) ? lv.d_model : cfg_.levels[level_idx - 1].d_model;
        uint32_t dec_head_dim = d_target / lv.n_heads;

        std::vector<float> u_prefix(static_cast<size_t>(lv.converter_tokens) * d_target);
        linear_forward(prev_latents[level_idx].data(), 1, lv.d_model, dw.converter, dw.converter_bias, u_prefix.data());

        if (level_idx == 0) {
            if (in_initial_partial_meta && (meta_token_cursor + lv.chunk_size <= rem_tokens)) {
                meta_token_cursor += lv.chunk_size;
                return;
            }
            KVCache& local_kv = dec_caches[0];
            local_kv.clear();
            std::vector<float> prefix_out(u_prefix.size());
            run_transformer_stack(u_prefix.data(), lv.converter_tokens, d_target, lv.d_ff,
                                  lv.n_heads, lv.n_kv_heads, dec_head_dim,
                                  effective_rope_theta(0), 1.0f, &dec_rope_tables_[0],
                                  dw.layers, dw.norm, local_kv, prefix_out.data());
            std::vector<float> last_hidden(
                prefix_out.data() + static_cast<size_t>(lv.converter_tokens - 1) * d_target,
                prefix_out.data() + static_cast<size_t>(lv.converter_tokens) * d_target);
            std::vector<float> tok_emb(d_target);

            for (uint32_t j = 0; j < lv.chunk_size; ++j) {
                if (in_initial_partial_meta && meta_token_cursor < rem_tokens) {
                    const uint32_t tok = prompt[full_metas * B + meta_token_cursor];
                    ++meta_token_cursor;
                    if (j + 1 < lv.chunk_size) {
                        const uint32_t safe_id = tok < cfg_.vocab_size ? tok : 0;
                        decode_weight_row(dw.token_embed, safe_id, tok_emb.data());
                        run_transformer_stack(tok_emb.data(), 1, d_target, lv.d_ff,
                                              lv.n_heads, lv.n_kv_heads, dec_head_dim,
                                              effective_rope_theta(0), 1.0f, &dec_rope_tables_[0],
                                              dw.layers, dw.norm, local_kv, last_hidden.data());
                    }
                } else {
                    linear_forward(last_hidden.data(), 1, d_target, lm_head_, nullptr, logits_out.data());
                    if (tokenizer().pad_id() < cfg_.vocab_size) {
                        logits_out[tokenizer().pad_id()] = -1e9f;
                    }
                    got_logits = true;
                    return;
                }
            }
            return;
        }

        KVCache& local_kv = dec_caches[level_idx];
        local_kv.clear();
        std::vector<float> prefix_out(u_prefix.size());
        run_transformer_stack(u_prefix.data(), lv.converter_tokens, d_target, lv.d_ff,
                              lv.n_heads, lv.n_kv_heads, dec_head_dim,
                              effective_rope_theta(level_idx), 1.0f, &dec_rope_tables_[level_idx],
                              dw.layers, dw.norm, local_kv, prefix_out.data());

        std::vector<float> step_query(d_target, 0.0f);
        if (dw.step_seed != nullptr) {
            std::memcpy(step_query.data(), dw.step_seed, d_target * sizeof(float));
        } else {
            std::memcpy(step_query.data(),
                        prefix_out.data() + static_cast<size_t>(lv.converter_tokens - 1) * d_target,
                        d_target * sizeof(float));
        }

        const size_t child_idx = level_idx - 1;
        const size_t avail_true_child_chunks =
            in_initial_partial_meta ? (tail_chunks[child_idx].size() / d_target) : 0;

        std::vector<float> lower_latents(static_cast<size_t>(lv.chunk_size) * d_target);
        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            float* out_j = lower_latents.data() + static_cast<size_t>(j) * d_target;
            bool has_true_encoder_latent =
                in_initial_partial_meta && (tail_consumed[child_idx] < avail_true_child_chunks);
            const float* q_in = (j == 0) ? step_query.data()
                                         : (lower_latents.data() + static_cast<size_t>(j - 1) * d_target);
            if (j == 0 && dw.step_seed == nullptr) {
                std::memcpy(out_j, step_query.data(), d_target * sizeof(float));
            } else {
                run_transformer_stack(q_in, 1, d_target, lv.d_ff,
                                      lv.n_heads, lv.n_kv_heads, dec_head_dim,
                                      effective_rope_theta(level_idx), 1.0f, &dec_rope_tables_[level_idx],
                                      dw.layers, dw.norm, local_kv, out_j);
            }
            if (has_true_encoder_latent) {
                const float* true_vec = tail_chunks[child_idx].data() + tail_consumed[child_idx] * d_target;
                std::memcpy(out_j, true_vec, d_target * sizeof(float));
                ++tail_consumed[child_idx];
            }
        }

        for (uint32_t j = 0; j < lv.chunk_size; ++j) {
            if (got_logits) return;
            descend(child_idx);
            const float* finished = lower_latents.data() + static_cast<size_t>(j) * d_target;
            prev_latents[child_idx].assign(finished, finished + d_target);
        }
    };

    descend(L - 1);

    const auto t1 = std::chrono::steady_clock::now();
    if (step_ms_out) {
        *step_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    if (cached_tokens_out) {
        *cached_tokens_out = 0;
    }
    return got_logits;
}

} // namespace phollama
