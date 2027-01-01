#include "phollama/fusion.hpp"
#include "phollama/llama_engine.hpp"
#include "phollama/model_chat_profile.hpp"
#include "phollama/safetensors_gguf.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "llama.h"
#endif

namespace phollama {

namespace {

constexpr float kMinLogit = -1e6f;
constexpr float kMaxLogit = 1e6f;
constexpr float kTailMaskLogit = -1e9f;
constexpr double kSlerpNormEps = 1e-12;
constexpr double kSlerpDotLerpThresh = 0.9995;

std::string ascii_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline float clamp_logit_finite(float x) {
    if (!std::isfinite(x)) {
        return (x > 0.0f) ? kMaxLogit : kMinLogit;
    }
    if (x < kMinLogit) return kMinLogit;
    if (x > kMaxLogit) return kMaxLogit;
    return x;
}

size_t utf8_safe_prefix_len(std::string_view s, size_t max_len) {
    const size_t limit = std::min(max_len, s.size());
    if (limit == 0) return 0;
    size_t pos = limit;
    size_t back = 0;
    while (pos > 0 && back < 4) {
        --pos;
        ++back;
        const uint8_t b = static_cast<uint8_t>(s[pos]);
        if ((b & 0xC0) != 0x80) {
            size_t need = 1;
            if (b < 0x80) need = 1;
            else if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            else return pos;
            return (pos + need <= limit) ? limit : pos;
        }
    }
    return pos;
}

// Holds back incomplete trailing multi-byte UTF-8 sequences across streaming chunks.
struct Utf8StreamBuffer {
    std::string buf;

    std::string feed(std::string_view piece) {
        if (piece.empty()) return "";
        buf.append(piece.data(), piece.size());
        const size_t complete = utf8_safe_prefix_len(buf, buf.size());
        if (complete == 0) return "";
        std::string out(buf.data(), complete);
        buf.erase(0, complete);
        return out;
    }

    void clear() {
        buf.clear();
    }
};

std::string utf8_safe_tail(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return std::string(s);
    if (max_bytes == 0) return "";
    size_t start = s.size() - max_bytes;
    while (start < s.size() && (static_cast<uint8_t>(s[start]) & 0xC0) == 0x80) {
        ++start;
    }
    return std::string(s.substr(start));
}

std::string strip_think_tags(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        if (raw.compare(i, 7, "<think>") == 0) {
            i += 7;
            continue;
        }
        if (raw.compare(i, 8, "</think>") == 0) {
            i += 8;
            continue;
        }
        out.push_back(raw[i]);
        ++i;
    }
    return out;
}

bool has_unclosed_think_tag(std::string_view prompt) {
    const size_t last_open = prompt.rfind("<think>");
    if (last_open == std::string_view::npos) return false;
    const size_t last_close = prompt.rfind("</think>");
    return (last_close == std::string_view::npos || last_open > last_close);
}

bool is_harmony_assistant_prompt(std::string_view prompt) {
    constexpr std::string_view kTail = "<|start|>assistant";
    return prompt.size() >= kTail.size() &&
           prompt.compare(prompt.size() - kTail.size(), kTail.size(), kTail) == 0 &&
           prompt.find("# Valid channels:") != std::string_view::npos;
}

std::string trim_leading_newlines(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == '\n' || s[i] == '\r')) ++i;
    return std::string(s.substr(i));
}

void merge_stop_sequences(std::vector<std::string>& dst, const std::vector<std::string>& extra) {
    for (const auto& s : extra) {
        if (!s.empty() && std::find(dst.begin(), dst.end(), s) == dst.end()) {
            dst.push_back(s);
        }
    }
}

// Stateful streaming stripper so <think> / </think> split across token pieces can never leak.
struct ThinkTagStripFilter {
    std::string buf;

    std::string feed(std::string_view piece) {
        if (piece.empty()) return "";
        buf.append(piece.data(), piece.size());
        buf = strip_think_tags(buf);
        // Hold back up to 7 bytes ("</think>" is 8 bytes) in case a tag is split across pieces.
        constexpr size_t kHold = 7;
        if (buf.size() <= kHold) return "";
        const size_t emit_len = utf8_safe_prefix_len(buf, buf.size() - kHold);
        if (emit_len == 0) return "";
        std::string out(buf.data(), emit_len);
        buf.erase(0, emit_len);
        return out;
    }

    std::string flush() {
        if (buf.empty()) return "";
        std::string out = strip_think_tags(buf);
        buf.clear();
        const size_t safe = utf8_safe_prefix_len(out, out.size());
        out.resize(safe);
        return out;
    }
};

// Filters a stray leading <think>...</think> block if a Stage-2 writer ignores suppression.
struct StrayThinkStreamFilter {
    enum class State { Decide, InThink, Pass };
    State state = State::Decide;
    std::string buf;
    ThinkTagStripFilter pass_filter;

    std::string feed(std::string_view piece) {
        std::string out;
        if (piece.empty()) return out;
        if (state == State::Pass) {
            return pass_filter.feed(piece);
        }
        buf.append(piece.data(), piece.size());
        if (state == State::Decide) {
            constexpr std::string_view kOpen = "<think>";
            // Skip leading whitespace before deciding
            size_t first_non_ws = 0;
            while (first_non_ws < buf.size() &&
                   (buf[first_non_ws] == ' ' || buf[first_non_ws] == '\t' ||
                    buf[first_non_ws] == '\n' || buf[first_non_ws] == '\r')) {
                ++first_non_ws;
            }
            if (first_non_ws == buf.size()) return "";
            std::string_view tail(buf.data() + first_non_ws, buf.size() - first_non_ws);
            if (tail.size() < kOpen.size()) {
                if (kOpen.compare(0, tail.size(), tail) == 0) {
                    return "";
                }
                state = State::Pass;
                out = pass_filter.feed(buf);
                buf.clear();
                return out;
            }
            if (tail.compare(0, kOpen.size(), kOpen) == 0) {
                state = State::InThink;
                buf.erase(0, first_non_ws + kOpen.size());
            } else {
                state = State::Pass;
                out = pass_filter.feed(buf);
                buf.clear();
                return out;
            }
        }
        if (state == State::InThink) {
            const size_t close_pos = buf.find("</think>");
            if (close_pos != std::string::npos) {
                std::string after = trim_leading_newlines(
                    std::string_view(buf).substr(close_pos + 8));
                buf.clear();
                state = State::Pass;
                if (!after.empty()) {
                    out = pass_filter.feed(after);
                }
            }
        }
        return out;
    }

    std::string flush() {
        std::string out;
        if (state == State::Decide && !buf.empty()) {
            out = pass_filter.feed(buf);
            buf.clear();
            state = State::Pass;
        } else {
            buf.clear();
        }
        out += pass_filter.flush();
        return out;
    }
};

struct SamplingCandidate {
    uint32_t id = 0;
    float logit = 0.0f;
};

uint32_t sample_fused_logits(std::vector<float>& logits,
                             const std::vector<uint32_t>& generated_history,
                             const SamplingParams& params,
                             bool suppress_think_open,
                             uint32_t think_open_tid,
                             bool has_think_open_tid,
                             std::mt19937_64& rng) {
    const size_t n_vocab = logits.size();
    if (n_vocab == 0) return 0;

    if (suppress_think_open && has_think_open_tid && think_open_tid < n_vocab) {
        logits[think_open_tid] = kTailMaskLogit;
    }

    // Repetition / frequency / presence penalties on generated tokens (last 64 window)
    if (params.repeat_penalty != 1.0f || params.frequency_penalty != 0.0f || params.presence_penalty != 0.0f) {
        const size_t win = std::min<size_t>(64, generated_history.size());
        const size_t start = generated_history.size() - win;
        std::vector<std::pair<uint32_t, uint32_t>> counts;
        counts.reserve(win);
        for (size_t i = start; i < generated_history.size(); ++i) {
            const uint32_t tid = generated_history[i];
            if (tid >= n_vocab) continue;
            bool found = false;
            for (auto& kv : counts) {
                if (kv.first == tid) {
                    ++kv.second;
                    found = true;
                    break;
                }
            }
            if (!found) counts.emplace_back(tid, 1u);
        }
        for (const auto& [tid, cnt] : counts) {
            float& l = logits[tid];
            if (l <= kTailMaskLogit * 0.5f) continue;
            if (params.repeat_penalty != 1.0f && params.repeat_penalty > 0.0f) {
                l = (l <= 0.0f) ? (l * params.repeat_penalty) : (l / params.repeat_penalty);
            }
            l -= params.frequency_penalty * static_cast<float>(cnt);
            if (cnt > 0) l -= params.presence_penalty;
        }
    }

    if (params.temperature <= 0.0f || params.top_k == 1) {
        uint32_t best_id = 0;
        float best_val = logits[0];
        for (size_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = static_cast<uint32_t>(i);
            }
        }
        return best_id;
    }

    // Gather finite unmasked candidates
    std::vector<SamplingCandidate> cands;
    cands.reserve(n_vocab);
    float max_l = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v > kTailMaskLogit * 0.5f && std::isfinite(v)) {
            if (v > max_l) max_l = v;
            cands.push_back({static_cast<uint32_t>(i), v});
        }
    }
    if (cands.empty()) return 0;

    // Top-k filtering
    if (params.top_k > 0 && params.top_k < cands.size()) {
        std::partial_sort(cands.begin(), cands.begin() + params.top_k, cands.end(),
                          [](const SamplingCandidate& a, const SamplingCandidate& b) {
                              return a.logit > b.logit;
                          });
        cands.resize(params.top_k);
    } else {
        std::sort(cands.begin(), cands.end(),
                  [](const SamplingCandidate& a, const SamplingCandidate& b) {
                      return a.logit > b.logit;
                  });
    }

    const float inv_t = 1.0f / std::max(params.temperature, 1e-5f);
    double sum = 0.0;
    std::vector<double> probs(cands.size(), 0.0);
    const float top_l = cands[0].logit;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double p = std::exp(static_cast<double>((cands[i].logit - top_l) * inv_t));
        probs[i] = std::isfinite(p) ? p : 0.0;
        sum += probs[i];
    }
    if (sum <= 0.0) return cands[0].id;
    for (double& p : probs) p /= sum;

    // min_p filtering
    if (params.min_p > 0.0f) {
        const double thresh = static_cast<double>(params.min_p) * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thresh) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }

    // top_p filtering
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < probs.size(); ++keep) {
            cum += probs[keep];
            if (cum >= static_cast<double>(params.top_p)) {
                ++keep;
                break;
            }
        }
        keep = std::max<size_t>(1, std::min(keep, probs.size()));
        probs.resize(keep);
        cands.resize(keep);
    }

    double norm = 0.0;
    for (double p : probs) norm += p;
    if (norm <= 0.0) return cands[0].id;
    std::uniform_real_distribution<double> udist(0.0, norm);
    const double r = udist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return cands[i].id;
    }
    return cands.back().id;
}

bool match_stop_suffix(const std::string& text,
                       const std::vector<std::string>& stop_sequences,
                       size_t& matched_len) {
    matched_len = 0;
    for (const auto& s : stop_sequences) {
        if (!s.empty() && text.size() >= s.size() &&
            text.compare(text.size() - s.size(), s.size(), s) == 0) {
            if (s.size() > matched_len) matched_len = s.size();
        }
    }
    return matched_len > 0;
}

size_t partial_stop_holdback_len(const std::string& text,
                                 const std::vector<std::string>& stop_sequences) {
    size_t max_hold = 0;
    for (const auto& s : stop_sequences) {
        if (s.size() <= 1) continue;
        const size_t lim = std::min(text.size(), s.size() - 1);
        for (size_t len = lim; len > max_hold; --len) {
            if (text.compare(text.size() - len, len, s, 0, len) == 0) {
                max_hold = len;
                break;
            }
        }
    }
    return max_hold;
}

std::string build_auto_fusion_alias(const FusionConfig& cfg) {
    if (!cfg.alias.empty()) return cfg.alias;
    std::string mode_s = fusion_mode_name(cfg.mode);
    std::ostringstream oss;
    oss << "fusion:" << mode_s;
    if (cfg.mode == FusionMode::WeightMerge) {
        oss << "(" << cfg.merge_method << ")";
    }
    oss << ":";
    for (size_t i = 0; i < cfg.models.size() && i < 3; ++i) {
        if (i > 0) oss << "+";
        std::string m = cfg.models[i];
        const size_t slash = m.find_last_of("/\\");
        if (slash != std::string::npos) m = m.substr(slash + 1);
        if (m.size() > 18) m.resize(18);
        oss << m;
    }
    if (cfg.models.size() > 3) {
        oss << "+(" << (cfg.models.size() - 3) << ")";
    }
    return oss.str();
}

} // namespace

FusionMode parse_fusion_mode(std::string_view raw) {
    const std::string s = ascii_lower(raw);
    if (s.empty() || s == "none" || s == "off") return FusionMode::None;
    if (s == "weight_merge" || s == "merge" || s == "weight-merge") return FusionMode::WeightMerge;
    if (s == "logit_ensemble" || s == "logits" || s == "logit-ensemble" || s == "ensemble") return FusionMode::LogitEnsemble;
    if (s == "proxy_tuning" || s == "proxy" || s == "proxy-tuning") return FusionMode::ProxyTuning;
    if (s == "moa" || s == "mixture_of_agents" || s == "mixture-of-agents") return FusionMode::MoA;
    if (s == "think_relay" || s == "relay" || s == "think-relay") return FusionMode::ThinkRelay;
    throw std::runtime_error(
        "Unsupported fusion mode '" + std::string(raw) +
        "' (expected none, weight_merge, logit_ensemble, proxy_tuning, moa, or think_relay)");
}

std::string fusion_mode_name(FusionMode mode) {
    switch (mode) {
        case FusionMode::WeightMerge:   return "weight_merge";
        case FusionMode::LogitEnsemble: return "logit_ensemble";
        case FusionMode::ProxyTuning:   return "proxy_tuning";
        case FusionMode::MoA:           return "moa";
        case FusionMode::ThinkRelay:    return "think_relay";
        case FusionMode::None:
        default:                        return "none";
    }
}

FusionConfig parse_fusion_config_json(const JsonValue& obj) {
    if (!obj.is_object()) {
        throw std::runtime_error("Fusion configuration must be a JSON object");
    }
    FusionConfig cfg;
    cfg.mode = parse_fusion_mode(obj.at_or_null("mode").as_string());
    if (cfg.mode == FusionMode::None) {
        throw std::runtime_error("Missing or invalid fusion 'mode'");
    }
    cfg.alias = obj.at_or_null("alias").as_string();
    if (obj.at_or_null("models").is_array()) {
        for (const auto& m : obj.at_or_null("models").as_array()) {
            std::string ms = m.as_string();
            if (!ms.empty()) cfg.models.push_back(std::move(ms));
        }
    }
    if (obj.contains("merge_method")) {
        cfg.merge_method = ascii_lower(obj.at_or_null("merge_method").as_string_or("linear"));
        if (cfg.merge_method != "linear" && cfg.merge_method != "slerp") {
            throw std::runtime_error("Unsupported merge_method '" + cfg.merge_method + "' (expected linear or slerp)");
        }
    }
    if (obj.contains("slerp_t") && obj.at_or_null("slerp_t").is_number()) {
        cfg.slerp_t = static_cast<float>(obj.at_or_null("slerp_t").as_double(0.5));
        cfg.slerp_t_explicit = true;
    }
    if (obj.contains("dense_quant")) cfg.dense_quant = obj.at_or_null("dense_quant").as_string();
    if (obj.contains("moe_quant")) cfg.moe_quant = obj.at_or_null("moe_quant").as_string();
    if (obj.at_or_null("weights").is_array()) {
        for (const auto& w : obj.at_or_null("weights").as_array()) {
            if (!w.is_number()) {
                throw std::runtime_error("Fusion 'weights' elements must be numbers");
            }
            const double wd = w.as_double(0.0);
            if (!std::isfinite(wd)) {
                throw std::runtime_error("Fusion 'weights' must be finite numbers");
            }
            cfg.weights.push_back(static_cast<float>(wd));
        }
    }
    if (obj.contains("proxy_alpha") && obj.at_or_null("proxy_alpha").is_number()) {
        cfg.proxy_alpha = static_cast<float>(obj.at_or_null("proxy_alpha").as_double(1.0));
        if (!std::isfinite(cfg.proxy_alpha)) {
            throw std::runtime_error("Fusion 'proxy_alpha' must be finite");
        }
    }
    if (obj.contains("normalize_logprobs")) {
        cfg.normalize_logprobs = obj.at_or_null("normalize_logprobs").as_bool(true);
    }
    if (obj.contains("aggregator_model")) {
        cfg.aggregator_model = obj.at_or_null("aggregator_model").as_string();
    }
    if (obj.contains("moa_proposer_max_tokens") && obj.at_or_null("moa_proposer_max_tokens").is_number()) {
        int64_t v = obj.at_or_null("moa_proposer_max_tokens").as_int(0);
        if (v > 0) cfg.moa_proposer_max_tokens = static_cast<uint32_t>(v);
    }

    if (cfg.mode == FusionMode::WeightMerge && cfg.models.size() < 2) {
        throw std::runtime_error("weight_merge requires at least 2 models");
    }
    if (cfg.mode == FusionMode::WeightMerge && cfg.merge_method == "slerp" && cfg.models.size() != 2) {
        throw std::runtime_error("SLERP weight_merge requires exactly 2 models");
    }
    if (cfg.mode == FusionMode::LogitEnsemble && cfg.models.size() < 2) {
        throw std::runtime_error("logit_ensemble requires at least 2 models");
    }
    if (cfg.mode == FusionMode::ProxyTuning && cfg.models.size() != 3) {
        throw std::runtime_error("proxy_tuning requires exactly 3 models: [base, expert, anti_expert]");
    }
    if (cfg.mode == FusionMode::ThinkRelay && cfg.models.size() < 2) {
        throw std::runtime_error("think_relay requires 2 models: [reasoner, writer]");
    }
    if (cfg.mode == FusionMode::MoA && cfg.models.empty()) {
        throw std::runtime_error("moa requires at least 1 proposer model");
    }
    return cfg;
}

JsonObject fusion_config_to_json(const FusionConfig& cfg) {
    JsonObject obj;
    obj["mode"] = fusion_mode_name(cfg.mode);
    if (!cfg.alias.empty()) obj["alias"] = cfg.alias;
    JsonArray ms;
    for (const auto& m : cfg.models) ms.emplace_back(m);
    obj["models"] = std::move(ms);
    if (cfg.mode == FusionMode::WeightMerge) {
        obj["merge_method"] = cfg.merge_method;
        if (cfg.merge_method == "slerp") obj["slerp_t"] = static_cast<double>(cfg.slerp_t);
        if (!cfg.dense_quant.empty()) obj["dense_quant"] = cfg.dense_quant;
        if (!cfg.moe_quant.empty()) obj["moe_quant"] = cfg.moe_quant;
    }
    if (!cfg.weights.empty()) {
        JsonArray ws;
        for (float w : cfg.weights) ws.emplace_back(static_cast<double>(w));
        obj["weights"] = std::move(ws);
    }
    if (cfg.mode == FusionMode::ProxyTuning) {
        obj["proxy_alpha"] = static_cast<double>(cfg.proxy_alpha);
    }
    if (cfg.mode == FusionMode::LogitEnsemble || cfg.mode == FusionMode::ProxyTuning) {
        obj["normalize_logprobs"] = cfg.normalize_logprobs;
    }
    if (cfg.mode == FusionMode::MoA) {
        if (!cfg.aggregator_model.empty()) obj["aggregator_model"] = cfg.aggregator_model;
        if (cfg.moa_proposer_max_tokens > 0) {
            obj["moa_proposer_max_tokens"] = static_cast<int64_t>(cfg.moa_proposer_max_tokens);
        }
    }
    return obj;
}

void linear_merge_rows_f32(const float* const* sources,
                           const float* weights,
                           size_t n_sources,
                           size_t n_elements,
                           float* out) {
    if (n_sources == 0 || n_elements == 0 || !sources || !weights || !out) return;
    if (n_sources == 2) {
        const float* a = sources[0];
        const float* b = sources[1];
        const float wa = weights[0];
        const float wb = weights[1];
        for (size_t i = 0; i < n_elements; ++i) {
            out[i] = wa * a[i] + wb * b[i];
        }
        return;
    }
    for (size_t i = 0; i < n_elements; ++i) {
        double acc = 0.0;
        for (size_t k = 0; k < n_sources; ++k) {
            acc += static_cast<double>(weights[k]) * static_cast<double>(sources[k][i]);
        }
        out[i] = static_cast<float>(acc);
    }
}

void slerp_rows_f32(const float* a,
                    const float* b,
                    float t,
                    size_t n_rows,
                    size_t n_cols,
                    float* out) {
    if (n_rows == 0 || n_cols == 0 || !a || !b || !out) return;
    const double td = static_cast<double>(std::clamp(t, 0.0f, 1.0f));
    if (td <= 0.0) {
        std::memcpy(out, a, n_rows * n_cols * sizeof(float));
        return;
    }
    if (td >= 1.0) {
        std::memcpy(out, b, n_rows * n_cols * sizeof(float));
        return;
    }
    const double one_m_t = 1.0 - td;
    for (size_t r = 0; r < n_rows; ++r) {
        const float* u = a + r * n_cols;
        const float* v = b + r * n_cols;
        float* w = out + r * n_cols;

        double sum_u2 = 0.0;
        double sum_v2 = 0.0;
        for (size_t c = 0; c < n_cols; ++c) {
            const double uc = static_cast<double>(u[c]);
            const double vc = static_cast<double>(v[c]);
            sum_u2 += uc * uc;
            sum_v2 += vc * vc;
        }
        const double norm_u = std::sqrt(sum_u2);
        const double norm_v = std::sqrt(sum_v2);
        if (!std::isfinite(norm_u) || !std::isfinite(norm_v) ||
            norm_u < kSlerpNormEps || norm_v < kSlerpNormEps) {
            for (size_t c = 0; c < n_cols; ++c) {
                w[c] = static_cast<float>(one_m_t * u[c] + td * v[c]);
            }
            continue;
        }

        const double inv_nu = 1.0 / norm_u;
        const double inv_nv = 1.0 / norm_v;
        double dot = 0.0;
        for (size_t c = 0; c < n_cols; ++c) {
            dot += (static_cast<double>(u[c]) * inv_nu) * (static_cast<double>(v[c]) * inv_nv);
        }
        dot = std::clamp(dot, -1.0, 1.0);
        if (std::fabs(dot) > kSlerpDotLerpThresh) {
            for (size_t c = 0; c < n_cols; ++c) {
                w[c] = static_cast<float>(one_m_t * u[c] + td * v[c]);
            }
            continue;
        }

        const double theta = std::acos(dot);
        const double sin_theta = std::sin(theta);
        const double c0 = std::sin(one_m_t * theta) / sin_theta;
        const double c1 = std::sin(td * theta) / sin_theta;
        const double target_norm = one_m_t * norm_u + td * norm_v;
        const double scale_u = c0 * target_norm * inv_nu;
        const double scale_v = c1 * target_norm * inv_nv;
        for (size_t c = 0; c < n_cols; ++c) {
            w[c] = static_cast<float>(scale_u * u[c] + scale_v * v[c]);
        }
    }
}

void fuse_logits_step(const std::vector<const float*>& model_logits,
                      const std::vector<size_t>& model_vocabs,
                      const std::vector<float>& weights,
                      bool normalize_logprobs,
                      std::vector<float>& out_logits) {
    const size_t k = model_logits.size();
    if (k == 0 || model_vocabs.size() != k || weights.size() != k) {
        throw std::runtime_error("fuse_logits_step: mismatched input array sizes");
    }
    const size_t out_vocab = model_vocabs[0];
    size_t eff_vocab = out_vocab;
    for (size_t i = 1; i < k; ++i) {
        eff_vocab = std::min(eff_vocab, model_vocabs[i]);
    }
    out_logits.assign(out_vocab, kTailMaskLogit);
    if (eff_vocab == 0) return;

    std::vector<double> acc(eff_vocab, 0.0);
    std::vector<float> tmp(eff_vocab, 0.0f);

    for (size_t i = 0; i < k; ++i) {
        const float* src = model_logits[i];
        const double w = static_cast<double>(weights[i]);
        if (!src || w == 0.0) continue;

        if (normalize_logprobs) {
            float m = kMinLogit;
            for (size_t v = 0; v < eff_vocab; ++v) {
                const float c = clamp_logit_finite(src[v]);
                tmp[v] = c;
                if (c > m) m = c;
            }
            double sum_exp = 0.0;
            for (size_t v = 0; v < eff_vocab; ++v) {
                sum_exp += std::exp(static_cast<double>(tmp[v] - m));
            }
            const double lse = static_cast<double>(m) + std::log(std::max(sum_exp, 1e-300));
            for (size_t v = 0; v < eff_vocab; ++v) {
                const double lp = std::max(static_cast<double>(kMinLogit), static_cast<double>(tmp[v]) - lse);
                acc[v] += w * lp;
            }
        } else {
            for (size_t v = 0; v < eff_vocab; ++v) {
                acc[v] += w * static_cast<double>(clamp_logit_finite(src[v]));
            }
        }
    }

    for (size_t v = 0; v < eff_vocab; ++v) {
        out_logits[v] = clamp_logit_finite(static_cast<float>(acc[v]));
    }
}

// ------------------------- LogitFusionEngine -------------------------

LogitFusionEngine::LogitFusionEngine(FusionConfig cfg,
                                     std::vector<std::shared_ptr<InferenceEngine>> engines)
    : cfg_(std::move(cfg)), engines_(std::move(engines)) {
    if (engines_.size() < 2) {
        throw std::runtime_error("Logit fusion requires at least 2 loaded engines");
    }
    for (const auto& e : engines_) {
        if (!e) throw std::runtime_error("LogitFusionEngine received a null engine");
    }

    if (cfg_.mode == FusionMode::ProxyTuning) {
        if (engines_.size() != 3) {
            throw std::runtime_error("Proxy Tuning requires exactly 3 models: [base, expert, anti_expert]");
        }
        effective_weights_ = {1.0f, cfg_.proxy_alpha, -cfg_.proxy_alpha};
    } else {
        if (cfg_.weights.empty()) {
            effective_weights_.assign(engines_.size(), 1.0f / static_cast<float>(engines_.size()));
        } else {
            if (cfg_.weights.size() != engines_.size()) {
                throw std::runtime_error("Logit ensemble weights count must match models count");
            }
            effective_weights_ = cfg_.weights;
        }
    }

    // Validate tokenizer & vocab compatibility (allow up to 512 tail alignment padding slots)
    const uint32_t v0 = engines_[0]->metadata().vocab_size;
    uint32_t min_v = v0;
    uint32_t max_v = v0;
    for (size_t i = 1; i < engines_.size(); ++i) {
        const uint32_t vi = engines_[i]->metadata().vocab_size;
        min_v = std::min(min_v, vi);
        max_v = std::max(max_v, vi);
    }
    if (min_v == 0 || (max_v - min_v) > 512u) {
        throw std::runtime_error(
            "Incompatible vocab sizes for logit fusion: min=" + std::to_string(min_v) +
            ", max=" + std::to_string(max_v) + " (max padding delta is 512)");
    }
    eff_vocab_ = min_v;
    out_vocab_ = v0;

    const std::array<uint32_t, 6> probe_ids = {1u, 10u, 32u, 65u, 100u, 256u};
    for (uint32_t pid : probe_ids) {
        if (pid >= eff_vocab_) continue;
        const std::string s0 = engines_[0]->detokenize({pid}, false);
        for (size_t i = 1; i < engines_.size(); ++i) {
            const std::string si = engines_[i]->detokenize({pid}, false);
            if (s0 != si) {
                throw std::runtime_error(
                    "Incompatible tokenizers for logit fusion at token ID " + std::to_string(pid) +
                    ": '" + s0 + "' vs '" + si + "'");
            }
        }
    }
    const auto tok0 = engines_[0]->tokenize("Hello world", false);
    for (size_t i = 1; i < engines_.size(); ++i) {
        const auto toki = engines_[i]->tokenize("Hello world", false);
        if (tok0 != toki) {
            throw std::runtime_error(
                "Incompatible tokenizers for logit fusion: encode('Hello world') differs across models");
        }
    }

    engine_opens_think_.assign(engines_.size(), false);
    bool any_think = false;
    bool any_non_think = false;
    const std::vector<ChatMessage> probe_msgs = {{"user", "Hi", "", {}}};
    for (size_t i = 0; i < engines_.size(); ++i) {
        bool opens = false;
        try {
            const std::string formatted = engines_[i]->format_chat(probe_msgs, {}, true);
            opens = has_unclosed_think_tag(formatted);
        } catch (...) {
            opens = false;
        }
        engine_opens_think_[i] = opens;
        if (opens) any_think = true;
        else any_non_think = true;
    }
    double pos_think_weight = 0.0;
    for (size_t i = 0; i < engines_.size(); ++i) {
        if (engine_opens_think_[i]) {
            pos_think_weight += static_cast<double>(effective_weights_[i]);
        }
    }
    has_mixed_think_engines_ = (any_think && any_non_think && pos_think_weight > 1e-6);

    metadata_ = engines_[0]->metadata();
    metadata_.model_name = build_auto_fusion_alias(cfg_);
    metadata_.format = fusion_mode_name(cfg_.mode);
    uint32_t min_ctx = engines_[0]->metadata().max_context_tokens;
    for (size_t i = 1; i < engines_.size(); ++i) {
        min_ctx = std::min(min_ctx, engines_[i]->metadata().max_context_tokens);
    }
    metadata_.max_context_tokens = min_ctx;
    metadata_.extra_details["fusion"] = fusion_config_to_json(cfg_);
}

std::vector<uint32_t> LogitFusionEngine::tokenize(std::string_view text, bool add_bos) const {
    return engines_[0]->tokenize(text, add_bos);
}

std::string LogitFusionEngine::detokenize(const std::vector<uint32_t>& ids, bool skip_special) const {
    return engines_[0]->detokenize(ids, skip_special);
}

std::string LogitFusionEngine::format_chat(const std::vector<ChatMessage>& messages,
                                           const JsonArray& tools,
                                           bool add_generation_prompt) const {
    return engines_[0]->format_chat(messages, tools, add_generation_prompt);
}

ParsedAssistantReply LogitFusionEngine::parse_assistant_output(std::string_view raw_text) const {
    return engines_[0]->parse_assistant_output(raw_text);
}

std::vector<std::string> LogitFusionEngine::default_stop_sequences() const {
    return engines_[0]->default_stop_sequences();
}

bool LogitFusionEngine::is_eog_token(uint32_t token_id) const {
    return engines_[0]->is_eog_token(token_id);
}

void LogitFusionEngine::clear_prefix_cache() const {
    for (const auto& e : engines_) e->clear_prefix_cache();
}

void LogitFusionEngine::cancel_active_requests() const {
    for (const auto& e : engines_) e->cancel_active_requests();
}

void LogitFusionEngine::request_abort_async_safe() noexcept {
    abort_requested_.store(true, std::memory_order_release);
    for (const auto& e : engines_) e->request_abort_async_safe();
}

void LogitFusionEngine::request_shutdown() {
    abort_requested_.store(true, std::memory_order_release);
    for (const auto& e : engines_) e->request_shutdown();
}

std::string LogitFusionEngine::inspect_report() const {
    std::ostringstream oss;
    oss << "=== Phollama Fused Engine (" << fusion_mode_name(cfg_.mode) << ") ===\n"
        << "Alias   : " << metadata_.model_name << "\n"
        << "Vocab   : " << out_vocab_ << " (effective overlap: " << eff_vocab_ << ")\n"
        << "Context : " << metadata_.max_context_tokens << "\n"
        << "LogProb : " << (cfg_.normalize_logprobs ? "log_softmax" : "raw") << "\n"
        << "Models  :\n";
    for (size_t i = 0; i < engines_.size(); ++i) {
        oss << "  [" << i << "] w=" << effective_weights_[i] << " "
            << engines_[i]->metadata().model_name
            << " (" << engines_[i]->metadata().architecture << ")\n";
    }
    return oss.str();
}

EngineTelemetry LogitFusionEngine::telemetry_snapshot() const {
    EngineTelemetry base = engines_[0]->telemetry_snapshot();
    EngineTelemetry t;
    t.model_name = metadata_.model_name;
    t.architecture = metadata_.architecture;
    t.backend = "fusion:" + fusion_mode_name(cfg_.mode);
    t.quantization = base.quantization;
    t.is_photon = base.is_photon;
    t.n_slots = 1;
    t.n_ctx_per_slot = metadata_.max_context_tokens;
    t.n_gpu_layers = base.n_gpu_layers;
    t.cache_type_k = base.cache_type_k;
    t.cache_type_v = base.cache_type_v;

    SlotTelemetry sl{};
    sl.seq_id = 0;
    sl.n_ctx_slot = metadata_.max_context_tokens;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(telem_mtx_);
        t.total_requests = total_requests_;
        t.total_prompt_tokens = total_prompt_tokens_;
        t.total_completion_tokens = total_completion_tokens_;
        t.last_prefill_tps = last_prefill_tps_;
        t.last_prefill_ms = last_prefill_ms_;
        t.last_decode_tps = last_decode_tps_;
        if (active_) {
            t.active_slots = 1;
            sl.phase = phase_;
            sl.prompt_tokens = cur_prompt_tokens_;
            sl.generated_tokens = cur_gen_tokens_;
            sl.decoded_tokens = static_cast<uint32_t>(cur_decode_tokens_);
            if (phase_ == SlotPhase::Prefill && t_req_start_ != std::chrono::steady_clock::time_point{}) {
                sl.prefill_ms = std::chrono::duration<double, std::milli>(now - t_req_start_).count();
                if (sl.prefill_ms > 0.0) {
                    t.last_prefill_ms = sl.prefill_ms;
                }
            } else if (phase_ == SlotPhase::Decode && t_decode_start_ != std::chrono::steady_clock::time_point{}) {
                sl.decode_ms = std::chrono::duration<double, std::milli>(now - t_decode_start_).count();
                if (sl.decode_ms > 1.0 && cur_decode_tokens_ > 0) {
                    sl.current_tok_per_sec = static_cast<double>(cur_decode_tokens_) * 1000.0 / sl.decode_ms;
                    t.last_decode_tps = sl.current_tok_per_sec;
                }
            }
        }
    }
    t.slots.push_back(std::move(sl));
    return t;
}

GenerationResult LogitFusionEngine::generate(
    const std::vector<uint32_t>& prompt_tokens,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    std::vector<uint32_t> ctx = prompt_tokens;
    if (ctx.empty()) {
        ctx = engines_[0]->tokenize("", true);
        if (ctx.empty()) ctx.push_back(0u);
    }
    if (ctx.size() >= metadata_.max_context_tokens) {
        throw std::runtime_error("Prompt length (" + std::to_string(ctx.size()) +
                                 ") must be smaller than fused context window (" +
                                 std::to_string(metadata_.max_context_tokens) + ")");
    }

    GenerationResult result;
    result.stats.mode = InferenceMode::RecGen;
    result.stats.prompt_tokens = ctx.size();
    result.stats.is_photon = engines_[0]->metadata().is_photon;
    result.stats.backend = "fusion:" + fusion_mode_name(cfg_.mode);
    result.stats.architecture = metadata_.architecture;

    const size_t k = engines_.size();
    std::vector<std::vector<float>> per_model_logits(k);
    std::vector<size_t> per_model_vocabs(k, 0);
    std::vector<const float*> logit_ptrs(k, nullptr);
    std::vector<float> fused_logits;

    std::mt19937_64 rng(params.seed);

    // Optional GBNF grammar sampler when primary model is LlamaEngine
#if defined(PHOLLAMA_HAS_LLAMACPP)
    llama_sampler* grammar_smpl = nullptr;
    struct GrammarGuard {
        llama_sampler* s = nullptr;
        ~GrammarGuard() { if (s) llama_sampler_free(s); }
    } gguard;
    const llama_vocab* primary_vocab = nullptr;
    if (const auto* le = dynamic_cast<const LlamaEngine*>(engines_[0].get())) {
        primary_vocab = le->raw_vocab();
    }
    if (primary_vocab && !params.grammar.empty()) {
        const char* root = params.grammar_root.empty() ? "root" : params.grammar_root.c_str();
        grammar_smpl = llama_sampler_init_grammar(primary_vocab, params.grammar.c_str(), root);
        gguard.s = grammar_smpl;
    }
#endif

    uint32_t think_open_tid = 0;
    bool has_think_open_tid = false;
    {
        auto tt = engines_[0]->tokenize("<think>", false);
        if (tt.size() == 1) {
            think_open_tid = tt[0];
            has_think_open_tid = true;
        }
    }

    // Thinking budget tracking
    bool saw_think_open = params.prompt_opens_think;
    bool in_think = params.prompt_opens_think;
    bool think_closed = false;
    bool budget_wrapup_injected = false;
    const bool suppress_think_open = (params.reasoning_budget_tokens == 0);
    size_t think_open_end_offset = 0;
    size_t thinking_tokens = 0;
    std::vector<uint32_t> forced_tokens;
    size_t forced_cursor = 0;
    std::vector<uint32_t> wrapup_toks;
    if (params.reasoning_budget_tokens >= 0 || params.enable_answer_room || params.answer_room_tokens > 0) {
        const auto& chat_prof = get_model_chat_profile(metadata_.architecture);
        const std::string close_think_tag(chat_prof.close_think_tag());
        const std::string close_think_suffix(chat_prof.post_think_close_suffix());
        if (!params.reasoning_budget_message.empty()) {
            wrapup_toks = engines_[0]->tokenize(
                "\n" + params.reasoning_budget_message + "\n" + close_think_tag + close_think_suffix,
                false);
        } else if (params.reasoning_budget_tokens == 0) {
            wrapup_toks = engines_[0]->tokenize(
                "\n" + close_think_tag + close_think_suffix,
                false);
        } else {
            const size_t rem_ctx = (metadata_.max_context_tokens > ctx.size() + 2)
                                       ? (metadata_.max_context_tokens - ctx.size() - 2)
                                       : 0;
            const size_t eff_budget = std::min<size_t>(params.max_tokens, rem_ctx);
            std::vector<uint32_t> cand = engines_[0]->tokenize(
                "\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n" +
                    close_think_tag + close_think_suffix,
                false);
            if (cand.size() * 4 <= eff_budget) {
                wrapup_toks = std::move(cand);
            } else {
                wrapup_toks = engines_[0]->tokenize(
                    "\n" + close_think_tag + close_think_suffix,
                    false);
            }
        }
        if (params.prompt_opens_think && params.reasoning_budget_tokens == 0) {
            budget_wrapup_injected = true;
            in_think = false;
            think_closed = true;
            result.stats.thinking_budget_forced_close = true;
            forced_tokens = wrapup_toks;
        }
    }

    std::string pending;
    std::string emitted_text;
    std::string raw_generated;
    bool stop_triggered = false;
    bool callback_aborted = false;

    const auto t_start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t_after_prefill = t_start;
    bool prefill_recorded = false;
    size_t decode_toks = 0;

    {
        std::lock_guard<std::mutex> lk(telem_mtx_);
        active_ = true;
        phase_ = SlotPhase::Prefill;
        cur_prompt_tokens_ = ctx.size();
        cur_gen_tokens_ = 0;
        cur_decode_tokens_ = 0;
        t_req_start_ = t_start;
        t_decode_start_ = std::chrono::steady_clock::time_point{};
    }
    struct TelemGuard {
        const LogitFusionEngine* self;
        const GenerationResult* res;
        ~TelemGuard() {
            std::lock_guard<std::mutex> lk(self->telem_mtx_);
            self->active_ = false;
            self->phase_ = SlotPhase::Idle;
            self->cur_prompt_tokens_ = 0;
            self->cur_gen_tokens_ = 0;
            self->cur_decode_tokens_ = 0;
            self->t_req_start_ = std::chrono::steady_clock::time_point{};
            self->t_decode_start_ = std::chrono::steady_clock::time_point{};
            ++self->total_requests_;
            self->total_prompt_tokens_ += res->stats.prompt_tokens;
            self->total_completion_tokens_ += res->token_ids.size();
            const double dec_tps = res->stats.tokens_per_sec();
            if (dec_tps > 0.0) {
                self->last_decode_tps_ = dec_tps;
            }
        }
    } telem_guard{this, &result};

    std::vector<std::future<void>> bg_warm_futs(k);
    std::vector<std::vector<float>> bg_warm_logits(k);
    std::vector<size_t> bg_warm_len(k, 0);
    struct BgWarmGuard {
        std::vector<std::future<void>>* futs;
        ~BgWarmGuard() {
            for (auto& f : *futs) {
                if (f.valid()) {
                    try { f.get(); } catch (...) {}
                }
            }
        }
    } bg_warm_guard{&bg_warm_futs};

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

    for (uint32_t step = 0; step < params.max_tokens + extra_token_allowance; ++step) {
        if (params.live_control && params.live_control->has_pending()) {
            std::vector<InterjectionItem> items;
            params.live_control->drain(items);
            for (const auto& it : items) {
                if (think_closed && !it.allow_outside_think) continue;
                std::string f = it.raw ? it.text : format_live_interjection(it.text);
                if (it.close_think) f += "\n</think>\n\n";
                auto toks = engines_[0]->tokenize(f, false);
                if (forced_cursor >= forced_tokens.size()) {
                    forced_tokens.clear();
                    forced_cursor = 0;
                }
                forced_tokens.insert(forced_tokens.end(), toks.begin(), toks.end());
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
        if (abort_requested_.load(std::memory_order_acquire) ||
            (params.cancel_flag && params.cancel_flag->load(std::memory_order_relaxed))) {
            result.finish_reason = "cancelled";
            stop_triggered = true;
            break;
        }
        if (ctx.size() >= metadata_.max_context_tokens) {
            result.finish_reason = "length";
            result.stats.hit_context_limit = true;
            stop_triggered = true;
            break;
        }

        uint32_t next_tok = 0;
        bool is_forced = false;
        if (forced_cursor < forced_tokens.size()) {
            next_tok = forced_tokens[forced_cursor++];
            is_forced = true;
        } else {
            std::vector<float> step_weights = effective_weights_;
            if (has_mixed_think_engines_ && in_think && !think_closed && !budget_wrapup_injected) {
                double w_all = 0.0;
                double w_think = 0.0;
                for (size_t i = 0; i < k; ++i) {
                    w_all += static_cast<double>(effective_weights_[i]);
                    if (engine_opens_think_[i]) {
                        w_think += static_cast<double>(effective_weights_[i]);
                    }
                }
                if (w_think > 1e-6) {
                    const double target_sum = (w_all > 1e-6) ? w_all : 1.0;
                    const double scale = target_sum / w_think;
                    for (size_t i = 0; i < k; ++i) {
                        step_weights[i] = engine_opens_think_[i]
                                              ? static_cast<float>(static_cast<double>(effective_weights_[i]) * scale)
                                              : 0.0f;
                    }
                }
            }

            std::vector<std::future<bool>> futs(k);
            std::vector<uint8_t> launched(k, 0);
            std::vector<size_t> cached_counts(k, 0);
            for (size_t i = 0; i < k; ++i) {
                if (std::fabs(step_weights[i]) <= 1e-9f) {
                    if (bg_warm_futs[i].valid() &&
                        bg_warm_futs[i].wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                        try { bg_warm_futs[i].get(); } catch (...) {}
                    }
                    if (!bg_warm_futs[i].valid() &&
                        (bg_warm_len[i] == 0 || ctx.size() >= bg_warm_len[i] + 24)) {
                        std::vector<uint32_t> warm_ctx = ctx;
                        bg_warm_len[i] = warm_ctx.size();
                        bg_warm_futs[i] = std::async(
                            std::launch::async,
                            [&, i, warm_ctx = std::move(warm_ctx)]() {
                                size_t cc = 0;
                                try {
                                    (void)engines_[i]->eval_next_logits(
                                        warm_ctx, bg_warm_logits[i], nullptr, &cc,
                                        params.cancel_flag ? params.cancel_flag.get() : nullptr);
                                } catch (...) {
                                }
                            });
                    }
                    continue;
                }
                if (bg_warm_futs[i].valid()) {
                    try { bg_warm_futs[i].get(); } catch (...) {}
                }
                launched[i] = 1;
                futs[i] = std::async(std::launch::async, [&, i]() {
                    return engines_[i]->eval_next_logits(
                        ctx, per_model_logits[i], nullptr, &cached_counts[i],
                        params.cancel_flag ? params.cancel_flag.get() : nullptr);
                });
            }
            bool all_ok = true;
            for (size_t i = 0; i < k; ++i) {
                if (launched[i] && !futs[i].get()) all_ok = false;
            }
            if (!all_ok) {
                if (params.cancel_flag && params.cancel_flag->load(std::memory_order_relaxed)) {
                    result.finish_reason = "cancelled";
                } else {
                    result.finish_reason = "error";
                }
                pending.clear();
                callback_aborted = true;
                stop_triggered = true;
                break;
            }
            if (step == 0) {
                result.stats.cached_prompt_tokens = cached_counts[0];
            }

            for (size_t i = 0; i < k; ++i) {
                if (launched[i]) {
                    logit_ptrs[i] = per_model_logits[i].data();
                    per_model_vocabs[i] = per_model_logits[i].size();
                } else {
                    logit_ptrs[i] = nullptr;
                    per_model_vocabs[i] = per_model_logits[i].empty()
                                              ? static_cast<size_t>(engines_[i]->metadata().vocab_size)
                                              : per_model_logits[i].size();
                }
            }
            fuse_logits_step(logit_ptrs, per_model_vocabs, step_weights,
                             cfg_.normalize_logprobs, fused_logits);

#if defined(PHOLLAMA_HAS_LLAMACPP)
            if (grammar_smpl && !fused_logits.empty()) {
                std::vector<llama_token_data> td(fused_logits.size());
                for (size_t v = 0; v < fused_logits.size(); ++v) {
                    td[v] = {static_cast<llama_token>(v), fused_logits[v], 0.0f};
                }
                llama_token_data_array arr = {td.data(), td.size(), -1, false};
                llama_sampler_apply(grammar_smpl, &arr);
                for (size_t v = 0; v < fused_logits.size(); ++v) {
                    fused_logits[v] = td[v].logit;
                }
            }
#endif
            next_tok = sample_fused_logits(
                fused_logits, result.token_ids, params,
                suppress_think_open, think_open_tid, has_think_open_tid, rng);

#if defined(PHOLLAMA_HAS_LLAMACPP)
            if (grammar_smpl) {
                llama_sampler_accept(grammar_smpl, static_cast<llama_token>(next_tok));
            }
#endif
        }

        if (step == 0) {
            prefill_recorded = true;
            t_after_prefill = std::chrono::steady_clock::now();
            result.stats.prefill_ms =
                std::chrono::duration<double, std::milli>(t_after_prefill - t_start).count();
            const size_t new_prompt_toks =
                (ctx.size() > result.stats.cached_prompt_tokens)
                    ? (ctx.size() - result.stats.cached_prompt_tokens)
                    : ctx.size();
            std::lock_guard<std::mutex> lk(telem_mtx_);
            phase_ = SlotPhase::Decode;
            t_decode_start_ = t_after_prefill;
            if (result.stats.prefill_ms > 0.0) {
                last_prefill_ms_ = result.stats.prefill_ms;
            }
            if (result.stats.prefill_ms > 0.0 && new_prompt_toks > 0) {
                last_prefill_tps_ = static_cast<double>(new_prompt_toks) * 1000.0 / result.stats.prefill_ms;
            }
        } else {
            ++decode_toks;
            std::lock_guard<std::mutex> lk(telem_mtx_);
            cur_decode_tokens_ = decode_toks;
        }

        if (!is_forced && engines_[0]->is_eog_token(next_tok)) {
            if (!pending.empty()) {
                const size_t safe = utf8_safe_prefix_len(pending, pending.size());
                if (safe > 0) {
                    std::string_view sv(pending.data(), safe);
                    emitted_text.append(sv.data(), sv.size());
                    if (on_token) on_token(next_tok, sv);
                }
                pending.clear();
            }
            result.finish_reason = "stop";
            stop_triggered = true;
            break;
        }

        ctx.push_back(next_tok);
        result.token_ids.push_back(next_tok);
        {
            std::lock_guard<std::mutex> lk(telem_mtx_);
            cur_gen_tokens_ = result.token_ids.size();
        }

        const std::string piece = engines_[0]->detokenize({next_tok}, false);
        raw_generated += piece;
        pending += piece;

        // Track thinking tokens
        if (!is_forced && !think_closed && !budget_wrapup_injected) {
            if (!saw_think_open) {
                const size_t op = raw_generated.find("<think>");
                if (op != std::string::npos) {
                    saw_think_open = true;
                    in_think = true;
                    think_open_end_offset = op + 7;
                    if (params.live_control) {
                        params.live_control->in_think.store(true, std::memory_order_release);
                    }
                }
            }
            if (in_think) {
                const size_t cp = raw_generated.find("</think>", think_open_end_offset);
                if (cp != std::string::npos) {
                    in_think = false;
                    think_closed = true;
                    if (params.live_control) {
                        params.live_control->in_think.store(false, std::memory_order_release);
                        params.live_control->think_closed.store(true, std::memory_order_release);
                    }
                } else if (raw_generated.size() > think_open_end_offset || params.prompt_opens_think) {
                    if (params.live_control) {
                        params.live_control->in_think.store(true, std::memory_order_release);
                    }
                    ++thinking_tokens;
                    ++result.stats.thinking_tokens;
                }
            }
        }

        // Stop sequence holdback
        size_t matched_stop_len = 0;
        if (match_stop_suffix(pending, params.stop_sequences, matched_stop_len)) {
            pending.resize(pending.size() - matched_stop_len);
            if (!pending.empty()) {
                emitted_text += pending;
                if (on_token) on_token(next_tok, pending);
                pending.clear();
            }
            result.finish_reason = "stop";
            stop_triggered = true;
            break;
        }

        const size_t hold = partial_stop_holdback_len(pending, params.stop_sequences);
        if (pending.size() > hold) {
            const size_t emit_len = utf8_safe_prefix_len(pending, pending.size() - hold);
            if (emit_len > 0) {
                std::string_view sv(pending.data(), emit_len);
                emitted_text.append(sv.data(), sv.size());
                if (on_token && !on_token(next_tok, sv)) {
                    result.finish_reason = "stop";
                    stop_triggered = true;
                    callback_aborted = true;
                    pending.clear();
                    break;
                }
                pending.erase(0, emit_len);
            }
        }

        if (!is_forced && in_think && !budget_wrapup_injected && !wrapup_toks.empty()) {
            const bool hit_budget = (params.reasoning_budget_tokens >= 0 &&
                                     thinking_tokens >= static_cast<size_t>(params.reasoning_budget_tokens));
            const size_t desired_room = compute_desired_answer_room_tokens(
                params.enable_answer_room,
                params.answer_room_tokens,
                params.reasoning_budget_tokens,
                params.max_tokens,
                params.max_tokens,
                wrapup_toks.size());
            const size_t eff_reserve = (desired_room > 0) ? (wrapup_toks.size() + desired_room) : 0;
            const bool hit_room = (eff_reserve > 0 && params.max_tokens > eff_reserve &&
                                   result.token_ids.size() + eff_reserve >= params.max_tokens);
            if (hit_budget || hit_room) {
                budget_wrapup_injected = true;
                in_think = false;
                think_closed = true;
                if (params.live_control) {
                    params.live_control->in_think.store(false, std::memory_order_release);
                    params.live_control->think_closed.store(true, std::memory_order_release);
                }
                result.stats.thinking_budget_forced_close = true;
                forced_tokens = wrapup_toks;
                forced_cursor = 0;
            }
        }
    }

    if (!callback_aborted && !pending.empty()) {
        const size_t safe = utf8_safe_prefix_len(pending, pending.size());
        if (safe > 0) {
            std::string_view sv(pending.data(), safe);
            emitted_text.append(sv.data(), sv.size());
            if (on_token) on_token(result.token_ids.empty() ? 0u : result.token_ids.back(), sv);
        }
        pending.clear();
    }
    if (!stop_triggered) {
        result.finish_reason = "length";
    }
    const auto t_end = std::chrono::steady_clock::now();
    if (!prefill_recorded) {
        result.stats.prefill_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        result.stats.decode_ms = 0.0;
        if (result.stats.prefill_ms > 0.0) {
            std::lock_guard<std::mutex> lk(telem_mtx_);
            last_prefill_ms_ = result.stats.prefill_ms;
        }
    } else if (decode_toks == 0) {
        result.stats.decode_ms = 0.0;
    } else {
        result.stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_after_prefill).count();
    }
    result.stats.completion_tokens = result.token_ids.size();
    result.stats.decode_tokens = decode_toks;
    result.stats.has_decode_tokens = true;
    result.text = std::move(emitted_text);
    if (params.live_control) {
        params.live_control->active.store(false, std::memory_order_release);
    }
    return result;
}

// ------------------------- OrchestratedFusionEngine -------------------------

OrchestratedFusionEngine::OrchestratedFusionEngine(FusionConfig cfg,
                                                   EngineAcquireFn acquire_fn,
                                                   const ModelMetadata& primary_meta_hint)
    : cfg_(std::move(cfg)), acquire_fn_(std::move(acquire_fn)) {
    if (!acquire_fn_) {
        throw std::runtime_error("OrchestratedFusionEngine requires a valid acquire function");
    }
    if (cfg_.mode == FusionMode::ThinkRelay && cfg_.models.size() < 2) {
        throw std::runtime_error("think_relay requires 2 models: [reasoner, writer]");
    }
    if (cfg_.mode == FusionMode::MoA && cfg_.models.empty()) {
        throw std::runtime_error("moa requires at least 1 proposer model");
    }

    metadata_ = primary_meta_hint;
    if (metadata_.model_name.empty()) metadata_.model_name = cfg_.models.front();
    metadata_.model_name = build_auto_fusion_alias(cfg_);
    metadata_.architecture = "orchestrated";
    metadata_.format = fusion_mode_name(cfg_.mode);
    metadata_.is_photon = false;
    metadata_.supports_prefix_cache = false;
    if (metadata_.max_context_tokens == 0) metadata_.max_context_tokens = 8192;
    metadata_.extra_details["fusion"] = fusion_config_to_json(cfg_);
}

std::vector<uint32_t> OrchestratedFusionEngine::tokenize(std::string_view text, bool add_bos) const {
    auto eng = acquire_fn_(cfg_.models.front());
    return eng->tokenize(text, add_bos);
}

std::string OrchestratedFusionEngine::detokenize(const std::vector<uint32_t>& ids, bool skip_special) const {
    auto eng = acquire_fn_(cfg_.models.front());
    return eng->detokenize(ids, skip_special);
}

std::string OrchestratedFusionEngine::format_chat(const std::vector<ChatMessage>& messages,
                                                  const JsonArray& tools,
                                                  bool add_generation_prompt) const {
    auto eng = acquire_fn_(cfg_.models.front());
    return eng->format_chat(messages, tools, add_generation_prompt);
}

ParsedAssistantReply OrchestratedFusionEngine::parse_assistant_output(std::string_view raw_text) const {
    return parse_assistant_output_text(raw_text);
}

std::vector<std::string> OrchestratedFusionEngine::default_stop_sequences() const {
    return {"<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<turn|>", "<｜end▁of▁sentence｜>", "</s>"};
}

std::string OrchestratedFusionEngine::inspect_report() const {
    std::ostringstream oss;
    oss << "=== Phollama Orchestrated Engine (" << fusion_mode_name(cfg_.mode) << ") ===\n"
        << "Alias   : " << metadata_.model_name << "\n";
    if (cfg_.mode == FusionMode::ThinkRelay) {
        oss << "Stage 1 (Reasoner): " << cfg_.models[0] << "\n"
            << "Stage 2 (Writer)  : " << cfg_.models.back() << "\n";
    } else {
        oss << "Proposers:\n";
        for (size_t i = 0; i < cfg_.models.size(); ++i) {
            oss << "  [" << i << "] " << cfg_.models[i] << "\n";
        }
        oss << "Aggregator: " << (cfg_.aggregator_model.empty() ? cfg_.models[0] : cfg_.aggregator_model) << "\n";
    }
    return oss.str();
}

EngineTelemetry OrchestratedFusionEngine::telemetry_snapshot() const {
    EngineTelemetry t;
    t.model_name = metadata_.model_name;
    t.architecture = metadata_.architecture;
    t.backend = "fusion:" + fusion_mode_name(cfg_.mode);
    t.n_slots = 1;
    t.n_ctx_per_slot = metadata_.max_context_tokens;

    std::shared_ptr<InferenceEngine> sub;
    bool running = false;
    bool has_gpu = false;
    int32_t saved_gpu_layers = 0;
    double saved_decode_tps = 0.0;
    double saved_prefill_tps = 0.0;
    double saved_prefill_ms = 0.0;
    double completed_pf_ms = 0.0;
    uint64_t stage_base_reqs = 0;
    {
        std::lock_guard<std::mutex> lk(telem_mtx_);
        sub = active_sub_engine_.lock();
        running = active_running_;
        has_gpu = has_seen_gpu_layers_;
        saved_gpu_layers = last_gpu_layers_;
        saved_decode_tps = last_decode_tps_;
        saved_prefill_tps = last_prefill_tps_;
        saved_prefill_ms = last_prefill_ms_;
        completed_pf_ms = cur_turn_completed_prefill_ms_;
        stage_base_reqs = cur_turn_stage_base_requests_;
    }

    if (sub) {
        // Delegate only non-summed live fields so HttpServer::telemetry_snapshot()
        // never double-counts cumulative counters across loaded engines.
        EngineTelemetry st = sub->telemetry_snapshot();
        t.n_gpu_layers = st.n_gpu_layers;
        t.is_photon = st.is_photon;
        t.slots = std::move(st.slots);
        t.active_slots = st.active_slots;
        bool stage_active = false;
        bool any_decode = false;
        double stage_pf_ms = 0.0;
        double live_slot_dec_tps = 0.0;
        for (const auto& sl : t.slots) {
            if (sl.phase == SlotPhase::Prefill || sl.phase == SlotPhase::Decode) {
                stage_active = true;
                if (sl.prefill_ms > stage_pf_ms) stage_pf_ms = sl.prefill_ms;
                if (sl.phase == SlotPhase::Decode) {
                    any_decode = true;
                    if (sl.current_tok_per_sec > 0.0) {
                        live_slot_dec_tps += sl.current_tok_per_sec;
                    }
                }
            }
        }
        const bool stage_finished = (st.total_requests > stage_base_reqs);
        if (stage_active && stage_pf_ms <= 0.0 && any_decode && st.last_prefill_ms > 0.0) {
            stage_pf_ms = st.last_prefill_ms;
        } else if (!stage_active && stage_finished && st.last_prefill_ms > 0.0) {
            stage_pf_ms = st.last_prefill_ms;
        }
        const double total_pf_ms = completed_pf_ms + stage_pf_ms;
        t.last_prefill_ms = (total_pf_ms > 0.0) ? total_pf_ms : saved_prefill_ms;
        if (live_slot_dec_tps > 0.0) {
            t.last_decode_tps = live_slot_dec_tps;
        } else if ((stage_active || stage_finished) && st.last_decode_tps > 0.0) {
            t.last_decode_tps = st.last_decode_tps;
        } else {
            t.last_decode_tps = saved_decode_tps;
        }
        t.last_prefill_tps = ((stage_active || stage_finished) && st.last_prefill_tps > 0.0)
                                 ? st.last_prefill_tps
                                 : saved_prefill_tps;
        if (st.n_ctx_per_slot > 0) t.n_ctx_per_slot = st.n_ctx_per_slot;
        if (!st.quantization.empty()) t.quantization = std::move(st.quantization);
        if (st.n_gpu_layers > 0 || !st.is_photon) {
            std::lock_guard<std::mutex> lk(telem_mtx_);
            last_gpu_layers_ = st.n_gpu_layers;
            has_seen_gpu_layers_ = true;
        }
    } else {
        if (has_gpu) t.n_gpu_layers = saved_gpu_layers;
        t.last_decode_tps = saved_decode_tps;
        t.last_prefill_tps = saved_prefill_tps;
        t.last_prefill_ms = (running && completed_pf_ms > 0.0) ? completed_pf_ms : saved_prefill_ms;
    }
    if (running && t.active_slots == 0) {
        t.active_slots = 1;
    }
    return t;
}

GenerationResult OrchestratedFusionEngine::generate(
    const std::vector<uint32_t>& prompt_tokens,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    const std::string raw = detokenize(prompt_tokens, true);
    std::vector<ChatMessage> msgs;
    msgs.push_back({"user", raw, "", {}});
    return generate_chat(msgs, {}, params, on_token);
}

GenerationResult OrchestratedFusionEngine::generate_chat(
    const std::vector<ChatMessage>& messages,
    const JsonArray& tools,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    if (cfg_.mode == FusionMode::ThinkRelay) {
        return run_think_relay(messages, tools, params, on_token);
    }
    return run_moa(messages, tools, params, on_token);
}

GenerationResult OrchestratedFusionEngine::run_think_relay(
    const std::vector<ChatMessage>& messages,
    const JsonArray& tools,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    GenerationResult combined;
    combined.stats.mode = InferenceMode::RecGen;
    combined.stats.is_photon = false;
    combined.stats.backend = "fusion:think_relay";
    combined.stats.architecture = "orchestrated";
    combined.stats.has_decode_tokens = true;

    auto emit = [&](uint32_t tid, std::string_view sv) -> bool {
        if (sv.empty()) return true;
        combined.text.append(sv.data(), sv.size());
        if (on_token) return on_token(tid, sv);
        return true;
    };

    const auto cancelled = [&]() {
        return params.cancel_flag && params.cancel_flag->load(std::memory_order_relaxed);
    };

    std::string reasoning_clean;
    bool aborted = false;

    auto set_active_sub = [&](const std::shared_ptr<InferenceEngine>& eng) {
        int32_t gl = 0;
        bool record_gl = false;
        uint64_t base_reqs = 0;
        if (eng) {
            const EngineTelemetry st = eng->telemetry_snapshot();
            base_reqs = st.total_requests;
            if (st.n_gpu_layers > 0 || !st.is_photon) {
                gl = st.n_gpu_layers;
                record_gl = true;
            }
        }
        std::lock_guard<std::mutex> lk(telem_mtx_);
        active_sub_engine_ = eng;
        cur_turn_stage_base_requests_ = base_reqs;
        if (record_gl) {
            last_gpu_layers_ = gl;
            has_seen_gpu_layers_ = true;
        }
    };
    auto complete_stage_sub = [&](double stage_pf_ms, double cur_dec_tps) {
        std::lock_guard<std::mutex> lk(telem_mtx_);
        if (stage_pf_ms > 0.0) {
            cur_turn_completed_prefill_ms_ += stage_pf_ms;
            last_prefill_ms_ = cur_turn_completed_prefill_ms_;
        }
        if (cur_dec_tps > 0.0) {
            last_decode_tps_ = cur_dec_tps;
        }
        active_sub_engine_.reset();
    };
    {
        std::lock_guard<std::mutex> lk(telem_mtx_);
        active_running_ = true;
        cur_turn_completed_prefill_ms_ = 0.0;
        cur_turn_stage_base_requests_ = 0;
    }
    struct RelayRunGuard {
        const OrchestratedFusionEngine* self;
        const GenerationResult& combined;
        ~RelayRunGuard() {
            std::lock_guard<std::mutex> lk(self->telem_mtx_);
            self->active_running_ = false;
            self->active_sub_engine_.reset();
            self->cur_turn_completed_prefill_ms_ = 0.0;
            self->cur_turn_stage_base_requests_ = 0;
            const double dec_tps = combined.stats.tokens_per_sec();
            if (dec_tps > 0.0) self->last_decode_tps_ = dec_tps;
            const size_t new_prompt_toks =
                (combined.stats.prompt_tokens > combined.stats.cached_prompt_tokens)
                    ? (combined.stats.prompt_tokens - combined.stats.cached_prompt_tokens)
                    : 0;
            if (combined.stats.prefill_ms > 0.0) {
                self->last_prefill_ms_ = combined.stats.prefill_ms;
            }
            if (combined.stats.prefill_ms > 0.0 && new_prompt_toks > 0) {
                self->last_prefill_tps_ =
                    static_cast<double>(new_prompt_toks) * 1000.0 / combined.stats.prefill_ms;
            }
        }
    } run_guard{this, combined};

    // Stage 1: Reasoner generates <think>...</think>
    if (params.reasoning_budget_tokens != 0) {
        std::shared_ptr<InferenceEngine> reasoner = acquire_fn_(cfg_.models.front());
        set_active_sub(reasoner);
        std::string r_prompt = reasoner->format_chat(messages, tools, true);
        if (!has_unclosed_think_tag(r_prompt)) {
            r_prompt += "<think>\n";
        }
        const auto r_ids = reasoner->tokenize(r_prompt, true);
        SamplingParams r_sp = params;
        r_sp.prompt_opens_think = true;
        r_sp.reasoning_budget_tokens = -1;
        r_sp.enable_answer_room = false;
        r_sp.answer_room_tokens = 0;
        r_sp.max_tokens = (params.reasoning_budget_tokens > 0)
                              ? std::min<uint32_t>(params.max_tokens, static_cast<uint32_t>(params.reasoning_budget_tokens))
                              : std::max<uint32_t>(32u, params.max_tokens / 2u);
        r_sp.stop_sequences.push_back("</think>");
        merge_stop_sequences(r_sp.stop_sequences, reasoner->default_stop_sequences());

        if (!emit(0u, "<think>\n")) {
            combined.finish_reason = "cancelled";
            return combined;
        }

        std::string r_raw_accum;
        Utf8StreamBuffer r_utf8;
        bool saw_close = false;
        GenerationResult r_gen = reasoner->generate(
            r_ids, r_sp, [&](uint32_t tid, std::string_view piece) -> bool {
                if (cancelled()) {
                    aborted = true;
                    return false;
                }
                if (saw_close) return false;
                r_raw_accum.append(piece.data(), piece.size());
                const size_t close_pos = r_raw_accum.find("</think>");
                std::string safe_piece;
                if (close_pos != std::string::npos) {
                    saw_close = true;
                    const size_t prev_len = r_raw_accum.size() - piece.size();
                    if (close_pos > prev_len) {
                        safe_piece = strip_think_tags(
                            std::string_view(r_raw_accum.data() + prev_len, close_pos - prev_len));
                    }
                    r_raw_accum.resize(close_pos);
                } else {
                    safe_piece = strip_think_tags(piece);
                }
                if (!safe_piece.empty()) {
                    const std::string ready = r_utf8.feed(safe_piece);
                    if (!ready.empty()) {
                        reasoning_clean += ready;
                        if (!emit(tid, ready)) {
                            aborted = true;
                            return false;
                        }
                    }
                }
                return !saw_close;
            });
        r_utf8.clear();

        combined.stats.prompt_tokens += r_gen.stats.prompt_tokens;
        combined.stats.cached_prompt_tokens += r_gen.stats.cached_prompt_tokens;
        combined.stats.radix_cache_hit = combined.stats.radix_cache_hit || r_gen.stats.radix_cache_hit;
        combined.stats.disk_kv_cache_hit = combined.stats.disk_kv_cache_hit || r_gen.stats.disk_kv_cache_hit;
        combined.stats.prefill_ms += r_gen.stats.prefill_ms;
        combined.stats.decode_ms += r_gen.stats.decode_ms;
        combined.stats.decode_tokens += r_gen.stats.effective_decode_tokens();
        combined.stats.thinking_tokens += r_gen.stats.completion_tokens;
        combined.token_ids.insert(combined.token_ids.end(), r_gen.token_ids.begin(), r_gen.token_ids.end());
        combined.stats.completion_tokens = combined.token_ids.size();
        complete_stage_sub(r_gen.stats.prefill_ms, combined.stats.tokens_per_sec());

        if (aborted || cancelled()) {
            combined.finish_reason = "cancelled";
            return combined;
        }
        if (!emit(0u, "\n</think>\n\n")) {
            combined.finish_reason = "cancelled";
            return combined;
        }
    }

    // Stage 2: Release reasoner reference before acquiring writer (allows max_loaded_models == 1)
    std::shared_ptr<InferenceEngine> writer = acquire_fn_(cfg_.models.back());
    set_active_sub(writer);
    std::string base_w_prompt = writer->format_chat(messages, tools, true);
    const bool w_opens = has_unclosed_think_tag(base_w_prompt);
    const bool w_harmony = is_harmony_assistant_prompt(base_w_prompt);
    const uint32_t w_max_ctx = writer->metadata().max_context_tokens;

    auto build_w_prompt = [&](const std::string& reason_slice) -> std::string {
        if (w_harmony) {
            if (params.reasoning_budget_tokens == 0 || reason_slice.empty()) {
                return base_w_prompt + "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>";
            }
            return base_w_prompt + "<|channel|>analysis<|message|>" + reason_slice +
                   "<|end|><|start|>assistant<|channel|>final<|message|>";
        }
        if (params.reasoning_budget_tokens == 0 || reason_slice.empty()) {
            std::string p = base_w_prompt;
            if (w_opens) p += "</think>\n\n";
            return p;
        }
        if (w_opens) {
            return base_w_prompt + reason_slice + "\n</think>\n\n";
        }
        std::vector<ChatMessage> w_msgs = messages;
        std::string relay_ctx =
            "\n\n---\nUse the verified reasoning notes below to answer the user's request directly and clearly. "
            "Do not repeat internal scratchpad monologue or mention these notes.\n"
            "<reasoning_notes>\n" + reason_slice + "\n</reasoning_notes>";
        if (!w_msgs.empty() && w_msgs.back().role == "user") {
            w_msgs.back().content += relay_ctx;
        } else {
            w_msgs.push_back({"user", relay_ctx, "", {}});
        }
        return writer->format_chat(w_msgs, tools, true);
    };

    std::string w_reason = reasoning_clean;
    std::vector<uint32_t> w_ids = writer->tokenize(build_w_prompt(w_reason), true);
    while (w_ids.size() + 64 >= w_max_ctx && !w_reason.empty()) {
        w_reason = utf8_safe_tail(w_reason, w_reason.size() / 2);
        w_ids = writer->tokenize(build_w_prompt(w_reason), true);
    }

    SamplingParams w_sp = params;
    w_sp.reasoning_budget_tokens = 0;
    w_sp.enable_answer_room = false;
    w_sp.answer_room_tokens = 0;
    w_sp.prompt_opens_think = false;
    merge_stop_sequences(w_sp.stop_sequences, writer->default_stop_sequences());

    StrayThinkStreamFilter filter;
    Utf8StreamBuffer w_utf8;
    GenerationResult w_gen = writer->generate(
        w_ids, w_sp, [&](uint32_t tid, std::string_view piece) -> bool {
            if (cancelled()) {
                aborted = true;
                return false;
            }
            const std::string filtered = filter.feed(piece);
            if (!filtered.empty()) {
                const std::string ready = w_utf8.feed(filtered);
                if (!ready.empty() && !emit(tid, ready)) {
                    aborted = true;
                    return false;
                }
            }
            return true;
        });
    if (!aborted && !cancelled()) {
        const std::string tail = filter.flush();
        if (!tail.empty()) {
            const std::string ready = w_utf8.feed(tail);
            if (!ready.empty()) emit(0u, ready);
        }
    }
    w_utf8.clear();

    combined.stats.prompt_tokens += w_gen.stats.prompt_tokens;
    combined.stats.cached_prompt_tokens += w_gen.stats.cached_prompt_tokens;
    combined.stats.radix_cache_hit = combined.stats.radix_cache_hit || w_gen.stats.radix_cache_hit;
    combined.stats.disk_kv_cache_hit = combined.stats.disk_kv_cache_hit || w_gen.stats.disk_kv_cache_hit;
    combined.stats.prefill_ms += w_gen.stats.prefill_ms;
    combined.stats.decode_ms += w_gen.stats.decode_ms;
    combined.stats.decode_tokens += w_gen.stats.effective_decode_tokens();
    combined.token_ids.insert(combined.token_ids.end(), w_gen.token_ids.begin(), w_gen.token_ids.end());
    combined.stats.completion_tokens = combined.token_ids.size();
    complete_stage_sub(w_gen.stats.prefill_ms, combined.stats.tokens_per_sec());
    combined.finish_reason = (aborted || cancelled()) ? "cancelled" : w_gen.finish_reason;
    return combined;
}

GenerationResult OrchestratedFusionEngine::run_moa(
    const std::vector<ChatMessage>& messages,
    const JsonArray& tools,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    GenerationResult combined;
    combined.stats.mode = InferenceMode::RecGen;
    combined.stats.is_photon = false;
    combined.stats.backend = "fusion:moa";
    combined.stats.architecture = "orchestrated";
    combined.stats.has_decode_tokens = true;

    auto emit = [&](uint32_t tid, std::string_view sv) -> bool {
        if (sv.empty()) return true;
        combined.text.append(sv.data(), sv.size());
        if (on_token) return on_token(tid, sv);
        return true;
    };
    const auto cancelled = [&]() {
        return params.cancel_flag && params.cancel_flag->load(std::memory_order_relaxed);
    };

    const bool show_proposers_in_think = (params.reasoning_budget_tokens != 0);
    if (show_proposers_in_think) {
        if (!emit(0u, "<think>\n")) {
            combined.finish_reason = "cancelled";
            return combined;
        }
    }

    const uint32_t prop_max_toks = (cfg_.moa_proposer_max_tokens > 0)
                                       ? cfg_.moa_proposer_max_tokens
                                       : std::min<uint32_t>(params.max_tokens, 768u);

    std::vector<std::string> drafts;
    drafts.reserve(cfg_.models.size());
    bool aborted = false;

    auto set_active_sub = [&](const std::shared_ptr<InferenceEngine>& eng) {
        int32_t gl = 0;
        bool record_gl = false;
        uint64_t base_reqs = 0;
        if (eng) {
            const EngineTelemetry st = eng->telemetry_snapshot();
            base_reqs = st.total_requests;
            if (st.n_gpu_layers > 0 || !st.is_photon) {
                gl = st.n_gpu_layers;
                record_gl = true;
            }
        }
        std::lock_guard<std::mutex> lk(telem_mtx_);
        active_sub_engine_ = eng;
        cur_turn_stage_base_requests_ = base_reqs;
        if (record_gl) {
            last_gpu_layers_ = gl;
            has_seen_gpu_layers_ = true;
        }
    };
    auto complete_stage_sub = [&](double stage_pf_ms, double cur_dec_tps) {
        std::lock_guard<std::mutex> lk(telem_mtx_);
        if (stage_pf_ms > 0.0) {
            cur_turn_completed_prefill_ms_ += stage_pf_ms;
            last_prefill_ms_ = cur_turn_completed_prefill_ms_;
        }
        if (cur_dec_tps > 0.0) {
            last_decode_tps_ = cur_dec_tps;
        }
        active_sub_engine_.reset();
    };
    {
        std::lock_guard<std::mutex> lk(telem_mtx_);
        active_running_ = true;
        cur_turn_completed_prefill_ms_ = 0.0;
        cur_turn_stage_base_requests_ = 0;
    }
    struct MoaRunGuard {
        const OrchestratedFusionEngine* self;
        const GenerationResult& combined;
        ~MoaRunGuard() {
            std::lock_guard<std::mutex> lk(self->telem_mtx_);
            self->active_running_ = false;
            self->active_sub_engine_.reset();
            self->cur_turn_completed_prefill_ms_ = 0.0;
            self->cur_turn_stage_base_requests_ = 0;
            const double dec_tps = combined.stats.tokens_per_sec();
            if (dec_tps > 0.0) self->last_decode_tps_ = dec_tps;
            const size_t new_prompt_toks =
                (combined.stats.prompt_tokens > combined.stats.cached_prompt_tokens)
                    ? (combined.stats.prompt_tokens - combined.stats.cached_prompt_tokens)
                    : 0;
            if (combined.stats.prefill_ms > 0.0) {
                self->last_prefill_ms_ = combined.stats.prefill_ms;
            }
            if (combined.stats.prefill_ms > 0.0 && new_prompt_toks > 0) {
                self->last_prefill_tps_ =
                    static_cast<double>(new_prompt_toks) * 1000.0 / combined.stats.prefill_ms;
            }
        }
    } run_guard{this, combined};

    for (size_t i = 0; i < cfg_.models.size(); ++i) {
        if (cancelled()) {
            aborted = true;
            break;
        }
        const std::string& p_id = cfg_.models[i];
        std::shared_ptr<InferenceEngine> prop = acquire_fn_(p_id);
        set_active_sub(prop);

        if (show_proposers_in_think) {
            std::string header = (i > 0 ? "\n\n" : "") + std::string("[Proposer ") +
                                 std::to_string(i + 1) + ": " + p_id + "]\n";
            if (!emit(0u, header)) {
                aborted = true;
                break;
            }
        }

        std::string p_prompt = prop->format_chat(messages, {}, true);
        SamplingParams p_sp = params;
        const std::string moa_branch_id = "moa_prop_" + std::to_string(i);
        bool created_moa_branch = false;
        if (prop->metadata().supports_prefix_cache && !prop->metadata().is_photon) {
            const auto base_ids = prop->tokenize(p_prompt, true);
            if (!base_ids.empty() && base_ids.size() + 32 < prop->metadata().max_context_tokens) {
                std::string berr;
                if (prop->kv_branch_create("moa_root", base_ids, &berr) &&
                    prop->kv_branch_fork("moa_root", moa_branch_id, -1, nullptr, &berr)) {
                    p_sp.kv_branch_id = moa_branch_id;
                    created_moa_branch = true;
                }
            }
        }
        p_sp.max_tokens = prop_max_toks;
        p_sp.grammar.clear();
        p_sp.grammar_trigger_patterns.clear();
        p_sp.enable_answer_room = false;
        p_sp.answer_room_tokens = 0;
        p_sp.prompt_opens_think = has_unclosed_think_tag(p_prompt);
        if (p_sp.prompt_opens_think) {
            if (params.reasoning_budget_tokens == 0) {
                apply_thinking_budget_to_formatted_prompt(
                    p_prompt,
                    p_sp,
                    prop->metadata().chat_template_has_think,
                    prop->tokenize("<think></think>", false).size() == 2);
            } else {
                const int32_t cap = static_cast<int32_t>(std::max<uint32_t>(32u, (prop_max_toks * 2u) / 3u));
                if (p_sp.reasoning_budget_tokens < 0 || p_sp.reasoning_budget_tokens > cap) {
                    p_sp.reasoning_budget_tokens = cap;
                }
            }
        }
        const auto p_ids = prop->tokenize(p_prompt, true);
        merge_stop_sequences(p_sp.stop_sequences, prop->default_stop_sequences());

        ThinkTagStripFilter prop_filter;
        Utf8StreamBuffer p_utf8;
        GenerationResult p_gen = prop->generate(
            p_ids, p_sp, [&](uint32_t tid, std::string_view piece) -> bool {
                if (cancelled()) {
                    aborted = true;
                    return false;
                }
                if (show_proposers_in_think) {
                    const std::string clean = prop_filter.feed(piece);
                    if (!clean.empty()) {
                        const std::string ready = p_utf8.feed(clean);
                        if (!ready.empty() && !emit(tid, ready)) {
                            aborted = true;
                            return false;
                        }
                    }
                }
                return true;
            });
        if (!aborted && !cancelled() && show_proposers_in_think) {
            const std::string tail = prop_filter.flush();
            if (!tail.empty()) {
                const std::string ready = p_utf8.feed(tail);
                if (!ready.empty() && !emit(0u, ready)) {
                    aborted = true;
                }
            }
        }
        p_utf8.clear();

        combined.stats.prompt_tokens += p_gen.stats.prompt_tokens;
        combined.stats.cached_prompt_tokens += p_gen.stats.cached_prompt_tokens;
        combined.stats.radix_cache_hit = combined.stats.radix_cache_hit || p_gen.stats.radix_cache_hit;
        combined.stats.disk_kv_cache_hit = combined.stats.disk_kv_cache_hit || p_gen.stats.disk_kv_cache_hit;
        combined.stats.prefill_ms += p_gen.stats.prefill_ms;
        combined.stats.decode_ms += p_gen.stats.decode_ms;
        combined.stats.decode_tokens += p_gen.stats.effective_decode_tokens();
        combined.stats.thinking_tokens += p_gen.stats.completion_tokens;
        combined.token_ids.insert(combined.token_ids.end(), p_gen.token_ids.begin(), p_gen.token_ids.end());
        combined.stats.completion_tokens = combined.token_ids.size();
        complete_stage_sub(p_gen.stats.prefill_ms, combined.stats.tokens_per_sec());

        if (created_moa_branch) {
            prop->kv_branch_delete(moa_branch_id);
        }

        const std::string parse_in = p_sp.prompt_opens_think ? ("<think>" + p_gen.text) : p_gen.text;
        const ParsedAssistantReply parsed = prop->parse_assistant_output(parse_in);
        std::string draft = parsed.content.empty() ? strip_think_tags(p_gen.text) : parsed.content;
        draft.resize(utf8_safe_prefix_len(draft, draft.size()));
        drafts.push_back(std::move(draft));
    }

    if (aborted || cancelled()) {
        combined.finish_reason = "cancelled";
        return combined;
    }

    if (show_proposers_in_think) {
        if (!emit(0u, "\n</think>\n\n")) {
            combined.finish_reason = "cancelled";
            return combined;
        }
    }

    // Build aggregator synthesis prompt
    const std::string agg_id = cfg_.aggregator_model.empty() ? cfg_.models.front() : cfg_.aggregator_model;
    std::shared_ptr<InferenceEngine> agg = acquire_fn_(agg_id);
    set_active_sub(agg);
    const uint32_t agg_max_ctx = agg->metadata().max_context_tokens;

    auto build_agg_messages = [&](size_t per_draft_cap) -> std::vector<ChatMessage> {
        std::ostringstream syn;
        syn << "You are synthesizing responses from multiple models to answer the user's request accurately and clearly.\n"
            << "Evaluate the candidate answers below, fix any errors, and provide one final cohesive response.\n\n";
        for (size_t i = 0; i < drafts.size(); ++i) {
            const size_t len = utf8_safe_prefix_len(drafts[i], per_draft_cap);
            syn << "### Candidate " << (i + 1) << " (" << cfg_.models[i] << ")\n"
                << drafts[i].substr(0, len) << "\n\n";
        }
        std::vector<ChatMessage> agg_msgs = messages;
        if (!agg_msgs.empty() && agg_msgs.back().role == "user") {
            agg_msgs.back().content += "\n\n---\n" + syn.str();
        } else {
            agg_msgs.push_back({"user", syn.str(), "", {}});
        }
        return agg_msgs;
    };

    size_t per_draft_cap = 4096;
    std::string agg_prompt = agg->format_chat(build_agg_messages(per_draft_cap), tools, true);
    if (is_harmony_assistant_prompt(agg_prompt)) {
        agg_prompt += "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>";
    } else if (has_unclosed_think_tag(agg_prompt)) {
        agg_prompt += "</think>\n\n";
    }
    std::vector<uint32_t> agg_ids = agg->tokenize(agg_prompt, true);
    while (agg_ids.size() + 64 >= agg_max_ctx && per_draft_cap > 128) {
        per_draft_cap /= 2;
        agg_prompt = agg->format_chat(build_agg_messages(per_draft_cap), tools, true);
        if (is_harmony_assistant_prompt(agg_prompt)) {
            agg_prompt += "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>";
        } else if (has_unclosed_think_tag(agg_prompt)) {
            agg_prompt += "</think>\n\n";
        }
        agg_ids = agg->tokenize(agg_prompt, true);
    }

    SamplingParams agg_sp = params;
    agg_sp.reasoning_budget_tokens = 0;
    agg_sp.enable_answer_room = false;
    agg_sp.answer_room_tokens = 0;
    agg_sp.prompt_opens_think = false;
    merge_stop_sequences(agg_sp.stop_sequences, agg->default_stop_sequences());

    StrayThinkStreamFilter filter;
    Utf8StreamBuffer a_utf8;
    GenerationResult agg_gen = agg->generate(
        agg_ids, agg_sp, [&](uint32_t tid, std::string_view piece) -> bool {
            if (cancelled()) {
                aborted = true;
                return false;
            }
            const std::string clean = filter.feed(piece);
            if (!clean.empty()) {
                const std::string ready = a_utf8.feed(clean);
                if (!ready.empty() && !emit(tid, ready)) {
                    aborted = true;
                    return false;
                }
            }
            return true;
        });
    if (!aborted && !cancelled()) {
        const std::string tail = filter.flush();
        if (!tail.empty()) {
            const std::string ready = a_utf8.feed(tail);
            if (!ready.empty()) emit(0u, ready);
        }
    }
    a_utf8.clear();

    combined.stats.prompt_tokens += agg_gen.stats.prompt_tokens;
    combined.stats.cached_prompt_tokens += agg_gen.stats.cached_prompt_tokens;
    combined.stats.radix_cache_hit = combined.stats.radix_cache_hit || agg_gen.stats.radix_cache_hit;
    combined.stats.disk_kv_cache_hit = combined.stats.disk_kv_cache_hit || agg_gen.stats.disk_kv_cache_hit;
    combined.stats.prefill_ms += agg_gen.stats.prefill_ms;
    combined.stats.decode_ms += agg_gen.stats.decode_ms;
    combined.stats.decode_tokens += agg_gen.stats.effective_decode_tokens();
    combined.token_ids.insert(combined.token_ids.end(), agg_gen.token_ids.begin(), agg_gen.token_ids.end());
    combined.stats.completion_tokens = combined.token_ids.size();
    complete_stage_sub(agg_gen.stats.prefill_ms, combined.stats.tokens_per_sec());
    combined.finish_reason = (aborted || cancelled()) ? "cancelled" : agg_gen.finish_reason;
    return combined;
}

// ------------------------- Factory Helpers -------------------------

std::shared_ptr<InferenceEngine> create_registry_fusion_engine(
    ModelRegistry& registry,
    const FusionConfig& cfg,
    const EngineLoadOptions& base_load_opts) {
    if (cfg.mode == FusionMode::WeightMerge) {
        std::vector<std::string> paths;
        paths.reserve(cfg.models.size());
        for (const auto& id : cfg.models) {
            RegisteredModelInfo info;
            if (registry.get_model_info(id, info)) {
                paths.push_back(info.path);
            } else {
                paths.push_back(id);
            }
        }
        EngineLoadOptions opts = base_load_opts;
        opts.weight_merge_sources = std::move(paths);
        opts.weight_merge_weights = cfg.weights;
        opts.weight_merge_method = cfg.merge_method;
        opts.weight_merge_slerp_t = cfg.slerp_t;
        opts.weight_merge_slerp_t_explicit = cfg.slerp_t_explicit;
        if (!cfg.dense_quant.empty()) opts.dense_quant = cfg.dense_quant;
        if (!cfg.moe_quant.empty()) opts.moe_quant = cfg.moe_quant;
        opts.model_alias = build_auto_fusion_alias(cfg);
        std::shared_ptr<InferenceEngine> merged;
        registry.run_with_load_progress(opts.model_alias, [&]() {
            merged.reset(load_engine(opts.weight_merge_sources.front(), opts).release());
        });
        return merged;
    }

    if (cfg.mode == FusionMode::LogitEnsemble || cfg.mode == FusionMode::ProxyTuning) {
        registry.ensure_min_loaded_capacity(cfg.models.size());
        std::vector<std::shared_ptr<InferenceEngine>> engines;
        engines.reserve(cfg.models.size());
        for (const auto& id : cfg.models) {
            engines.push_back(registry.acquire(id));
        }
        return std::make_shared<LogitFusionEngine>(cfg, std::move(engines));
    }

    if (cfg.mode == FusionMode::ThinkRelay || cfg.mode == FusionMode::MoA) {
        ModelMetadata hint;
        RegisteredModelInfo info;
        if (registry.get_model_info(cfg.models.front(), info)) {
            hint = info.meta;
        }
        if (cfg.mode == FusionMode::MoA && !cfg.aggregator_model.empty()) {
            RegisteredModelInfo agg_info;
            if (!registry.get_model_info(cfg.aggregator_model, agg_info)) {
                throw ModelNotFoundError("Aggregator model not found: " + cfg.aggregator_model);
            }
        }
        for (const auto& m : cfg.models) {
            if (!registry.has_model(m)) {
                throw ModelNotFoundError("Model not found: " + m);
            }
        }
        return std::make_shared<OrchestratedFusionEngine>(
            cfg,
            [&registry](const std::string& id) { return registry.acquire(id); },
            hint);
    }

    throw std::runtime_error("Cannot create fusion engine for mode 'none'");
}

std::shared_ptr<InferenceEngine> create_standalone_fusion_engine(
    const FusionConfig& cfg,
    const EngineLoadOptions& base_load_opts) {
    if (cfg.mode == FusionMode::WeightMerge) {
        EngineLoadOptions opts = base_load_opts;
        opts.weight_merge_sources = cfg.models;
        opts.weight_merge_weights = cfg.weights;
        opts.weight_merge_method = cfg.merge_method;
        opts.weight_merge_slerp_t = cfg.slerp_t;
        opts.weight_merge_slerp_t_explicit = cfg.slerp_t_explicit;
        if (!cfg.dense_quant.empty()) opts.dense_quant = cfg.dense_quant;
        if (!cfg.moe_quant.empty()) opts.moe_quant = cfg.moe_quant;
        opts.model_alias = build_auto_fusion_alias(cfg);
        return std::shared_ptr<InferenceEngine>(load_engine(opts.weight_merge_sources.front(), opts).release());
    }

    std::vector<std::string> to_load = cfg.models;
    if (cfg.mode == FusionMode::MoA && !cfg.aggregator_model.empty() &&
        std::find(to_load.begin(), to_load.end(), cfg.aggregator_model) == to_load.end()) {
        to_load.push_back(cfg.aggregator_model);
    }

    std::vector<std::pair<std::string, std::shared_ptr<InferenceEngine>>> loaded;
    loaded.reserve(to_load.size());
    for (const auto& path : to_load) {
        EngineLoadOptions opts = base_load_opts;
        opts.model_alias.clear();
        std::shared_ptr<InferenceEngine> eng(load_engine(path, opts).release());
        loaded.emplace_back(path, std::move(eng));
    }

    if (cfg.mode == FusionMode::LogitEnsemble || cfg.mode == FusionMode::ProxyTuning) {
        std::vector<std::shared_ptr<InferenceEngine>> engs;
        engs.reserve(cfg.models.size());
        for (const auto& p : cfg.models) {
            for (const auto& [lp, le] : loaded) {
                if (lp == p) {
                    engs.push_back(le);
                    break;
                }
            }
        }
        return std::make_shared<LogitFusionEngine>(cfg, std::move(engs));
    }

    if (cfg.mode == FusionMode::ThinkRelay || cfg.mode == FusionMode::MoA) {
        auto lookup = [loaded](const std::string& id) -> std::shared_ptr<InferenceEngine> {
            for (const auto& [lp, le] : loaded) {
                if (lp == id || le->metadata().model_name == id) return le;
            }
            throw ModelNotFoundError("Model not loaded: " + id);
        };
        return std::make_shared<OrchestratedFusionEngine>(
            cfg, lookup, loaded.front().second->metadata());
    }

    throw std::runtime_error("Cannot create fusion engine for mode 'none'");
}

} // namespace phollama
