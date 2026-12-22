#include "phollama/imatrix.hpp"

#include "phollama/json.hpp"
#include "phollama/pull.hpp"

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "ggml.h"
#include "gguf.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace phollama {

namespace {

// GGML type wire codes (verified against ggml.h when PHOLLAMA_HAS_LLAMACPP is defined)
constexpr uint32_t kImatTypeQ4_0    = 2;
constexpr uint32_t kImatTypeQ2_K    = 10;
constexpr uint32_t kImatTypeQ3_K    = 11;
constexpr uint32_t kImatTypeIQ2_XS  = 17;
constexpr uint32_t kImatTypeIQ3_XXS = 18;
constexpr uint32_t kImatTypeIQ2_S   = 22;

#if defined(PHOLLAMA_HAS_LLAMACPP)
static_assert(kImatTypeQ4_0    == static_cast<uint32_t>(GGML_TYPE_Q4_0), "GGML_TYPE_Q4_0 mismatch");
static_assert(kImatTypeQ2_K    == static_cast<uint32_t>(GGML_TYPE_Q2_K), "GGML_TYPE_Q2_K mismatch");
static_assert(kImatTypeQ3_K    == static_cast<uint32_t>(GGML_TYPE_Q3_K), "GGML_TYPE_Q3_K mismatch");
static_assert(kImatTypeIQ2_XS  == static_cast<uint32_t>(GGML_TYPE_IQ2_XS), "GGML_TYPE_IQ2_XS mismatch");
static_assert(kImatTypeIQ3_XXS == static_cast<uint32_t>(GGML_TYPE_IQ3_XXS), "GGML_TYPE_IQ3_XXS mismatch");
static_assert(kImatTypeIQ2_S   == static_cast<uint32_t>(GGML_TYPE_IQ2_S), "GGML_TYPE_IQ2_S mismatch");
#endif

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    return to_lower_ascii(s.substr(s.size() - suffix.size())) == to_lower_ascii(suffix);
}

bool remove_suffix(std::string& s, std::string_view suffix) {
    if (!ends_with(s, suffix)) return false;
    s.resize(s.size() - suffix.size());
    return true;
}

void fnv1a_mix_bytes(uint64_t& h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001b3ULL;
    }
}

void fnv1a_mix_u64(uint64_t& h, uint64_t v) {
    fnv1a_mix_bytes(h, &v, sizeof(v));
}

void fnv1a_mix_f32(uint64_t& h, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    fnv1a_mix_bytes(h, &bits, sizeof(bits));
}

void fnv1a_mix_str(uint64_t& h, std::string_view s) {
    fnv1a_mix_u64(h, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
        fnv1a_mix_bytes(h, s.data(), s.size());
    }
}

bool is_remote_or_url_spec(std::string_view s) {
    return s.starts_with("http://") || s.starts_with("https://") ||
           s.starts_with("hf://") || s.starts_with("hf:") ||
           s.starts_with("file://");
}

std::string default_imatrix_cache_dir() {
    if (const char* env_dir = std::getenv("PHOLLAMA_IMATRIX_CACHE_DIR")) {
        if (env_dir[0] != '\0') return std::string(env_dir);
    }
#if defined(_WIN32)
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home && home[0] != '\0') {
        return (std::filesystem::path(home) / ".cache" / "phollama" / "imatrix").string();
    }
    return ".cache/phollama/imatrix";
}

bool is_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    std::string low = to_lower_ascii(v);
    return low == "1" || low == "true" || low == "on" || low == "yes";
}

bool load_profile_json_text(std::string_view text,
                            const std::string& path_label,
                            SensitivityProfile& prof_out,
                            std::unordered_map<std::string, ImatrixEntry>* entries_out,
                            std::string* err) {
    try {
        JsonValue root = JsonValue::parse(text);
        if (!root.is_object()) {
            if (err) *err = "Sensitivity profile JSON root must be an object: " + path_label;
            return false;
        }
        if (root.contains("profile_id") && root.at_or_null("profile_id").is_string()) {
            prof_out.profile_id = root.at_or_null("profile_id").as_string();
        } else if (prof_out.profile_id.empty()) {
            prof_out.profile_id = std::filesystem::path(path_label).stem().string();
        }
        if (root.contains("arch") && root.at_or_null("arch").is_string()) {
            prof_out.arch = root.at_or_null("arch").as_string();
        }
        if (root.contains("version") && root.at_or_null("version").is_number()) {
            prof_out.version = static_cast<uint32_t>(std::max<int64_t>(1, root.at_or_null("version").as_int(1)));
        }
        if (root.contains("n_layers_ref") && root.at_or_null("n_layers_ref").is_number()) {
            prof_out.n_layers_ref = static_cast<uint32_t>(std::max<int64_t>(0, root.at_or_null("n_layers_ref").as_int(0)));
        }
        if (root.contains("depth_knots") && root.at_or_null("depth_knots").is_array()) {
            std::vector<std::pair<float, float>> knots;
            for (const auto& kv : root.at_or_null("depth_knots").as_array()) {
                if (kv.is_array() && kv.as_array().size() >= 2) {
                    const float u = static_cast<float>(kv.as_array()[0].as_double(0.0));
                    const float m = static_cast<float>(kv.as_array()[1].as_double(1.0));
                    if (!std::isfinite(u) || !std::isfinite(m) || m <= 0.0f) {
                        if (err) *err = "Invalid depth_knots entry in " + path_label;
                        return false;
                    }
                    knots.emplace_back(std::clamp(u, 0.0f, 1.0f), m);
                }
            }
            if (!knots.empty()) {
                std::sort(knots.begin(), knots.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                prof_out.depth_knots = std::move(knots);
            }
        }
        auto read_pos_mult = [&](const char* key, float& dst) {
            if (root.contains(key) && root.at_or_null(key).is_number()) {
                const float v = static_cast<float>(root.at_or_null(key).as_double(dst));
                if (std::isfinite(v) && v > 0.0f) dst = v;
            }
        };
        read_pos_mult("full_attn_layer_mult", prof_out.full_attn_layer_mult);
        read_pos_mult("down_proj_mult", prof_out.down_proj_mult);
        read_pos_mult("gate_proj_mult", prof_out.gate_proj_mult);
        read_pos_mult("up_proj_mult", prof_out.up_proj_mult);
        read_pos_mult("gate_up_proj_mult", prof_out.gate_up_proj_mult);
        if (root.contains("remote_url") && root.at_or_null("remote_url").is_string()) {
            prof_out.remote_url = root.at_or_null("remote_url").as_string();
        }
        if (root.contains("tensor_scores") && root.at_or_null("tensor_scores").is_object()) {
            for (const auto& [k, v] : root.at_or_null("tensor_scores").as_object()) {
                if (!v.is_number()) continue;
                const float sc = static_cast<float>(v.as_double(1.0));
                if (!std::isfinite(sc) || sc <= 0.0f) {
                    if (err) *err = "Non-finite or non-positive tensor_scores value for " + k;
                    return false;
                }
                prof_out.tensor_scores[k] = sc;
            }
        }
        if (entries_out && root.contains("channel_weights") && root.at_or_null("channel_weights").is_object()) {
            for (const auto& [k, v] : root.at_or_null("channel_weights").as_object()) {
                if (!v.is_array()) continue;
                ImatrixEntry ent;
                ent.values.reserve(v.as_array().size());
                for (const auto& elem : v.as_array()) {
                    if (!elem.is_number()) continue;
                    const float fv = static_cast<float>(elem.as_double(1.0));
                    if (!std::isfinite(fv)) {
                        if (err) *err = "Non-finite channel_weights value for " + k;
                        return false;
                    }
                    ent.values.push_back(fv > 0.0f ? fv : 1e-6f);
                }
                if (!ent.values.empty()) {
                    ent.n_counts = 1;
                    (*entries_out)[k] = std::move(ent);
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        if (err) *err = std::string("Failed parsing sensitivity profile JSON '") + path_label + "': " + e.what();
        return false;
    }
}

bool load_imatrix_legacy_dat(const std::string& path,
                             uint64_t file_size,
                             ImatrixBundle& out,
                             std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "Failed to open imatrix file: " + path;
        return false;
    }
    int32_t n_entries = 0;
    in.read(reinterpret_cast<char*>(&n_entries), sizeof(n_entries));
    if (!in || n_entries < 1 || n_entries > 1000000) {
        if (err) *err = "Invalid legacy imatrix entry count in: " + path;
        return false;
    }

    uint64_t pos = sizeof(int32_t);
    for (int32_t i = 0; i < n_entries; ++i) {
        int32_t name_len = 0;
        if (pos + sizeof(int32_t) > file_size) {
            if (err) *err = "Truncated legacy imatrix entry name length in: " + path;
            return false;
        }
        in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        pos += sizeof(int32_t);
        if (!in || name_len < 1 || name_len > 65536 || pos + static_cast<uint64_t>(name_len) > file_size) {
            if (err) *err = "Invalid legacy imatrix entry name length in: " + path;
            return false;
        }
        std::string name(static_cast<size_t>(name_len), '\0');
        in.read(name.data(), name_len);
        pos += static_cast<uint64_t>(name_len);
        if (!in) {
            if (err) *err = "Truncated legacy imatrix entry name in: " + path;
            return false;
        }

        int32_t ncall = 0;
        int32_t nval = 0;
        if (pos + 2ULL * sizeof(int32_t) > file_size) {
            if (err) *err = "Truncated legacy imatrix entry header for " + name;
            return false;
        }
        in.read(reinterpret_cast<char*>(&ncall), sizeof(ncall));
        in.read(reinterpret_cast<char*>(&nval), sizeof(nval));
        pos += 2ULL * sizeof(int32_t);
        if (!in || nval < 1 || nval > 268435456) {
            if (err) *err = "Invalid legacy imatrix nval for " + name;
            return false;
        }
        const uint64_t data_bytes = static_cast<uint64_t>(nval) * sizeof(float);
        if (pos + data_bytes > file_size) {
            if (err) *err = "Truncated legacy imatrix values for " + name;
            return false;
        }

        ImatrixEntry ent;
        ent.values.resize(static_cast<size_t>(nval));
        in.read(reinterpret_cast<char*>(ent.values.data()), static_cast<std::streamsize>(data_bytes));
        pos += data_bytes;
        if (!in) {
            if (err) *err = "Failed reading legacy imatrix values for " + name;
            return false;
        }

        const float inv_count = (ncall > 0) ? (1.0f / static_cast<float>(ncall)) : 1.0f;
        for (float& v : ent.values) {
            if (!std::isfinite(v)) {
                if (err) *err = "Non-finite value in legacy imatrix for " + name;
                return false;
            }
            v *= inv_count;
            if (v <= 0.0f) v = 1e-6f;
        }
        ent.n_counts = ncall;
        out.entries[std::move(name)] = std::move(ent);
    }

    // Optional trailing chunk count and dataset string.
    if (pos + sizeof(int32_t) <= file_size) {
        int32_t n_calls = 0;
        in.read(reinterpret_cast<char*>(&n_calls), sizeof(n_calls));
        if (in) {
            pos += sizeof(int32_t);
            if (n_calls >= 0) out.chunk_count = n_calls;
            if (pos + sizeof(int32_t) <= file_size) {
                int32_t ds_len = 0;
                in.read(reinterpret_cast<char*>(&ds_len), sizeof(ds_len));
                if (in && ds_len > 0 && ds_len <= 65536 &&
                    pos + sizeof(int32_t) + static_cast<uint64_t>(ds_len) <= file_size) {
                    std::string ds(static_cast<size_t>(ds_len), '\0');
                    in.read(ds.data(), ds_len);
                    if (in) out.datasets.push_back(std::move(ds));
                }
            }
        }
    }

    out.source_kind = ImatrixSourceKind::ExternalDat;
    out.source_label = path;
    out.fingerprint_u64 = compute_imatrix_fingerprint(out);
    return true;
}

bool load_imatrix_gguf(const std::string& path, ImatrixBundle& out, std::string* err) {
#if !defined(PHOLLAMA_HAS_LLAMACPP)
    (void)path;
    (void)out;
    if (err) *err = "GGUF imatrix loading requires PHOLLAMA_HAS_LLAMACPP";
    return false;
#else
    struct ggml_context* ctx = nullptr;
    struct gguf_init_params params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context* gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) {
        if (err) *err = "Failed to parse GGUF imatrix file: " + path;
        return false;
    }
    struct Guard {
        struct gguf_context* g = nullptr;
        struct ggml_context* c = nullptr;
        ~Guard() {
            if (g) gguf_free(g);
            if (c) ggml_free(c);
        }
    } guard{gctx, ctx};

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    if (n_tensors < 1 || !ctx) {
        if (err) *err = "No imatrix tensor entries in GGUF file: " + path;
        return false;
    }

    const int64_t ds_key = gguf_find_key(gctx, "imatrix.datasets");
    if (ds_key != -1 && gguf_get_kv_type(gctx, ds_key) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(gctx, ds_key) == GGUF_TYPE_STRING) {
        const size_t n = gguf_get_arr_n(gctx, ds_key);
        for (size_t i = 0; i < n; ++i) {
            out.datasets.emplace_back(gguf_get_arr_str(gctx, ds_key, i));
        }
    }
    const int64_t cc_key = gguf_find_key(gctx, "imatrix.chunk_count");
    if (cc_key != -1) {
        out.chunk_count = static_cast<int32_t>(gguf_get_val_u32(gctx, cc_key));
    }
    const int64_t cs_key = gguf_find_key(gctx, "imatrix.chunk_size");
    if (cs_key != -1) {
        out.chunk_size = static_cast<int32_t>(gguf_get_val_u32(gctx, cs_key));
    }

    struct Group {
        const struct ggml_tensor* in_sum = nullptr;
        const struct ggml_tensor* in_sum2 = nullptr;
        const struct ggml_tensor* counts = nullptr;
        const struct ggml_tensor* stats = nullptr;
    };
    std::map<std::string, Group> groups;
    for (struct ggml_tensor* cur = ggml_get_first_tensor(ctx); cur != nullptr;
         cur = ggml_get_next_tensor(ctx, cur)) {
        std::string name = ggml_get_name(cur);
        if (name.empty()) continue;
        if (remove_suffix(name, ".in_sum")) {
            groups[std::move(name)].in_sum = cur;
        } else if (remove_suffix(name, ".in_sum2")) {
            groups[std::move(name)].in_sum2 = cur;
        } else if (remove_suffix(name, ".counts")) {
            groups[std::move(name)].counts = cur;
        } else if (remove_suffix(name, ".stats")) {
            groups[std::move(name)].stats = cur;
        }
    }

    if (groups.empty()) {
        if (err) *err = "GGUF file contains no .in_sum2/.counts imatrix tensors: " + path;
        return false;
    }

    for (const auto& [base_name, gr] : groups) {
        if (!gr.in_sum2 || !gr.counts) {
            if (err) *err = "Mismatched imatrix sums/counts for " + base_name;
            return false;
        }
        if (gr.in_sum2->type != GGML_TYPE_F32 || gr.counts->type != GGML_TYPE_F32) {
            if (err) *err = "GGUF imatrix tensors must be F32 for " + base_name;
            return false;
        }
        const int64_t nval = ggml_nelements(gr.in_sum2);
        const int64_t ncounts = ggml_nelements(gr.counts);
        if (nval <= 0 || ncounts <= 0 || (nval % ncounts) != 0) {
            if (err) *err = "Invalid imatrix tensor dimensions for " + base_name;
            return false;
        }
        if (gr.in_sum && (gr.in_sum->type != GGML_TYPE_F32 || ggml_nelements(gr.in_sum) != nval)) {
            if (err) *err = "Mismatched .in_sum tensor for " + base_name;
            return false;
        }

        const int64_t ne0 = nval / ncounts;
        const auto* sum2_ptr = static_cast<const float*>(gr.in_sum2->data);
        const auto* cnt_ptr = static_cast<const float*>(gr.counts->data);

        ImatrixEntry ent;
        ent.values.resize(static_cast<size_t>(nval));
        ent.n_counts = ncounts;

        for (int64_t j = 0; j < ncounts; ++j) {
            const float cnt = cnt_ptr[j];
            if (!std::isfinite(cnt)) {
                if (err) *err = "Non-finite count in GGUF imatrix for " + base_name;
                return false;
            }
            for (int64_t i = 0; i < ne0; ++i) {
                const float s2 = sum2_ptr[j * ne0 + i];
                if (!std::isfinite(s2)) {
                    if (err) *err = "Non-finite .in_sum2 value in GGUF imatrix for " + base_name;
                    return false;
                }
                float val = (cnt > 0.0f) ? (s2 / cnt) : 1.0f;
                if (!std::isfinite(val)) {
                    if (err) *err = "Normalized imatrix value overflow for " + base_name;
                    return false;
                }
                if (val <= 0.0f) val = 1e-6f;
                ent.values[static_cast<size_t>(j * ne0 + i)] = val;
            }
        }

        if (gr.in_sum) {
            const auto* sum_ptr = static_cast<const float*>(gr.in_sum->data);
            ent.activations.resize(static_cast<size_t>(nval));
            for (int64_t j = 0; j < ncounts; ++j) {
                const float cnt = cnt_ptr[j];
                for (int64_t i = 0; i < ne0; ++i) {
                    const float sv = sum_ptr[j * ne0 + i];
                    if (!std::isfinite(sv)) {
                        if (err) *err = "Non-finite .in_sum value in GGUF imatrix for " + base_name;
                        return false;
                    }
                    ent.activations[static_cast<size_t>(j * ne0 + i)] = (cnt > 0.0f) ? (sv / cnt) : 0.0f;
                }
            }
        }

        if (gr.stats && gr.stats->type == GGML_TYPE_F32) {
            const int64_t n_stats = ggml_nelements(gr.stats);
            const auto* st_ptr = static_cast<const float*>(gr.stats->data);
            ent.stats.resize(static_cast<size_t>(n_stats));
            for (int64_t i = 0; i < n_stats; ++i) {
                ent.stats[static_cast<size_t>(i)] = st_ptr[i];
            }
        }

        out.entries[base_name] = std::move(ent);
    }

    out.source_kind = ImatrixSourceKind::ExternalGguf;
    out.source_label = path;
    out.fingerprint_u64 = compute_imatrix_fingerprint(out);
    return true;
#endif
}

const ImatrixEntry* find_entry_exact_or_weight(const ImatrixBundle& bundle,
                                               const std::string& gguf_name) {
    auto it = bundle.entries.find(gguf_name);
    if (it != bundle.entries.end()) return &it->second;
    if (ends_with(gguf_name, ".weight")) {
        std::string alt = gguf_name.substr(0, gguf_name.size() - 7);
        it = bundle.entries.find(alt);
        if (it != bundle.entries.end()) return &it->second;
    } else {
        it = bundle.entries.find(gguf_name + ".weight");
        if (it != bundle.entries.end()) return &it->second;
    }
    return nullptr;
}

const float* slice_entry_for_expert(const ImatrixEntry& ent,
                                    size_t n_cols,
                                    size_t n_experts,
                                    size_t expert_idx,
                                    bool* is_per_expert_out) {
    if (n_cols == 0 || n_experts == 0) return nullptr;
    if (ent.values.size() == n_experts * n_cols && expert_idx < n_experts) {
        if (is_per_expert_out) *is_per_expert_out = true;
        return ent.values.data() + expert_idx * n_cols;
    }
    if (ent.values.size() == n_cols) {
        if (is_per_expert_out) *is_per_expert_out = false;
        return ent.values.data();
    }
    return nullptr;
}

std::string sanitize_cache_filename(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "imatrix.gguf";
    return out;
}

std::string fetch_remote_imatrix_to_cache(const std::string& spec,
                                          const std::string& cache_dir,
                                          std::string* err) {
    if (!has_pull_support()) {
        if (err) *err = "Remote imatrix fetch requires libcurl (PHOLLAMA_HAS_CURL)";
        return "";
    }
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    std::string fname;
    try {
        ParsedPullSpec parsed = parse_pull_spec(spec);
        if (!parsed.hf_filename.empty()) {
            fname = std::filesystem::path(parsed.hf_filename).filename().string();
        } else if (parsed.is_direct_url) {
            std::string clean = parsed.direct_url;
            const size_t q = clean.find_first_of("?#");
            if (q != std::string::npos) clean.resize(q);
            fname = std::filesystem::path(clean).filename().string();
        }
    } catch (const std::exception& e) {
        if (err) *err = std::string("Invalid remote imatrix spec '") + spec + "': " + e.what();
        return "";
    }
    fname = sanitize_cache_filename(fname);
    const std::string dest = (std::filesystem::path(cache_dir) / fname).string();
    if (std::filesystem::is_regular_file(dest, ec) && std::filesystem::file_size(dest, ec) > 0) {
        return dest;
    }
    try {
        PullOptions po;
        po.models_dir = cache_dir;
        po.output_path = dest;
        po.verify_magic = false;
        PullResult res = pull_model(spec, po);
        return res.saved_path;
    } catch (const std::exception& e) {
        if (err) *err = std::string("Failed downloading imatrix '") + spec + "': " + e.what();
        return "";
    }
}

struct QuantCandidate {
    uint32_t ggml_type;
    size_t blck_size;
    size_t bytes_per_blck;
    double bpw;
    double base_distortion;
};

size_t compute_tensor_bytes_for_candidate(const MoeTensorAllocSpec& spec, const QuantCandidate& c) {
    if (spec.n_cols == 0 || (spec.n_cols % c.blck_size) != 0) return 0;
    const uint64_t row_bytes = static_cast<uint64_t>(spec.n_cols / c.blck_size) * c.bytes_per_blck;
    const uint64_t rows = (spec.n_rows_total > 0)
        ? static_cast<uint64_t>(spec.n_rows_total)
        : (spec.n_elements / static_cast<uint64_t>(spec.n_cols));
    return static_cast<size_t>(rows * row_bytes);
}

double role_multiplier(const SensitivityProfile& prof, MoeProjRole role) {
    switch (role) {
        case MoeProjRole::Down:   return static_cast<double>(prof.down_proj_mult);
        case MoeProjRole::Gate:   return static_cast<double>(prof.gate_proj_mult);
        case MoeProjRole::Up:     return static_cast<double>(prof.up_proj_mult);
        case MoeProjRole::GateUp: return static_cast<double>(prof.gate_up_proj_mult);
    }
    return 1.0;
}

double raw_entry_calibration_score(const ImatrixEntry& ent) {
    if (ent.values.empty()) return 0.0;
    double sum = 0.0;
    double sum_sq = 0.0;
    double max_v = 0.0;
    for (float fv : ent.values) {
        const double v = (std::isfinite(fv) && fv > 0.0f) ? static_cast<double>(fv) : 0.0;
        sum += v;
        sum_sq += v * v;
        if (v > max_v) max_v = v;
    }
    const double n = static_cast<double>(ent.values.size());
    const double mean = sum / n;
    if (mean <= 1e-12) return 0.0;
    const double rms = std::sqrt(sum_sq / n);
    constexpr double kEps = 1e-9;
    return std::log1p(mean) * (rms / (mean + kEps)) * (1.0 + 0.15 * std::log1p(max_v / (mean + kEps)));
}

double median_value(std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    if ((n & 1u) == 1u) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

bool is_calibrated_imatrix_kind(ImatrixSourceKind kind) {
    return kind == ImatrixSourceKind::ExternalGguf || kind == ImatrixSourceKind::ExternalDat;
}

} // namespace

const char* imatrix_source_kind_name(ImatrixSourceKind kind) {
    switch (kind) {
        case ImatrixSourceKind::None:           return "none";
        case ImatrixSourceKind::ExternalGguf:   return "gguf";
        case ImatrixSourceKind::ExternalDat:    return "dat";
        case ImatrixSourceKind::ProfileJson:    return "profile_json";
        case ImatrixSourceKind::BuiltinProfile: return "builtin";
    }
    return "none";
}

uint64_t compute_imatrix_fingerprint(const ImatrixBundle& bundle) {
    if (bundle.source_kind == ImatrixSourceKind::None &&
        !bundle.has_profile &&
        bundle.entries.empty()) {
        return 0;
    }
    uint64_t h = 0xcbf29ce484222325ULL;
    fnv1a_mix_u64(h, static_cast<uint64_t>(bundle.source_kind));
    if (bundle.has_profile) {
        fnv1a_mix_str(h, bundle.profile.profile_id);
        fnv1a_mix_str(h, bundle.profile.arch);
        fnv1a_mix_u64(h, bundle.profile.version);
        fnv1a_mix_f32(h, bundle.profile.full_attn_layer_mult);
        fnv1a_mix_f32(h, bundle.profile.down_proj_mult);
        fnv1a_mix_f32(h, bundle.profile.gate_proj_mult);
        fnv1a_mix_f32(h, bundle.profile.up_proj_mult);
        fnv1a_mix_f32(h, bundle.profile.gate_up_proj_mult);
        fnv1a_mix_u64(h, static_cast<uint64_t>(bundle.profile.depth_knots.size()));
        for (const auto& [u, m] : bundle.profile.depth_knots) {
            fnv1a_mix_f32(h, u);
            fnv1a_mix_f32(h, m);
        }
        std::vector<std::string> skeys;
        skeys.reserve(bundle.profile.tensor_scores.size());
        for (const auto& [k, _] : bundle.profile.tensor_scores) skeys.push_back(k);
        std::sort(skeys.begin(), skeys.end());
        fnv1a_mix_u64(h, static_cast<uint64_t>(skeys.size()));
        for (const auto& k : skeys) {
            fnv1a_mix_str(h, k);
            fnv1a_mix_f32(h, bundle.profile.tensor_scores.at(k));
        }
    }
    std::vector<std::string> ekeys;
    ekeys.reserve(bundle.entries.size());
    for (const auto& [k, _] : bundle.entries) ekeys.push_back(k);
    std::sort(ekeys.begin(), ekeys.end());
    fnv1a_mix_u64(h, static_cast<uint64_t>(ekeys.size()));
    for (const auto& k : ekeys) {
        const auto& ent = bundle.entries.at(k);
        fnv1a_mix_str(h, k);
        fnv1a_mix_u64(h, static_cast<uint64_t>(ent.values.size()));
        if (!ent.values.empty()) {
            fnv1a_mix_bytes(h, ent.values.data(), ent.values.size() * sizeof(float));
        }
    }
    return (h == 0) ? 1ULL : h;
}

bool load_imatrix_file(const std::string& path, ImatrixBundle& out, std::string* err) {
    out = ImatrixBundle{};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        if (err) *err = "Imatrix file not found: " + path;
        return false;
    }
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size == 0) {
        if (err) *err = "Imatrix file is empty or unreadable: " + path;
        return false;
    }

    std::ifstream probe(path, std::ios::binary);
    if (!probe) {
        if (err) *err = "Failed to open imatrix file: " + path;
        return false;
    }
    char head[64] = {};
    const std::streamsize nread = probe.read(head, sizeof(head)).gcount();
    probe.close();

    if (nread >= 4 && std::memcmp(head, "GGUF", 4) == 0) {
        return load_imatrix_gguf(path, out, err);
    }

    bool looks_json = ends_with_ci(path, ".json") || ends_with_ci(path, ".phsp.json");
    if (!looks_json) {
        for (std::streamsize i = 0; i < nread; ++i) {
            const unsigned char c = static_cast<unsigned char>(head[i]);
            if (std::isspace(c)) continue;
            looks_json = (c == '{');
            break;
        }
    }
    if (looks_json) {
        std::ifstream jf(path, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
        SensitivityProfile prof;
        std::unordered_map<std::string, ImatrixEntry> chan_entries;
        if (!load_profile_json_text(text, path, prof, &chan_entries, err)) {
            return false;
        }
        out.profile = std::move(prof);
        out.has_profile = true;
        out.entries = std::move(chan_entries);
        out.source_kind = ImatrixSourceKind::ProfileJson;
        out.source_label = path;
        out.fingerprint_u64 = compute_imatrix_fingerprint(out);
        return true;
    }

    return load_imatrix_legacy_dat(path, file_size, out, err);
}

const float* lookup_imatrix_tensor(const ImatrixBundle& bundle,
                                   const std::string& gguf_name,
                                   size_t n_cols,
                                   size_t n_experts,
                                   size_t expert_idx,
                                   std::vector<float>& scratch_out,
                                   bool* is_per_expert_out) {
    if (bundle.entries.empty() || n_cols == 0 || n_experts == 0) return nullptr;

    if (const ImatrixEntry* direct = find_entry_exact_or_weight(bundle, gguf_name)) {
        if (const float* p = slice_entry_for_expert(*direct, n_cols, n_experts, expert_idx, is_per_expert_out)) {
            return p;
        }
    }

    // Fallback for fused MoE gate_up projections when imatrix stores split gate/up entries.
    const std::string fused_sfx = "ffn_gate_up_exps.weight";
    const std::string fused_sfx_now = "ffn_gate_up_exps";
    std::string prefix;
    if (ends_with(gguf_name, fused_sfx)) {
        prefix = gguf_name.substr(0, gguf_name.size() - fused_sfx.size());
    } else if (ends_with(gguf_name, fused_sfx_now)) {
        prefix = gguf_name.substr(0, gguf_name.size() - fused_sfx_now.size());
    } else {
        return nullptr;
    }

    const ImatrixEntry* g_ent = find_entry_exact_or_weight(bundle, prefix + "ffn_gate_exps.weight");
    const ImatrixEntry* u_ent = find_entry_exact_or_weight(bundle, prefix + "ffn_up_exps.weight");
    bool g_pe = false;
    bool u_pe = false;
    const float* g_ptr = g_ent ? slice_entry_for_expert(*g_ent, n_cols, n_experts, expert_idx, &g_pe) : nullptr;
    const float* u_ptr = u_ent ? slice_entry_for_expert(*u_ent, n_cols, n_experts, expert_idx, &u_pe) : nullptr;

    if (g_ptr && u_ptr) {
        scratch_out.resize(n_cols);
        for (size_t i = 0; i < n_cols; ++i) {
            scratch_out[i] = 0.5f * (g_ptr[i] + u_ptr[i]);
        }
        if (is_per_expert_out) *is_per_expert_out = (g_pe || u_pe);
        return scratch_out.data();
    }
    if (g_ptr) {
        if (is_per_expert_out) *is_per_expert_out = g_pe;
        return g_ptr;
    }
    if (u_ptr) {
        if (is_per_expert_out) *is_per_expert_out = u_pe;
        return u_ptr;
    }
    return nullptr;
}

void compute_weight_channel_imatrix(const float* f32_weights,
                                    size_t n_rows,
                                    size_t n_cols,
                                    std::vector<float>& out) {
    out.assign(n_cols, 1.0f);
    if (!f32_weights || n_rows == 0 || n_cols == 0) return;

    std::vector<double> col_sq(n_cols, 0.0);
    for (size_t r = 0; r < n_rows; ++r) {
        const float* row = f32_weights + r * n_cols;
        for (size_t c = 0; c < n_cols; ++c) {
            const double w = static_cast<double>(row[c]);
            col_sq[c] += w * w;
        }
    }
    const double inv_r = 1.0 / static_cast<double>(n_rows);
    double sum_s = 0.0;
    for (size_t c = 0; c < n_cols; ++c) {
        col_sq[c] *= inv_r;
        sum_s += col_sq[c];
    }
    const double mean_s = sum_s / static_cast<double>(n_cols);
    if (!std::isfinite(mean_s) || mean_s <= 1e-20) {
        return;
    }
    const double denom = mean_s + 1e-12;
    for (size_t c = 0; c < n_cols; ++c) {
        const double val = 0.5 + 0.5 * (col_sq[c] / denom);
        out[c] = static_cast<float>(std::clamp(val, 0.5, 4.0));
    }
}

std::vector<std::string> list_builtin_sensitivity_profiles() {
    return {
        "qwen4-35b-a3b",
        "deepseek-v4.1-flash",
        "nemochonk-nano-95b-a7b",
        "qwen3-moe",
        "generic-moe",
    };
}

SensitivityProfile get_builtin_sensitivity_profile(std::string_view arch,
                                                   std::string_view model_name,
                                                   std::string_view override_id) {
    const std::string ov = to_lower_ascii(override_id);
    const std::string al = to_lower_ascii(arch);
    const std::string ml = to_lower_ascii(model_name);

    auto make_qwen4 = []() {
        SensitivityProfile p;
        p.profile_id = "qwen4-35b-a3b";
        p.arch = "qwen4exp";
        p.n_layers_ref = 40;
        p.depth_knots = {
            {0.00f, 1.45f},
            {0.10f, 1.18f},
            {0.25f, 0.85f},
            {0.50f, 0.78f},
            {0.75f, 0.86f},
            {0.90f, 1.15f},
            {1.00f, 1.48f},
        };
        p.full_attn_layer_mult = 1.22f;
        p.down_proj_mult = 1.48f;
        p.gate_proj_mult = 1.02f;
        p.up_proj_mult = 0.90f;
        p.gate_up_proj_mult = 1.00f;
        return p;
    };
    auto make_deepseek41 = []() {
        SensitivityProfile p;
        p.profile_id = "deepseek-v4.1-flash";
        p.arch = "deepseek41";
        p.n_layers_ref = 61;
        p.depth_knots = {
            {0.00f, 1.50f},
            {0.08f, 1.22f},
            {0.20f, 0.84f},
            {0.50f, 0.74f},
            {0.80f, 0.84f},
            {0.92f, 1.20f},
            {1.00f, 1.50f},
        };
        p.full_attn_layer_mult = 1.12f;
        p.down_proj_mult = 1.52f;
        p.gate_proj_mult = 1.05f;
        p.up_proj_mult = 0.88f;
        p.gate_up_proj_mult = 1.00f;
        return p;
    };
    auto make_nemochonk = []() {
        SensitivityProfile p;
        p.profile_id = "nemochonk-nano-95b-a7b";
        p.arch = "nemochonk";
        p.n_layers_ref = 52;
        p.depth_knots = {
            {0.00f, 1.42f},
            {0.12f, 1.15f},
            {0.28f, 0.84f},
            {0.55f, 0.78f},
            {0.82f, 0.90f},
            {0.94f, 1.22f},
            {1.00f, 1.46f},
        };
        p.full_attn_layer_mult = 1.28f;
        p.down_proj_mult = 1.46f;
        p.gate_proj_mult = 1.00f;
        p.up_proj_mult = 0.92f;
        p.gate_up_proj_mult = 1.00f;
        return p;
    };
    auto make_qwen3_moe = []() {
        SensitivityProfile p;
        p.profile_id = "qwen3-moe";
        p.arch = "qwen3moe";
        p.n_layers_ref = 48;
        p.depth_knots = {
            {0.00f, 1.40f},
            {0.12f, 1.14f},
            {0.30f, 0.86f},
            {0.55f, 0.80f},
            {0.80f, 0.88f},
            {0.92f, 1.16f},
            {1.00f, 1.42f},
        };
        p.full_attn_layer_mult = 1.18f;
        p.down_proj_mult = 1.45f;
        p.gate_proj_mult = 1.00f;
        p.up_proj_mult = 0.90f;
        p.gate_up_proj_mult = 1.00f;
        return p;
    };
    auto make_generic = []() {
        SensitivityProfile p;
        p.profile_id = "generic-moe";
        p.arch = "generic";
        p.n_layers_ref = 32;
        p.depth_knots = {
            {0.00f, 1.35f},
            {0.15f, 1.08f},
            {0.50f, 0.82f},
            {0.85f, 1.08f},
            {1.00f, 1.38f},
        };
        p.full_attn_layer_mult = 1.12f;
        p.down_proj_mult = 1.40f;
        p.gate_proj_mult = 1.00f;
        p.up_proj_mult = 0.92f;
        p.gate_up_proj_mult = 1.00f;
        return p;
    };

    if (!ov.empty()) {
        if (ov == "qwen4-35b-a3b" || ov == "qwen4" || ov == "qwen4exp") return make_qwen4();
        if (ov == "deepseek-v4.1-flash" || ov == "deepseek41" || ov == "deepseek-v4.1") return make_deepseek41();
        if (ov == "nemochonk-nano-95b-a7b" || ov == "nemochonk") return make_nemochonk();
        if (ov == "qwen3-moe" || ov == "qwen3moe" || ov == "qwen35moe" || ov == "qwen3next") return make_qwen3_moe();
        if (ov == "generic-moe" || ov == "generic") return make_generic();
    }

    if (al == "qwen4exp" || ml.find("qwen4") != std::string::npos) return make_qwen4();
    if (al == "deepseek41" ||
        (ml.find("deepseek") != std::string::npos && ml.find("v4") != std::string::npos)) {
        return make_deepseek41();
    }
    if (al == "nemochonk" || ml.find("nemochonk") != std::string::npos) return make_nemochonk();
    if (al == "qwen3moe" || al == "qwen35moe" || al == "qwen3next") return make_qwen3_moe();
    return make_generic();
}

float eval_sensitivity_depth_mult(const SensitivityProfile& profile, float norm_depth) {
    const float u = std::clamp(norm_depth, 0.0f, 1.0f);
    const auto& knots = profile.depth_knots;
    if (knots.empty()) return 1.0f;
    if (u <= knots.front().first) return knots.front().second;
    if (u >= knots.back().first) return knots.back().second;
    for (size_t i = 1; i < knots.size(); ++i) {
        if (u <= knots[i].first) {
            const float x0 = knots[i - 1].first;
            const float y0 = knots[i - 1].second;
            const float x1 = knots[i].first;
            const float y1 = knots[i].second;
            const float span = x1 - x0;
            if (span <= 1e-6f) return y1;
            const float t = (u - x0) / span;
            return y0 + t * (y1 - y0);
        }
    }
    return knots.back().second;
}

ImatrixBundle resolve_imatrix_for_model(const ImatrixResolveOptions& req) {
    ImatrixBundle bundle;
    const std::string spec_low = to_lower_ascii(req.imatrix_path);
    const SensitivityProfile builtin =
        get_builtin_sensitivity_profile(req.arch, req.model_name, req.sensitivity_profile);

    auto apply_profile_override = [&](ImatrixBundle& b) {
        if (req.sensitivity_profile.empty()) {
            if (!b.has_profile) {
                b.profile = builtin;
                b.has_profile = true;
            }
            return;
        }
        std::error_code ec;
        if (std::filesystem::is_regular_file(req.sensitivity_profile, ec)) {
            ImatrixBundle pb;
            std::string perr;
            if (!load_imatrix_file(req.sensitivity_profile, pb, &perr)) {
                throw std::runtime_error("Failed loading --sensitivity-profile '" +
                                         req.sensitivity_profile + "': " + perr);
            }
            if (pb.has_profile) {
                b.profile = std::move(pb.profile);
                b.has_profile = true;
            }
            for (auto& [k, v] : pb.entries) {
                if (b.entries.find(k) == b.entries.end()) {
                    b.entries[k] = std::move(v);
                }
            }
            return;
        }
        const std::string ov = to_lower_ascii(req.sensitivity_profile);
        bool known_builtin = false;
        for (const auto& id : list_builtin_sensitivity_profiles()) {
            if (ov == id) {
                known_builtin = true;
                break;
            }
        }
        if (ov == "qwen4" || ov == "qwen4exp" || ov == "deepseek41" || ov == "deepseek-v4.1" ||
            ov == "nemochonk" || ov == "qwen3moe" || ov == "qwen35moe" || ov == "qwen3next" ||
            ov == "generic") {
            known_builtin = true;
        }
        if (!known_builtin) {
            throw std::runtime_error("Unknown --sensitivity-profile '" + req.sensitivity_profile +
                                     "' (expected built-in id or path to .phsp.json file)");
        }
        b.profile = get_builtin_sensitivity_profile(req.arch, req.model_name, req.sensitivity_profile);
        b.has_profile = true;
    };

    // 1. Explicit disable.
    if (spec_low == "none" || spec_low == "off") {
        if (!req.sensitivity_profile.empty()) {
            apply_profile_override(bundle);
            bundle.source_kind = ImatrixSourceKind::BuiltinProfile;
            bundle.source_label = "builtin:" + bundle.profile.profile_id;
            bundle.fingerprint_u64 = compute_imatrix_fingerprint(bundle);
        }
        return bundle;
    }

    const std::string cache_dir = default_imatrix_cache_dir();

    // 2. Explicit local path or remote URL.
    if (!req.imatrix_path.empty() && spec_low != "auto") {
        std::string local_path = req.imatrix_path;
        if (is_remote_or_url_spec(local_path)) {
            std::string ferr;
            local_path = fetch_remote_imatrix_to_cache(local_path, cache_dir, &ferr);
            if (local_path.empty()) {
                throw std::runtime_error(ferr);
            }
        }
        std::string lerr;
        if (!load_imatrix_file(local_path, bundle, &lerr)) {
            throw std::runtime_error(lerr);
        }
        apply_profile_override(bundle);
        bundle.fingerprint_u64 = compute_imatrix_fingerprint(bundle);
        return bundle;
    }

    // 3. Auto-discovery in model dir / parent dir and local cache.
    std::vector<std::string> candidates;
    if (!req.model_path.empty()) {
        std::error_code ec;
        std::filesystem::path mp(req.model_path);
        std::filesystem::path mdir = std::filesystem::is_directory(mp, ec) ? mp : mp.parent_path();
        const std::string mbase = mp.filename().string();
        auto push_dir_candidates = [&](const std::filesystem::path& dir) {
            if (dir.empty()) return;
            candidates.push_back((dir / "imatrix.gguf").string());
            candidates.push_back((dir / "imatrix.dat").string());
            if (!mbase.empty()) {
                candidates.push_back((dir / (mbase + ".imatrix.gguf")).string());
                candidates.push_back((dir / (mbase + ".imatrix.dat")).string());
            }
            candidates.push_back((dir / "sensitivity.phsp.json").string());
        };
        push_dir_candidates(mdir);
        if (mdir.has_parent_path() && mdir.parent_path() != mdir) {
            push_dir_candidates(mdir.parent_path());
        }
    }
    if (!builtin.profile_id.empty()) {
        candidates.push_back((std::filesystem::path(cache_dir) / (builtin.profile_id + ".gguf")).string());
        candidates.push_back((std::filesystem::path(cache_dir) / (builtin.profile_id + ".dat")).string());
        candidates.push_back((std::filesystem::path(cache_dir) / (builtin.profile_id + ".phsp.json")).string());
    }

    for (const auto& cand : candidates) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(cand, ec)) continue;
        std::string lerr;
        ImatrixBundle loaded;
        if (load_imatrix_file(cand, loaded, &lerr)) {
            bundle = std::move(loaded);
            apply_profile_override(bundle);
            bundle.fingerprint_u64 = compute_imatrix_fingerprint(bundle);
            return bundle;
        }
    }

    // 4. Optional auto-fetch if explicitly enabled and base URL or profile URL is configured.
    if (req.auto_fetch || is_env_truthy("PHOLLAMA_IMATRIX_AUTO_FETCH")) {
        std::string remote_spec;
        if (const char* base = std::getenv("PHOLLAMA_IMATRIX_BASE_URL"); base && base[0] != '\0') {
            std::string b = base;
            if (!b.empty() && b.back() != '/') b.push_back('/');
            remote_spec = b + builtin.profile_id + ".gguf";
        } else if (!builtin.remote_url.empty()) {
            remote_spec = builtin.remote_url;
        }
        if (!remote_spec.empty()) {
            std::string ferr;
            const std::string fetched = fetch_remote_imatrix_to_cache(remote_spec, cache_dir, &ferr);
            if (!fetched.empty()) {
                std::string lerr;
                ImatrixBundle loaded;
                if (load_imatrix_file(fetched, loaded, &lerr)) {
                    bundle = std::move(loaded);
                    apply_profile_override(bundle);
                    bundle.fingerprint_u64 = compute_imatrix_fingerprint(bundle);
                    return bundle;
                }
            } else if (!ferr.empty()) {
                std::fprintf(stderr, "[phollama] imatrix auto-fetch skipped (%s); using built-in profile\n",
                             ferr.c_str());
            }
        }
    }

    // 5. Fallback to built-in sensitivity profile (zero network).
    bundle.source_kind = ImatrixSourceKind::BuiltinProfile;
    bundle.profile = builtin;
    bundle.has_profile = true;
    apply_profile_override(bundle);
    bundle.source_label = "builtin:" + bundle.profile.profile_id;
    bundle.fingerprint_u64 = compute_imatrix_fingerprint(bundle);
    return bundle;
}

MoeMixedAllocResult allocate_sensitivity_mixed_moe_types(
    const std::vector<MoeTensorAllocSpec>& specs,
    const ImatrixBundle& imatrix,
    double target_bpw) {
    MoeMixedAllocResult res;
    const size_t n = specs.size();
    res.assigned_ggml_types.assign(n, kImatTypeQ2_K);
    res.sensitivity_scores.assign(n, 1.0);
    if (n == 0) return res;

    const SensitivityProfile fallback_prof = get_builtin_sensitivity_profile("", "");
    const SensitivityProfile& prof = imatrix.has_profile ? imatrix.profile : fallback_prof;

    const bool has_calibrated = is_calibrated_imatrix_kind(imatrix.source_kind) && !imatrix.entries.empty();
    const bool use_extended_ladder = has_calibrated || (target_bpw < 2.625);

    // Strictly convex marginal-utility ladders (slope decreases at every step).
    static constexpr std::array<QuantCandidate, 6> kCalibratedLadder = {{
        {kImatTypeIQ2_XS,  256, 74,  74.0  * 8.0 / 256.0, 1.25},
        {kImatTypeIQ2_S,   256, 82,  82.0  * 8.0 / 256.0, 0.92},
        {kImatTypeQ2_K,    256, 84,  84.0  * 8.0 / 256.0, 0.85},
        {kImatTypeIQ3_XXS, 256, 98,  98.0  * 8.0 / 256.0, 0.52},
        {kImatTypeQ3_K,    256, 110, 110.0 * 8.0 / 256.0, 0.36},
        {kImatTypeQ4_0,    32,  18,  18.0  * 8.0 / 32.0,  0.14},
    }};
    static constexpr std::array<QuantCandidate, 4> kUncalLowLadder = {{
        {kImatTypeIQ2_XS,  256, 74,  74.0  * 8.0 / 256.0, 1.25},
        {kImatTypeQ2_K,    256, 84,  84.0  * 8.0 / 256.0, 0.85},
        {kImatTypeQ3_K,    256, 110, 110.0 * 8.0 / 256.0, 0.36},
        {kImatTypeQ4_0,    32,  18,  18.0  * 8.0 / 32.0,  0.14},
    }};
    static constexpr std::array<QuantCandidate, 3> kStandardFastLadder = {{
        {kImatTypeQ2_K,    256, 84,  84.0  * 8.0 / 256.0, 0.85},
        {kImatTypeQ3_K,    256, 110, 110.0 * 8.0 / 256.0, 0.36},
        {kImatTypeQ4_0,    32,  18,  18.0  * 8.0 / 32.0,  0.14},
    }};

    std::vector<QuantCandidate> ladder;
    if (has_calibrated) {
        ladder.assign(kCalibratedLadder.begin(), kCalibratedLadder.end());
    } else if (use_extended_ladder) {
        ladder.assign(kUncalLowLadder.begin(), kUncalLowLadder.end());
    } else {
        ladder.assign(kStandardFastLadder.begin(), kStandardFastLadder.end());
    }

    // Compute per-role median calibration metrics for role-normalized D_i.
    std::vector<double> raw_cal(n, 0.0);
    std::map<MoeProjRole, std::vector<double>> cal_by_role;
    for (size_t i = 0; i < n; ++i) {
        if (const ImatrixEntry* ent = find_entry_exact_or_weight(imatrix, specs[i].gguf_name)) {
            const double sigma = raw_entry_calibration_score(*ent);
            if (sigma > 0.0) {
                raw_cal[i] = sigma;
                cal_by_role[specs[i].role].push_back(sigma);
            }
        }
    }
    std::map<MoeProjRole, double> role_medians;
    for (auto& [r, vals] : cal_by_role) {
        role_medians[r] = median_value(vals);
    }

    // Compute sensitivity score S_i = P_i * D_i and per-tensor valid ladder indices.
    std::vector<std::vector<size_t>> valid_ladder(n);
    std::vector<size_t> cur_pos(n, 0);
    std::vector<uint64_t> cur_bytes(n, 0);
    std::vector<double> boundary_closeness(n, 0.0);

    uint64_t total_elems = 0;
    uint64_t min_total_bytes = 0;

    for (size_t i = 0; i < n; ++i) {
        const auto& sp = specs[i];
        const float norm_depth = (sp.n_layers > 1)
            ? std::clamp(static_cast<float>(sp.layer_idx) / static_cast<float>(sp.n_layers - 1), 0.0f, 1.0f)
            : 0.5f;
        boundary_closeness[i] = static_cast<double>(std::abs(norm_depth - 0.5f) * 2.0f);

        const double depth_m = static_cast<double>(eval_sensitivity_depth_mult(prof, norm_depth));
        const double role_m = role_multiplier(prof, sp.role);
        const double attn_m = sp.is_full_attn_layer ? static_cast<double>(prof.full_attn_layer_mult) : 1.0;
        const double prior = depth_m * role_m * attn_m;

        double data_mult = 1.0;
        auto ts_it = prof.tensor_scores.find(sp.gguf_name);
        if (ts_it != prof.tensor_scores.end() && std::isfinite(ts_it->second) && ts_it->second > 0.0f) {
            data_mult = std::clamp(static_cast<double>(ts_it->second), 0.25, 4.0);
        } else if (raw_cal[i] > 0.0) {
            const double med = role_medians[sp.role];
            if (med > 1e-12) {
                data_mult = std::clamp(raw_cal[i] / med, 0.5, 2.5);
            }
        }
        res.sensitivity_scores[i] = prior * data_mult;

        for (size_t li = 0; li < ladder.size(); ++li) {
            if (sp.n_cols > 0 && (sp.n_cols % ladder[li].blck_size) == 0) {
                valid_ladder[i].push_back(li);
            }
        }
        if (valid_ladder[i].empty()) {
            // Absolute fallback: Q4_0 if 32-aligned, else Q2_K marker.
            res.assigned_ggml_types[i] = (sp.n_cols % 32 == 0) ? kImatTypeQ4_0 : kImatTypeQ2_K;
            cur_bytes[i] = (sp.n_cols % 32 == 0)
                ? compute_tensor_bytes_for_candidate(sp, QuantCandidate{kImatTypeQ4_0, 32, 18, 4.5, 0.14})
                : 0;
        } else {
            const auto& c0 = ladder[valid_ladder[i][0]];
            res.assigned_ggml_types[i] = c0.ggml_type;
            cur_bytes[i] = compute_tensor_bytes_for_candidate(sp, c0);
        }
        total_elems += sp.n_elements;
        min_total_bytes += cur_bytes[i];
    }

    const double clamped_bpw = std::clamp(target_bpw, 2.0, 4.5);
    const uint64_t raw_budget = static_cast<uint64_t>(
        std::floor((static_cast<double>(total_elems) * clamped_bpw) / 8.0 + 1e-9));
    res.budget_bytes = std::max<uint64_t>(raw_budget, min_total_bytes);

    struct UpgradeItem {
        double utility;
        double score;
        bool is_down;
        double boundary;
        std::string name;
        size_t idx;
        size_t next_pos;
        uint64_t delta_bytes;
    };
    struct UpgradeCmp {
        bool operator()(const UpgradeItem& a, const UpgradeItem& b) const {
            // Max-heap on utility, then deterministic tie-breaks independent of input order.
            constexpr double kTol = 1e-12;
            if (std::abs(a.utility - b.utility) > kTol) return a.utility < b.utility;
            if (std::abs(a.score - b.score) > kTol) return a.score < b.score;
            if (a.is_down != b.is_down) return !a.is_down && b.is_down;
            if (std::abs(a.boundary - b.boundary) > kTol) return a.boundary < b.boundary;
            return a.name > b.name;
        }
    };

    std::priority_queue<UpgradeItem, std::vector<UpgradeItem>, UpgradeCmp> pq;
    auto push_next = [&](size_t i) {
        const size_t p = cur_pos[i];
        if (p + 1 >= valid_ladder[i].size()) return;
        const auto& c_cur = ladder[valid_ladder[i][p]];
        const auto& c_nxt = ladder[valid_ladder[i][p + 1]];
        const uint64_t b_cur = compute_tensor_bytes_for_candidate(specs[i], c_cur);
        const uint64_t b_nxt = compute_tensor_bytes_for_candidate(specs[i], c_nxt);
        if (b_nxt <= b_cur) return;
        const uint64_t d_bytes = b_nxt - b_cur;
        const double d_gain = res.sensitivity_scores[i] * static_cast<double>(specs[i].n_elements) *
                              (c_cur.base_distortion - c_nxt.base_distortion);
        const double util = d_gain / static_cast<double>(d_bytes);
        pq.push(UpgradeItem{
            util,
            res.sensitivity_scores[i],
            specs[i].role == MoeProjRole::Down,
            boundary_closeness[i],
            specs[i].gguf_name,
            i,
            p + 1,
            d_bytes,
        });
    };

    for (size_t i = 0; i < n; ++i) {
        push_next(i);
    }

    uint64_t used_bytes = min_total_bytes;
    while (!pq.empty()) {
        UpgradeItem top = pq.top();
        pq.pop();
        if (used_bytes + top.delta_bytes > res.budget_bytes) {
            continue;
        }
        cur_pos[top.idx] = top.next_pos;
        const auto& c_new = ladder[valid_ladder[top.idx][top.next_pos]];
        res.assigned_ggml_types[top.idx] = c_new.ggml_type;
        cur_bytes[top.idx] += top.delta_bytes;
        used_bytes += top.delta_bytes;
        push_next(top.idx);
    }

    res.total_bytes = used_bytes;
    res.effective_bpw = (total_elems > 0)
        ? (static_cast<double>(used_bytes) * 8.0 / static_cast<double>(total_elems))
        : 0.0;
    double w_dist = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double bd = 0.85;
        if (!valid_ladder[i].empty()) {
            bd = ladder[valid_ladder[i][cur_pos[i]]].base_distortion;
        }
        w_dist += res.sensitivity_scores[i] * static_cast<double>(specs[i].n_elements) * bd;
        ++res.type_counts[res.assigned_ggml_types[i]];
    }
    res.weighted_distortion = w_dist;
    return res;
}

} // namespace phollama
