#include "phollama/safetensors_vision.hpp"

#include "phollama/json.hpp"
#include "phollama/safetensors_gguf.hpp"
#include "posix_compat.hpp"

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
#include <functional>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace phollama {
namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" LE
constexpr uint32_t kGgufVersion = 3u;
constexpr uint64_t kGgufAlign = 32u;

enum class GgmlTypeId : uint32_t {
    F32 = 0,
    F16 = 1,
};

enum class GgufValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

inline bool starts_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

inline bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

inline uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fnv1a_str(uint64_t h, std::string_view s) {
    h = fnv1a_bytes(h, s.data(), s.size());
    const uint8_t sep = 0xff;
    return fnv1a_bytes(h, &sep, 1);
}

inline std::string hex64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

inline uint64_t align_up(uint64_t v, uint64_t a) {
    const uint64_t r = v % a;
    return r == 0 ? v : v + (a - r);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t round_mant = mant + 0x00001000u;
    if (round_mant & 0x00800000u) {
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (round_mant >> 13));
}

bool read_file_text(const std::string& path, std::string& out, size_t max_bytes = 64 * 1024 * 1024) {
    std::error_code ec;
    const uint64_t sz = std::filesystem::file_size(std::filesystem::path(path), ec);
    if (ec || sz > max_bytes) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(out.data(), static_cast<std::streamsize>(sz))) {
        out.clear();
        return false;
    }
    return true;
}

bool is_vision_raw_name(std::string_view name) {
    return starts_with(name, "visual.") ||
           starts_with(name, "model.visual.") ||
           starts_with(name, "vision.") ||
           starts_with(name, "model.vision.") ||
           starts_with(name, "vision_tower.") ||
           starts_with(name, "model.vision_tower.") ||
           starts_with(name, "model.vision_adapter.") ||
           starts_with(name, "model.vision_projection.") ||
           starts_with(name, "aligner.") ||
           starts_with(name, "model.aligner.") ||
           starts_with(name, "image_start") ||
           starts_with(name, "image_end") ||
           starts_with(name, "image_newline");
}

struct VisionTensorRef {
    std::string raw_name;
    std::string file_path;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0; // absolute byte offset inside file_path
    uint64_t n_bytes = 0;
};

struct VisionSourceBundle {
    bool valid = false;
    bool is_ollama_manifest = false;
    std::string canonical_path;
    JsonValue config_json;
    std::string config_raw;
    JsonValue preproc_json;
    std::string preproc_raw;
    std::map<std::string, VisionTensorRef> tensors;
    size_t probed_vision_tensor_count = 0;
    uint64_t total_vision_bytes = 0;
    std::string error;
};

bool scan_safetensors_index_vision_shards(const std::string& text,
                                          size_t& vision_count_out,
                                          std::set<std::string>& vision_shards_out) {
    vision_count_out = 0;
    vision_shards_out.clear();

    const size_t n = text.size();
    auto skip_ws = [&](size_t& i) {
        while (i < n) {
            const char c = text[i];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++i;
            else break;
        }
    };
    auto parse_simple_string = [&](size_t& i, std::string_view& out) -> bool {
        if (i >= n || text[i] != '"') return false;
        const size_t start = ++i;
        while (i < n) {
            const char c = text[i];
            if (c == '\\') return false;
            if (c == '"') {
                out = std::string_view(text.data() + start, i - start);
                ++i;
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) return false;
            ++i;
        }
        return false;
    };
    auto skip_json_value = [&](auto&& self, size_t& i, int depth) -> bool {
        if (depth > 32) return false;
        skip_ws(i);
        if (i >= n) return false;
        const char c = text[i];
        if (c == '"') {
            ++i;
            while (i < n) {
                const char ch = text[i++];
                if (ch == '\\') {
                    if (i >= n) return false;
                    ++i;
                } else if (ch == '"') {
                    return true;
                }
            }
            return false;
        }
        if (c == '{') {
            ++i;
            skip_ws(i);
            if (i < n && text[i] == '}') {
                ++i;
                return true;
            }
            while (i < n) {
                skip_ws(i);
                if (!self(self, i, depth + 1)) return false;
                skip_ws(i);
                if (i >= n || text[i] != ':') return false;
                ++i;
                if (!self(self, i, depth + 1)) return false;
                skip_ws(i);
                if (i >= n) return false;
                if (text[i] == ',') { ++i; continue; }
                if (text[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++i;
            skip_ws(i);
            if (i < n && text[i] == ']') {
                ++i;
                return true;
            }
            while (i < n) {
                if (!self(self, i, depth + 1)) return false;
                skip_ws(i);
                if (i >= n) return false;
                if (text[i] == ',') { ++i; continue; }
                if (text[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        const size_t start = i;
        while (i < n) {
            const char ch = text[i];
            if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') break;
            ++i;
        }
        return i > start;
    };

    size_t i = 0;
    skip_ws(i);
    if (i >= n || text[i] != '{') return false;
    ++i;
    skip_ws(i);
    if (i < n && text[i] == '}') return false;

    while (i < n) {
        skip_ws(i);
        std::string_view top_key;
        if (!parse_simple_string(i, top_key)) return false;
        skip_ws(i);
        if (i >= n || text[i] != ':') return false;
        ++i;
        skip_ws(i);
        if (top_key == "weight_map") {
            if (i >= n || text[i] != '{') return false;
            ++i;
            skip_ws(i);
            if (i < n && text[i] == '}') return true;
            while (i < n) {
                skip_ws(i);
                std::string_view tkey;
                if (!parse_simple_string(i, tkey)) return false;
                skip_ws(i);
                if (i >= n || text[i] != ':') return false;
                ++i;
                skip_ws(i);
                std::string_view shard;
                if (!parse_simple_string(i, shard)) return false;
                if (is_vision_raw_name(tkey)) {
                    ++vision_count_out;
                    if (!shard.empty()) vision_shards_out.emplace(shard);
                }
                skip_ws(i);
                if (i >= n) return false;
                if (text[i] == ',') { ++i; continue; }
                if (text[i] == '}') return true;
                return false;
            }
            return false;
        }
        if (!skip_json_value(skip_json_value, i, 0)) return false;
        skip_ws(i);
        if (i >= n) return false;
        if (text[i] == ',') { ++i; continue; }
        if (text[i] == '}') return false;
        return false;
    }
    return false;
}

bool scan_safetensors_header(const std::string& file_path,
                             bool filter_vision_only,
                             std::map<std::string, VisionTensorRef>& out,
                             uint64_t& total_bytes,
                             std::string* err) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open SafeTensors file: " + file_path;
        return false;
    }
    uint64_t hlen = 0;
    ifs.read(reinterpret_cast<char*>(&hlen), 8);
    if (!ifs || hlen == 0 || hlen > (256ULL * 1024ULL * 1024ULL)) {
        if (err) *err = "Invalid SafeTensors header length in: " + file_path;
        return false;
    }
    std::string hbuf(static_cast<size_t>(hlen), '\0');
    ifs.read(hbuf.data(), static_cast<std::streamsize>(hlen));
    if (!ifs) {
        if (err) *err = "Truncated SafeTensors header in: " + file_path;
        return false;
    }
    JsonValue hdr;
    try {
        hdr = JsonValue::parse(hbuf);
    } catch (const std::exception& e) {
        if (err) *err = std::string("Failed to parse SafeTensors header JSON: ") + e.what();
        return false;
    }
    if (!hdr.is_object()) return false;
    const uint64_t base_off = 8ULL + hlen;
    for (const auto& [k, v] : hdr.as_object()) {
        if (k == "__metadata__" || !v.is_object()) continue;
        if (filter_vision_only && !is_vision_raw_name(k)) continue;
        const auto& offs = v.at_or_null("data_offsets");
        const auto& shp = v.at_or_null("shape");
        if (!offs.is_array() || offs.as_array().size() != 2 || !shp.is_array()) continue;
        const uint64_t o0 = static_cast<uint64_t>(offs.as_array()[0].as_int(0));
        const uint64_t o1 = static_cast<uint64_t>(offs.as_array()[1].as_int(0));
        if (o1 < o0) continue;
        VisionTensorRef ref;
        ref.raw_name = k;
        ref.file_path = file_path;
        ref.dtype = v.at_or_null("dtype").as_string();
        ref.data_offset = base_off + o0;
        ref.n_bytes = o1 - o0;
        for (const auto& d : shp.as_array()) {
            ref.shape.push_back(d.as_int(0));
        }
        total_bytes += ref.n_bytes;
        out[k] = std::move(ref);
    }
    return true;
}

bool load_vision_source_bundle(const std::string& path_or_manifest,
                               VisionSourceBundle& bundle,
                               bool probe_only = false) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path_or_manifest);
    if (!fs::exists(p, ec)) {
        bundle.error = "Path does not exist: " + path_or_manifest;
        return false;
    }
    bundle.canonical_path = fs::weakly_canonical(p, ec).string();
    if (bundle.canonical_path.empty()) bundle.canonical_path = path_or_manifest;

    if (fs::is_directory(p, ec)) {
        const fs::path cfg_path = p / "config.json";
        if (!read_file_text(cfg_path.string(), bundle.config_raw)) {
            bundle.error = "Missing config.json in SafeTensors directory: " + path_or_manifest;
            return false;
        }
        try {
            bundle.config_json = JsonValue::parse(bundle.config_raw);
        } catch (const std::exception& e) {
            bundle.error = std::string("Invalid config.json: ") + e.what();
            return false;
        }
        if (!probe_only) {
            std::string pre_raw;
            if (read_file_text((p / "preprocessor_config.json").string(), pre_raw)) {
                try {
                    bundle.preproc_json = JsonValue::parse(pre_raw);
                    bundle.preproc_raw = pre_raw;
                } catch (...) {}
            }
            std::string proc_raw;
            if (read_file_text((p / "processor_config.json").string(), proc_raw)) {
                try {
                    JsonValue pj = JsonValue::parse(proc_raw);
                    if (bundle.preproc_raw.empty()) {
                        bundle.preproc_raw = proc_raw;
                        bundle.preproc_json = pj.at_or_null("image_processor").is_object()
                                                  ? pj.at_or_null("image_processor")
                                                  : pj;
                    } else if (!bundle.preproc_json.is_object() ||
                               !bundle.preproc_json.at_or_null("image_mean").is_array()) {
                        if (pj.at_or_null("image_processor").is_object()) {
                            bundle.preproc_json = pj.at_or_null("image_processor");
                            bundle.preproc_raw += "\n" + proc_raw;
                        }
                    }
                } catch (...) {}
            }
        }

        // Fast path: consult model.safetensors.index.json when present to avoid scanning non-vision shards.
        const fs::path index_path = p / "model.safetensors.index.json";
        std::string index_raw;
        if (fs::is_regular_file(index_path, ec) && read_file_text(index_path.string(), index_raw)) {
            size_t vision_count = 0;
            std::set<std::string> vision_shards;
            bool index_ok = scan_safetensors_index_vision_shards(index_raw, vision_count, vision_shards);
            if (!index_ok) {
                try {
                    JsonValue idx_json = JsonValue::parse(index_raw);
                    const JsonValue& wm = idx_json.at_or_null("weight_map");
                    if (wm.is_object()) {
                        index_ok = true;
                        for (const auto& [k, v] : wm.as_object()) {
                            if (is_vision_raw_name(k)) {
                                ++vision_count;
                                if (v.is_string() && !v.as_string().empty()) {
                                    vision_shards.insert(v.as_string());
                                }
                            }
                        }
                    }
                } catch (...) {
                    index_ok = false;
                }
            }
            if (index_ok) {
                if (vision_count == 0) {
                    bundle.valid = true;
                    return true;
                }
                if (probe_only) {
                    bundle.probed_vision_tensor_count = vision_count;
                    bundle.valid = true;
                    return true;
                }
                bool all_shards_exist = !vision_shards.empty();
                std::vector<std::string> target_shards;
                target_shards.reserve(vision_shards.size());
                for (const auto& sh : vision_shards) {
                    if (sh.find('/') != std::string::npos || sh.find('\\') != std::string::npos) {
                        all_shards_exist = false;
                        break;
                    }
                    const fs::path sp = p / sh;
                    if (!fs::is_regular_file(sp, ec)) {
                        all_shards_exist = false;
                        break;
                    }
                    target_shards.push_back(sp.string());
                }
                if (all_shards_exist) {
                    for (const auto& sf : target_shards) {
                        std::string serr;
                        if (!scan_safetensors_header(sf, true, bundle.tensors, bundle.total_vision_bytes, &serr)) {
                            bundle.error = serr;
                            return false;
                        }
                    }
                    bundle.valid = true;
                    return true;
                }
            }
        }

        // Collect all *.safetensors files deterministically
        std::vector<std::string> st_files;
        for (const auto& de : fs::directory_iterator(p, ec)) {
            if (ec || !de.is_regular_file()) continue;
            const std::string fn = de.path().filename().string();
            if (ends_with(fn, ".safetensors")) {
                st_files.push_back(de.path().string());
            }
        }
        std::sort(st_files.begin(), st_files.end());
        if (st_files.empty()) {
            bundle.error = "No .safetensors shards found in: " + path_or_manifest;
            return false;
        }
        if (probe_only && !bundle.config_json.at_or_null("vision_config").is_object() && st_files.size() > 1) {
            bundle.valid = true;
            return true;
        }
        for (const auto& sf : st_files) {
            std::string serr;
            if (!scan_safetensors_header(sf, true, bundle.tensors, bundle.total_vision_bytes, &serr)) {
                bundle.error = serr;
                return false;
            }
        }
        bundle.valid = true;
        return true;
    }

    // Ollama SafeTensors manifest
    OllamaManifestInfo mi;
    std::string merr;
    if (!parse_ollama_manifest(path_or_manifest, mi, &merr)) {
        bundle.error = merr.empty() ? "Not a SafeTensors directory or Ollama manifest" : merr;
        return false;
    }
    if (mi.is_gguf) {
        bundle.error = "Ollama manifest points to a GGUF model, not SafeTensors";
        return false;
    }
    bundle.is_ollama_manifest = true;
    if (auto it = mi.json_blobs.find("config.json"); it != mi.json_blobs.end()) {
        std::string txt;
        if (read_file_text(it->second, txt, 2U * 1024U * 1024U)) {
            try {
                JsonValue j = JsonValue::parse(txt);
                if (j.is_object()) {
                    bundle.config_json = std::move(j);
                    bundle.config_raw = std::move(txt);
                }
            } catch (...) {}
        }
    }
    if (!bundle.config_json.is_object() && !mi.config_blob_path.empty() &&
        read_file_text(mi.config_blob_path, bundle.config_raw, 2U * 1024U * 1024U)) {
        try {
            bundle.config_json = JsonValue::parse(bundle.config_raw);
        } catch (...) {}
    }
    if (!probe_only) {
        for (const auto& [name, blob_path] : mi.json_blobs) {
            if (name == "config.json" || name == "tokenizer.json" || name == "tokenizer-compat/tokenizer.json") {
                continue;
            }
            std::string txt;
            if (!read_file_text(blob_path, txt, 2U * 1024U * 1024U)) continue;
            JsonValue j;
            try {
                j = JsonValue::parse(txt);
            } catch (...) {
                continue;
            }
            if (!j.is_object()) continue;
            if ((!bundle.config_json.is_object() || !bundle.config_json.at_or_null("vision_config").is_object()) &&
                j.at_or_null("vision_config").is_object()) {
                bundle.config_json = j;
                bundle.config_raw = txt;
            } else if (j.at_or_null("image_mean").is_array() && j.at_or_null("image_std").is_array()) {
                const bool is_vid = j.at_or_null("video_processor_type").is_string() &&
                                    !j.at_or_null("image_processor_type").is_string();
                if (!is_vid || bundle.preproc_raw.empty()) {
                    bundle.preproc_json = j;
                    bundle.preproc_raw = txt;
                }
            } else if (j.at_or_null("image_processor").is_object() && bundle.preproc_raw.empty()) {
                bundle.preproc_json = j.at_or_null("image_processor");
                bundle.preproc_raw = txt;
            }
        }
    }
    if (!bundle.config_json.is_object()) {
        bundle.error = "No config.json blob found in Ollama manifest";
        return false;
    }
    for (const auto& [name, blob_path] : mi.tensor_blobs) {
        if (probe_only) {
            if (!name.empty()) {
                if (is_vision_raw_name(name)) {
                    ++bundle.probed_vision_tensor_count;
                }
                continue;
            }
        } else if (!name.empty() && !is_vision_raw_name(name)) {
            continue;
        }
        std::string serr;
        scan_safetensors_header(blob_path, true, bundle.tensors, bundle.total_vision_bytes, &serr);
    }
    bundle.valid = true;
    return true;
}

bool json_arch_contains(const JsonValue& cfg, std::string_view needle) {
    const auto& archs = cfg.at_or_null("architectures");
    if (!archs.is_array()) return false;
    for (const auto& a : archs.as_array()) {
        if (a.is_string() && a.as_string().find(needle) != std::string::npos) return true;
    }
    return false;
}

int64_t json_int_first(const JsonValue& obj, std::initializer_list<const char*> keys, int64_t def) {
    if (!obj.is_object()) return def;
    for (const char* k : keys) {
        const auto& v = obj.at_or_null(k);
        if (v.is_number()) return v.as_int(def);
    }
    return def;
}

double json_num_first(const JsonValue& obj, std::initializer_list<const char*> keys, double def) {
    if (!obj.is_object()) return def;
    for (const char* k : keys) {
        const auto& v = obj.at_or_null(k);
        if (v.is_number()) return v.as_double(def);
    }
    return def;
}

std::array<float, 3> read_rgb_triplet(const JsonValue& pre, const char* key, std::array<float, 3> def) {
    if (!pre.is_object()) return def;
    const auto& arr = pre.at_or_null(key);
    if (!arr.is_array() || arr.as_array().size() < 3) return def;
    return {
        static_cast<float>(arr.as_array()[0].as_double(def[0])),
        static_cast<float>(arr.as_array()[1].as_double(def[1])),
        static_cast<float>(arr.as_array()[2].as_double(def[2])),
    };
}

enum class VisionFamily {
    Unknown,
    Qwen3VL,
    Qwen2VL,
    Qwen25VL,
    MuseGlimmer,
    DeepSeek41V,
};

struct DetectedFamily {
    VisionFamily kind = VisionFamily::Unknown;
    std::string family_name;
    std::string projector_type;
    std::string reason_if_unsupported;
};

DetectedFamily detect_vision_family(const VisionSourceBundle& bundle) {
    DetectedFamily out;
    if (bundle.tensors.empty() && bundle.probed_vision_tensor_count == 0) {
        return out;
    }
    const JsonValue& cfg = bundle.config_json;
    const JsonValue& vc = cfg.at_or_null("vision_config");
    if (!vc.is_object()) {
        out.reason_if_unsupported = "Embedded vision tensors found, but config.json lacks vision_config.";
        return out;
    }
    const std::string vc_type = vc.at_or_null("model_type").as_string();
    const std::string m_type = cfg.at_or_null("model_type").as_string();

    if (json_arch_contains(cfg, "MuseGlimmer") || vc_type == "muse_glimmer_vision" || m_type == "muse_glimmer") {
        out.kind = VisionFamily::MuseGlimmer;
        out.family_name = "muse_glimmer";
        out.projector_type = "muse-glimmer";
        return out;
    }
    if (json_arch_contains(cfg, "DeepseekV41") || vc_type == "deepseek_v41_vision" || m_type == "deepseek_v41") {
        out.kind = VisionFamily::DeepSeek41V;
        out.family_name = "deepseek41v";
        out.projector_type = "deepseek41v";
        return out;
    }
    if (json_arch_contains(cfg, "Qwen4") || json_arch_contains(cfg, "Qwen3VL") ||
        json_arch_contains(cfg, "Qwen3_5") ||
        vc_type == "qwen4_moe_vision" || vc_type == "qwen4_vision" ||
        vc_type == "qwen3_vl" || vc_type == "qwen3_vl_moe" ||
        vc_type == "qwen3_5" || vc_type == "qwen3_5_moe") {
        out.kind = VisionFamily::Qwen3VL;
        out.family_name = (json_arch_contains(cfg, "Qwen4") || starts_with(vc_type, "qwen4")) ? "qwen4_vl" : "qwen3_vl";
        out.projector_type = "qwen3vl_merger";
        return out;
    }
    if (json_arch_contains(cfg, "Qwen2_5_VL") || m_type == "qwen2_5_vl" || vc_type == "qwen2_5_vl") {
        out.kind = VisionFamily::Qwen25VL;
        out.family_name = "qwen2_5_vl";
        out.projector_type = "qwen2.5vl_merger";
        return out;
    }
    if (json_arch_contains(cfg, "Qwen2VL") || m_type == "qwen2_vl" || vc_type == "qwen2_vl") {
        out.kind = VisionFamily::Qwen2VL;
        out.family_name = "qwen2_vl";
        out.projector_type = "qwen2vl_merger";
        return out;
    }

    out.reason_if_unsupported = "Unsupported embedded vision family (model_type=" + m_type +
                                ", vision_config.model_type=" + vc_type + ").";
    return out;
}

// --- Streaming GGUF v3 Writer ---

struct GgufKv {
    std::string key;
    GgufValType type = GgufValType::STRING;
    uint32_t u32 = 0;
    int32_t i32 = 0;
    float f32 = 0.0f;
    bool b = false;
    std::string str;
    GgufValType elem_type = GgufValType::FLOAT32;
    std::vector<float> arr_f32;
    std::vector<uint8_t> arr_bool;
};

struct OutputTensorSpec {
    std::string name;
    std::vector<uint64_t> ne; // ggml order: ne[0] innermost
    GgmlTypeId type = GgmlTypeId::F32;
    uint64_t offset = 0;
    uint64_t n_bytes = 0;
    std::function<bool(std::vector<uint8_t>& out, std::string& err)> produce;
};

class StreamingGgufWriter {
public:
    void add_str(const std::string& k, const std::string& v) {
        GgufKv kv; kv.key = k; kv.type = GgufValType::STRING; kv.str = v; kvs_.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        GgufKv kv; kv.key = k; kv.type = GgufValType::UINT32; kv.u32 = v; kvs_.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        GgufKv kv; kv.key = k; kv.type = GgufValType::FLOAT32; kv.f32 = v; kvs_.push_back(std::move(kv));
    }
    void add_bool(const std::string& k, bool v) {
        GgufKv kv; kv.key = k; kv.type = GgufValType::BOOL; kv.b = v; kvs_.push_back(std::move(kv));
    }
    void add_arr_f32(const std::string& k, const std::vector<float>& v) {
        GgufKv kv; kv.key = k; kv.type = GgufValType::ARRAY; kv.elem_type = GgufValType::FLOAT32; kv.arr_f32 = v; kvs_.push_back(std::move(kv));
    }
    void add_arr_bool(const std::string& k, const std::vector<uint8_t>& v) {
        GgufKv kv; kv.key = k; kv.type = GgufValType::ARRAY; kv.elem_type = GgufValType::BOOL; kv.arr_bool = v; kvs_.push_back(std::move(kv));
    }
    void add_tensor(OutputTensorSpec spec) {
        uint64_t nelems = 1;
        for (uint64_t d : spec.ne) nelems *= d;
        const uint64_t elem_sz = (spec.type == GgmlTypeId::F32) ? 4ULL : 2ULL;
        spec.n_bytes = nelems * elem_sz;
        tensors_.push_back(std::move(spec));
    }

    bool write(const std::string& path, std::string& err, uint64_t& out_bytes) {
        uint64_t cur_off = 0;
        for (auto& t : tensors_) {
            t.offset = cur_off;
            cur_off = align_up(cur_off + t.n_bytes, kGgufAlign);
        }

        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) {
            err = "Failed to open output mmproj file for writing: " + path;
            return false;
        }
        auto write_raw = [&](const void* data, size_t n) -> bool {
            return n == 0 || std::fwrite(data, 1, n, fp) == n;
        };
        auto write_u32 = [&](uint32_t v) { return write_raw(&v, 4); };
        auto write_u64 = [&](uint64_t v) { return write_raw(&v, 8); };
        auto write_str = [&](const std::string& s) {
            return write_u64(s.size()) && write_raw(s.data(), s.size());
        };
        auto write_pad = [&](uint64_t pos) {
            const uint64_t target = align_up(pos, kGgufAlign);
            if (target == pos) return true;
            std::array<uint8_t, 32> zeros{};
            return write_raw(zeros.data(), static_cast<size_t>(target - pos));
        };

        bool ok = write_u32(kGgufMagic) &&
                  write_u32(kGgufVersion) &&
                  write_u64(tensors_.size()) &&
                  write_u64(kvs_.size());
        for (const auto& kv : kvs_) {
            if (!ok) break;
            ok = write_str(kv.key) && write_u32(static_cast<uint32_t>(kv.type));
            if (!ok) break;
            switch (kv.type) {
                case GgufValType::UINT32: ok = write_u32(kv.u32); break;
                case GgufValType::INT32:  ok = write_raw(&kv.i32, 4); break;
                case GgufValType::FLOAT32: ok = write_raw(&kv.f32, 4); break;
                case GgufValType::BOOL: {
                    const uint8_t bv = kv.b ? 1u : 0u;
                    ok = write_raw(&bv, 1);
                    break;
                }
                case GgufValType::STRING: ok = write_str(kv.str); break;
                case GgufValType::ARRAY:
                    ok = write_u32(static_cast<uint32_t>(kv.elem_type));
                    if (kv.elem_type == GgufValType::FLOAT32) {
                        ok = ok && write_u64(kv.arr_f32.size()) &&
                             write_raw(kv.arr_f32.data(), kv.arr_f32.size() * sizeof(float));
                    } else if (kv.elem_type == GgufValType::BOOL) {
                        ok = ok && write_u64(kv.arr_bool.size()) &&
                             write_raw(kv.arr_bool.data(), kv.arr_bool.size());
                    } else {
                        ok = false;
                    }
                    break;
                default: ok = false; break;
            }
        }
        for (const auto& t : tensors_) {
            if (!ok) break;
            ok = write_str(t.name) && write_u32(static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) ok = ok && write_u64(d);
            ok = ok && write_u32(static_cast<uint32_t>(t.type)) && write_u64(t.offset);
        }
        if (ok) {
            const long pos = std::ftell(fp);
            ok = (pos >= 0) && write_pad(static_cast<uint64_t>(pos));
        }
        std::vector<uint8_t> buf;
        for (const auto& t : tensors_) {
            if (!ok) break;
            buf.clear();
            if (!t.produce(buf, err)) {
                ok = false;
                break;
            }
            if (buf.size() != t.n_bytes) {
                err = "Tensor byte size mismatch for " + t.name +
                      ": expected " + std::to_string(t.n_bytes) +
                      ", got " + std::to_string(buf.size());
                ok = false;
                break;
            }
            ok = write_raw(buf.data(), buf.size());
            if (ok) ok = write_pad(t.offset + t.n_bytes);
        }
        if (ok) {
            ok = (std::fflush(fp) == 0);
            const long fsz = std::ftell(fp);
            out_bytes = (fsz > 0) ? static_cast<uint64_t>(fsz) : 0;
        }
        std::fclose(fp);
        if (!ok && err.empty()) {
            err = "I/O error writing mmproj GGUF: " + path;
        }
        return ok;
    }

    size_t tensor_count() const { return tensors_.size(); }

private:
    std::vector<GgufKv> kvs_;
    std::vector<OutputTensorSpec> tensors_;
};

// --- Tensor Reading & Conversion Helpers ---

bool read_tensor_f32_slice(const VisionTensorRef& ref,
                           uint64_t elem_offset,
                           uint64_t elem_count,
                           std::vector<float>& out,
                           std::string& err) {
    uint64_t elem_sz = 0;
    if (ref.dtype == "F32") elem_sz = 4;
    else if (ref.dtype == "BF16" || ref.dtype == "F16") elem_sz = 2;
    else {
        err = "Unsupported vision tensor dtype '" + ref.dtype + "' for " + ref.raw_name;
        return false;
    }
    const uint64_t read_bytes = elem_count * elem_sz;
    const uint64_t byte_off = ref.data_offset + elem_offset * elem_sz;
    if (elem_offset * elem_sz + read_bytes > ref.n_bytes) {
        err = "Out-of-bounds slice on vision tensor: " + ref.raw_name;
        return false;
    }
    std::ifstream ifs(ref.file_path, std::ios::binary);
    if (!ifs) {
        err = "Failed to open shard for reading: " + ref.file_path;
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(byte_off), std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(read_bytes));
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(read_bytes));
    if (!ifs) {
        err = "Failed reading vision tensor payload: " + ref.raw_name;
        return false;
    }
    out.resize(static_cast<size_t>(elem_count));
    if (ref.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), static_cast<size_t>(read_bytes));
    } else if (ref.dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (uint64_t i = 0; i < elem_count; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(src[i]);
    } else {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (uint64_t i = 0; i < elem_count; ++i) out[static_cast<size_t>(i)] = f16_to_f32(src[i]);
    }
    return true;
}

uint64_t shape_nelems(const std::vector<int64_t>& shape) {
    uint64_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) return 0;
        n *= static_cast<uint64_t>(d);
    }
    return n;
}

std::vector<uint64_t> reverse_shape_to_ggml(const std::vector<int64_t>& shape) {
    std::vector<uint64_t> ne;
    ne.reserve(shape.size());
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
        ne.push_back(static_cast<uint64_t>(*it));
    }
    return ne;
}

void pack_f32_as_type(const std::vector<float>& src, GgmlTypeId dst_type, std::vector<uint8_t>& out) {
    if (dst_type == GgmlTypeId::F32) {
        out.resize(src.size() * sizeof(float));
        std::memcpy(out.data(), src.data(), out.size());
    } else {
        out.resize(src.size() * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16(src[i]);
    }
}

void unpermute_for_rope_f32(const std::vector<float>& in,
                            size_t rows,
                            size_t cols,
                            size_t n_heads,
                            std::vector<float>& out) {
    const size_t head_dim = rows / n_heads;
    const size_t half_dim = head_dim / 2;
    out.resize(in.size());
    for (size_t h = 0; h < n_heads; ++h) {
        for (size_t p = 0; p < 2; ++p) {
            for (size_t j = 0; j < half_dim; ++j) {
                const size_t src_row = (h * 2 + p) * half_dim + j;
                const size_t dst_row = h * head_dim + 2 * j + p;
                std::memcpy(out.data() + dst_row * cols,
                            in.data() + src_row * cols,
                            cols * sizeof(float));
            }
        }
    }
}

void add_direct_tensor(StreamingGgufWriter& gw,
                       const VisionTensorRef& ref,
                       const std::string& gguf_name,
                       GgmlTypeId dst_type,
                       std::vector<uint64_t> override_ne = {}) {
    OutputTensorSpec spec;
    spec.name = gguf_name;
    spec.ne = override_ne.empty() ? reverse_shape_to_ggml(ref.shape) : std::move(override_ne);
    spec.type = dst_type;
    spec.produce = [ref, dst_type](std::vector<uint8_t>& out, std::string& err) -> bool {
        const uint64_t n = shape_nelems(ref.shape);
        std::vector<float> f32;
        if (!read_tensor_f32_slice(ref, 0, n, f32, err)) return false;
        pack_f32_as_type(f32, dst_type, out);
        return true;
    };
    gw.add_tensor(std::move(spec));
}

bool parse_block_index(std::string_view s, std::string_view prefix, int& idx_out, std::string_view& rest_out) {
    if (!starts_with(s, prefix)) return false;
    std::string_view tail = s.substr(prefix.size());
    size_t dot = tail.find('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    int val = 0;
    for (size_t i = 0; i < dot; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(tail[i]))) return false;
        val = val * 10 + (tail[i] - '0');
    }
    idx_out = val;
    rest_out = tail.substr(dot + 1);
    return true;
}

std::string resolve_mmproj_cache_dir(const std::string& cache_dir_override) {
    if (!cache_dir_override.empty()) {
        return (std::filesystem::path(cache_dir_override) / "mmproj").string();
    }
    if (const char* env_dir = std::getenv("PHOLLAMA_CACHE_DIR"); env_dir && env_dir[0] != '\0') {
        return (std::filesystem::path(env_dir) / "mmproj").string();
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (std::filesystem::path(home) / ".cache" / "phollama" / "mmproj").string();
    }
    return "/tmp/phollama-mmproj-cache";
}

uint64_t compute_bundle_fingerprint(const VisionSourceBundle& bundle, const DetectedFamily& fam) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_str(h, "phollama_mmproj_v1");
    h = fnv1a_str(h, bundle.canonical_path);
    h = fnv1a_str(h, fam.projector_type);
    h = fnv1a_str(h, bundle.config_raw);
    h = fnv1a_str(h, bundle.preproc_raw);
    for (const auto& [name, ref] : bundle.tensors) {
        h = fnv1a_str(h, name);
        h = fnv1a_str(h, ref.dtype);
        for (int64_t d : ref.shape) {
            h = fnv1a_bytes(h, &d, sizeof(d));
        }
    }
    return h;
}

bool file_has_gguf_magic(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t m = 0;
    ifs.read(reinterpret_cast<char*>(&m), 4);
    return ifs && m == kGgufMagic;
}

bool build_qwen3vl_mmproj(const VisionSourceBundle& bundle,
                          const DetectedFamily& fam,
                          StreamingGgufWriter& gw,
                          std::string& err) {
    const JsonValue& cfg = bundle.config_json;
    const JsonValue& vc = cfg.at_or_null("vision_config");
    const JsonValue& tc = cfg.at_or_null("text_config");

    const uint32_t patch_size = static_cast<uint32_t>(json_int_first(vc, {"patch_size"}, 16));
    const uint32_t n_embd = static_cast<uint32_t>(json_int_first(vc, {"hidden_size"}, 1152));
    const uint32_t n_ff = static_cast<uint32_t>(json_int_first(vc, {"intermediate_size"}, 4304));
    const uint32_t n_layer = static_cast<uint32_t>(json_int_first(vc, {"depth", "num_hidden_layers"}, 27));
    const uint32_t n_head = static_cast<uint32_t>(json_int_first(vc, {"num_heads", "num_attention_heads"}, 16));
    const uint32_t merge_size = static_cast<uint32_t>(json_int_first(vc, {"spatial_merge_size"}, 2));
    const uint32_t proj_dim = static_cast<uint32_t>(
        json_int_first(tc, {"hidden_size"}, json_int_first(vc, {"out_hidden_size"}, json_int_first(cfg, {"hidden_size"}, 2048))));
    const float eps = static_cast<float>(json_num_first(tc, {"rms_norm_eps"}, json_num_first(cfg, {"rms_norm_eps"}, 1e-6)));
    uint32_t image_size = static_cast<uint32_t>(json_int_first(vc, {"image_size"}, 0));
    if (image_size == 0) {
        const int64_t num_pos = json_int_first(vc, {"num_position_embeddings"}, 2304);
        const int64_t side = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(num_pos))));
        image_size = static_cast<uint32_t>(std::max<int64_t>(1, side) * patch_size);
    }

    std::vector<int64_t> ds_indexes;
    const auto& dsi = vc.at_or_null("deepstack_visual_indexes");
    if (dsi.is_array()) {
        for (const auto& x : dsi.as_array()) ds_indexes.push_back(x.as_int(-1));
    }

    const auto mean = read_rgb_triplet(bundle.preproc_json, "image_mean", {0.5f, 0.5f, 0.5f});
    const auto stdv = read_rgb_triplet(bundle.preproc_json, "image_std", {0.5f, 0.5f, 0.5f});

    gw.add_str("general.architecture", "clip");
    gw.add_str("general.type", "mmproj");
    gw.add_u32("general.file_type", 1u);
    gw.add_bool("clip.has_vision_encoder", true);
    gw.add_str("clip.projector_type", fam.projector_type);
    gw.add_bool("clip.use_gelu", true);
    gw.add_u32("clip.vision.projection_dim", proj_dim);
    gw.add_u32("clip.vision.image_size", image_size);
    gw.add_u32("clip.vision.patch_size", patch_size);
    gw.add_u32("clip.vision.embedding_length", n_embd);
    gw.add_u32("clip.vision.feed_forward_length", n_ff);
    gw.add_u32("clip.vision.block_count", n_layer);
    gw.add_u32("clip.vision.attention.head_count", n_head);
    gw.add_u32("clip.vision.spatial_merge_size", merge_size);
    gw.add_f32("clip.vision.attention.layer_norm_epsilon", eps);
    gw.add_arr_f32("clip.vision.image_mean", {mean[0], mean[1], mean[2]});
    gw.add_arr_f32("clip.vision.image_std", {stdv[0], stdv[1], stdv[2]});
    if (!ds_indexes.empty()) {
        std::vector<uint8_t> flags(n_layer, 0u);
        for (int64_t idx : ds_indexes) {
            if (idx >= 0 && static_cast<size_t>(idx) < flags.size()) flags[static_cast<size_t>(idx)] = 1u;
        }
        gw.add_arr_bool("clip.vision.is_deepstack_layers", flags);
    }

    for (const auto& [raw_name, ref] : bundle.tensors) {
        std::string_view name = raw_name;
        if (starts_with(name, "model.visual.")) name.remove_prefix(6);
        if (!starts_with(name, "visual.")) continue;

        if (name == "visual.patch_embed.proj.weight") {
            if (ref.shape.size() != 5 || ref.shape[2] != 2) {
                err = "Expected Qwen3/4-VL patch_embed.proj.weight shape [out,in,2,kh,kw], got rank " +
                      std::to_string(ref.shape.size());
                return false;
            }
            const uint64_t out_c = static_cast<uint64_t>(ref.shape[0]);
            const uint64_t in_c = static_cast<uint64_t>(ref.shape[1]);
            const uint64_t kh = static_cast<uint64_t>(ref.shape[3]);
            const uint64_t kw = static_cast<uint64_t>(ref.shape[4]);
            const std::vector<uint64_t> ne4 = {kw, kh, in_c, out_c};
            for (int t = 0; t < 2; ++t) {
                OutputTensorSpec spec;
                spec.name = (t == 0) ? "v.patch_embd.weight" : "v.patch_embd.weight.1";
                spec.ne = ne4;
                spec.type = GgmlTypeId::F16;
                spec.produce = [ref, out_c, in_c, kh, kw, t](std::vector<uint8_t>& out, std::string& perr) -> bool {
                    std::vector<float> full;
                    if (!read_tensor_f32_slice(ref, 0, shape_nelems(ref.shape), full, perr)) return false;
                    const size_t plane = static_cast<size_t>(kh * kw);
                    std::vector<float> slice(static_cast<size_t>(out_c * in_c * plane));
                    for (uint64_t oc = 0; oc < out_c; ++oc) {
                        for (uint64_t ic = 0; ic < in_c; ++ic) {
                            const size_t src_off = static_cast<size_t>(((oc * in_c + ic) * 2 + static_cast<uint64_t>(t)) * plane);
                            const size_t dst_off = static_cast<size_t>((oc * in_c + ic) * plane);
                            std::memcpy(slice.data() + dst_off, full.data() + src_off, plane * sizeof(float));
                        }
                    }
                    pack_f32_as_type(slice, GgmlTypeId::F16, out);
                    return true;
                };
                gw.add_tensor(std::move(spec));
            }
        } else if (name == "visual.patch_embed.proj.bias") {
            add_direct_tensor(gw, ref, "v.patch_embd.bias", GgmlTypeId::F32);
        } else if (name == "visual.pos_embed.weight") {
            add_direct_tensor(gw, ref, "v.position_embd.weight", GgmlTypeId::F32);
        } else if (name == "visual.merger.norm.weight") {
            add_direct_tensor(gw, ref, "v.post_ln.weight", GgmlTypeId::F32);
        } else if (name == "visual.merger.norm.bias") {
            add_direct_tensor(gw, ref, "v.post_ln.bias", GgmlTypeId::F32);
        } else if (name == "visual.merger.linear_fc1.weight") {
            add_direct_tensor(gw, ref, "mm.0.weight", GgmlTypeId::F16);
        } else if (name == "visual.merger.linear_fc1.bias") {
            add_direct_tensor(gw, ref, "mm.0.bias", GgmlTypeId::F32);
        } else if (name == "visual.merger.linear_fc2.weight") {
            add_direct_tensor(gw, ref, "mm.2.weight", GgmlTypeId::F16);
        } else if (name == "visual.merger.linear_fc2.bias") {
            add_direct_tensor(gw, ref, "mm.2.bias", GgmlTypeId::F32);
        } else {
            int il = -1;
            std::string_view rest;
            if (parse_block_index(name, "visual.blocks.", il, rest)) {
                const std::string p = "v.blk." + std::to_string(il) + ".";
                if (rest == "norm1.weight") add_direct_tensor(gw, ref, p + "ln1.weight", GgmlTypeId::F32);
                else if (rest == "norm1.bias") add_direct_tensor(gw, ref, p + "ln1.bias", GgmlTypeId::F32);
                else if (rest == "norm2.weight") add_direct_tensor(gw, ref, p + "ln2.weight", GgmlTypeId::F32);
                else if (rest == "norm2.bias") add_direct_tensor(gw, ref, p + "ln2.bias", GgmlTypeId::F32);
                else if (rest == "attn.qkv.weight") add_direct_tensor(gw, ref, p + "attn_qkv.weight", GgmlTypeId::F16);
                else if (rest == "attn.qkv.bias") add_direct_tensor(gw, ref, p + "attn_qkv.bias", GgmlTypeId::F32);
                else if (rest == "attn.proj.weight") add_direct_tensor(gw, ref, p + "attn_out.weight", GgmlTypeId::F16);
                else if (rest == "attn.proj.bias") add_direct_tensor(gw, ref, p + "attn_out.bias", GgmlTypeId::F32);
                else if (rest == "mlp.linear_fc1.weight") add_direct_tensor(gw, ref, p + "ffn_up.weight", GgmlTypeId::F16);
                else if (rest == "mlp.linear_fc1.bias") add_direct_tensor(gw, ref, p + "ffn_up.bias", GgmlTypeId::F32);
                else if (rest == "mlp.linear_fc2.weight") add_direct_tensor(gw, ref, p + "ffn_down.weight", GgmlTypeId::F16);
                else if (rest == "mlp.linear_fc2.bias") add_direct_tensor(gw, ref, p + "ffn_down.bias", GgmlTypeId::F32);
            } else if (parse_block_index(name, "visual.deepstack_merger_list.", il, rest)) {
                if (il >= 0 && static_cast<size_t>(il) < ds_indexes.size() && ds_indexes[static_cast<size_t>(il)] >= 0) {
                    const std::string p = "v.deepstack." + std::to_string(ds_indexes[static_cast<size_t>(il)]) + ".";
                    if (rest == "norm.weight") add_direct_tensor(gw, ref, p + "norm.weight", GgmlTypeId::F32);
                    else if (rest == "norm.bias") add_direct_tensor(gw, ref, p + "norm.bias", GgmlTypeId::F32);
                    else if (rest == "linear_fc1.weight") add_direct_tensor(gw, ref, p + "fc1.weight", GgmlTypeId::F16);
                    else if (rest == "linear_fc1.bias") add_direct_tensor(gw, ref, p + "fc1.bias", GgmlTypeId::F32);
                    else if (rest == "linear_fc2.weight") add_direct_tensor(gw, ref, p + "fc2.weight", GgmlTypeId::F16);
                    else if (rest == "linear_fc2.bias") add_direct_tensor(gw, ref, p + "fc2.bias", GgmlTypeId::F32);
                }
            }
        }
    }
    return true;
}

bool build_qwen2vl_mmproj(const VisionSourceBundle& bundle,
                          const DetectedFamily& fam,
                          StreamingGgufWriter& gw,
                          std::string& err) {
    const bool is_25 = (fam.kind == VisionFamily::Qwen25VL);
    const JsonValue& cfg = bundle.config_json;
    const JsonValue& vc = cfg.at_or_null("vision_config");
    const JsonValue& tc = cfg.at_or_null("text_config");

    const uint32_t patch_size = static_cast<uint32_t>(json_int_first(vc, {"patch_size"}, 14));
    const uint32_t n_embd = static_cast<uint32_t>(json_int_first(vc, {"embed_dim", "hidden_size"}, 1280));
    const uint32_t n_ff = static_cast<uint32_t>(json_int_first(vc, {"intermediate_size", "hidden_size"}, 3420));
    const uint32_t n_layer = static_cast<uint32_t>(json_int_first(vc, {"depth", "num_hidden_layers"}, 32));
    const uint32_t n_head = static_cast<uint32_t>(json_int_first(vc, {"num_heads", "num_attention_heads"}, 16));
    const uint32_t merge_size = static_cast<uint32_t>(json_int_first(vc, {"spatial_merge_size"}, 2));
    const uint32_t proj_dim = static_cast<uint32_t>(
        json_int_first(tc, {"hidden_size"}, json_int_first(cfg, {"hidden_size"}, json_int_first(vc, {"out_hidden_size"}, 2048))));
    const float eps = static_cast<float>(json_num_first(cfg, {"rms_norm_eps"}, json_num_first(tc, {"rms_norm_eps"}, 1e-6)));
    const uint32_t image_size = static_cast<uint32_t>(json_int_first(vc, {"image_size"}, 560));

    const auto mean = read_rgb_triplet(bundle.preproc_json, "image_mean", {0.48145466f, 0.4578275f, 0.40821073f});
    const auto stdv = read_rgb_triplet(bundle.preproc_json, "image_std", {0.26862954f, 0.26130258f, 0.27577711f});

    gw.add_str("general.architecture", "clip");
    gw.add_str("general.type", "mmproj");
    gw.add_u32("general.file_type", 1u);
    gw.add_bool("clip.has_vision_encoder", true);
    gw.add_str("clip.projector_type", fam.projector_type);
    if (is_25) {
        gw.add_bool("clip.use_silu", true);
        uint32_t n_wa_pattern = 8u;
        const auto& fbi = vc.at_or_null("fullatt_block_indexes");
        if (fbi.is_array() && !fbi.as_array().empty()) {
            n_wa_pattern = static_cast<uint32_t>(std::max<int64_t>(1, fbi.as_array()[0].as_int(7) + 1));
        }
        gw.add_u32("clip.vision.n_wa_pattern", n_wa_pattern);
    } else {
        gw.add_bool("clip.use_gelu", true);
    }
    gw.add_u32("clip.vision.projection_dim", proj_dim);
    gw.add_u32("clip.vision.image_size", image_size);
    gw.add_u32("clip.vision.patch_size", patch_size);
    gw.add_u32("clip.vision.embedding_length", n_embd);
    gw.add_u32("clip.vision.feed_forward_length", n_ff);
    gw.add_u32("clip.vision.block_count", n_layer);
    gw.add_u32("clip.vision.attention.head_count", n_head);
    gw.add_u32("clip.vision.spatial_merge_size", merge_size);
    gw.add_f32("clip.vision.attention.layer_norm_epsilon", eps);
    gw.add_arr_f32("clip.vision.image_mean", {mean[0], mean[1], mean[2]});
    gw.add_arr_f32("clip.vision.image_std", {stdv[0], stdv[1], stdv[2]});

    for (const auto& [raw_name, ref] : bundle.tensors) {
        std::string_view name = raw_name;
        if (starts_with(name, "model.visual.")) name.remove_prefix(6);
        if (!starts_with(name, "visual.")) continue;

        if (name == "visual.patch_embed.proj.weight" && ref.shape.size() == 5 && ref.shape[2] == 2) {
            const uint64_t out_c = static_cast<uint64_t>(ref.shape[0]);
            const uint64_t in_c = static_cast<uint64_t>(ref.shape[1]);
            const uint64_t kh = static_cast<uint64_t>(ref.shape[3]);
            const uint64_t kw = static_cast<uint64_t>(ref.shape[4]);
            const std::vector<uint64_t> ne4 = {kw, kh, in_c, out_c};
            for (int t = 0; t < 2; ++t) {
                OutputTensorSpec spec;
                spec.name = (t == 0) ? "v.patch_embd.weight" : "v.patch_embd.weight.1";
                spec.ne = ne4;
                spec.type = GgmlTypeId::F16;
                spec.produce = [ref, out_c, in_c, kh, kw, t](std::vector<uint8_t>& out, std::string& perr) -> bool {
                    std::vector<float> full;
                    if (!read_tensor_f32_slice(ref, 0, shape_nelems(ref.shape), full, perr)) return false;
                    const size_t plane = static_cast<size_t>(kh * kw);
                    std::vector<float> slice(static_cast<size_t>(out_c * in_c * plane));
                    for (uint64_t oc = 0; oc < out_c; ++oc) {
                        for (uint64_t ic = 0; ic < in_c; ++ic) {
                            const size_t src_off = static_cast<size_t>(((oc * in_c + ic) * 2 + static_cast<uint64_t>(t)) * plane);
                            const size_t dst_off = static_cast<size_t>((oc * in_c + ic) * plane);
                            std::memcpy(slice.data() + dst_off, full.data() + src_off, plane * sizeof(float));
                        }
                    }
                    pack_f32_as_type(slice, GgmlTypeId::F16, out);
                    return true;
                };
                gw.add_tensor(std::move(spec));
            }
        } else if (name == "visual.merger.ln_q.weight") {
            add_direct_tensor(gw, ref, "v.post_ln.weight", GgmlTypeId::F32);
        } else if (name == "visual.merger.ln_q.bias") {
            add_direct_tensor(gw, ref, "v.post_ln.bias", GgmlTypeId::F32);
        } else if (name == "visual.merger.mlp.0.weight") {
            add_direct_tensor(gw, ref, "mm.0.weight", GgmlTypeId::F16);
        } else if (name == "visual.merger.mlp.0.bias") {
            add_direct_tensor(gw, ref, "mm.0.bias", GgmlTypeId::F32);
        } else if (name == "visual.merger.mlp.2.weight") {
            add_direct_tensor(gw, ref, "mm.2.weight", GgmlTypeId::F16);
        } else if (name == "visual.merger.mlp.2.bias") {
            add_direct_tensor(gw, ref, "mm.2.bias", GgmlTypeId::F32);
        } else {
            int il = -1;
            std::string_view rest;
            if (parse_block_index(name, "visual.blocks.", il, rest)) {
                const std::string p = "v.blk." + std::to_string(il) + ".";
                if (rest == "norm1.weight") add_direct_tensor(gw, ref, p + "ln1.weight", GgmlTypeId::F32);
                else if (rest == "norm1.bias") add_direct_tensor(gw, ref, p + "ln1.bias", GgmlTypeId::F32);
                else if (rest == "norm2.weight") add_direct_tensor(gw, ref, p + "ln2.weight", GgmlTypeId::F32);
                else if (rest == "norm2.bias") add_direct_tensor(gw, ref, p + "ln2.bias", GgmlTypeId::F32);
                else if (rest == "attn.qkv.weight" || rest == "attn.qkv.bias") {
                    const bool is_w = (rest == "attn.qkv.weight");
                    const GgmlTypeId dt = is_w ? GgmlTypeId::F16 : GgmlTypeId::F32;
                    const uint64_t rows = static_cast<uint64_t>(ref.shape[0]);
                    const uint64_t cols = is_w ? static_cast<uint64_t>(ref.shape[1]) : 1ULL;
                    if (rows % 3 != 0) {
                        err = "Qwen2/2.5-VL qkv dim not divisible by 3: " + ref.raw_name;
                        return false;
                    }
                    const uint64_t chunk_r = rows / 3;
                    const char* names[3] = {"attn_q.", "attn_k.", "attn_v."};
                    for (int qi = 0; qi < 3; ++qi) {
                        OutputTensorSpec spec;
                        spec.name = p + names[qi] + (is_w ? "weight" : "bias");
                        spec.ne = is_w ? std::vector<uint64_t>{cols, chunk_r} : std::vector<uint64_t>{chunk_r};
                        spec.type = dt;
                        spec.produce = [ref, qi, chunk_r, cols, dt](std::vector<uint8_t>& out, std::string& perr) -> bool {
                            std::vector<float> part;
                            if (!read_tensor_f32_slice(ref, static_cast<uint64_t>(qi) * chunk_r * cols, chunk_r * cols, part, perr)) {
                                return false;
                            }
                            pack_f32_as_type(part, dt, out);
                            return true;
                        };
                        gw.add_tensor(std::move(spec));
                    }
                } else if (rest == "attn.proj.weight") add_direct_tensor(gw, ref, p + "attn_out.weight", GgmlTypeId::F16);
                else if (rest == "attn.proj.bias") add_direct_tensor(gw, ref, p + "attn_out.bias", GgmlTypeId::F32);
                else if (rest == "mlp.fc1.weight" || rest == "mlp.up_proj.weight") add_direct_tensor(gw, ref, p + "ffn_up.weight", GgmlTypeId::F16);
                else if (rest == "mlp.fc1.bias" || rest == "mlp.up_proj.bias") add_direct_tensor(gw, ref, p + "ffn_up.bias", GgmlTypeId::F32);
                else if (rest == "mlp.fc2.weight" || rest == "mlp.down_proj.weight") add_direct_tensor(gw, ref, p + "ffn_down.weight", GgmlTypeId::F16);
                else if (rest == "mlp.fc2.bias" || rest == "mlp.down_proj.bias") add_direct_tensor(gw, ref, p + "ffn_down.bias", GgmlTypeId::F32);
                else if (rest == "mlp.gate_proj.weight") add_direct_tensor(gw, ref, p + "ffn_gate.weight", GgmlTypeId::F16);
                else if (rest == "mlp.gate_proj.bias") add_direct_tensor(gw, ref, p + "ffn_gate.bias", GgmlTypeId::F32);
            }
        }
    }
    return true;
}

bool build_muse_glimmer_mmproj(const VisionSourceBundle& bundle,
                               const DetectedFamily& fam,
                               StreamingGgufWriter& gw,
                               std::string& err) {
    const JsonValue& cfg = bundle.config_json;
    const JsonValue& vc = cfg.at_or_null("vision_config");
    const JsonValue& tc = cfg.at_or_null("text_config");

    const uint32_t patch_size = static_cast<uint32_t>(json_int_first(vc, {"patch_size"}, 14));
    const uint32_t patch_temporal = static_cast<uint32_t>(json_int_first(vc, {"patch_temporal"}, 2));
    const uint32_t merge_size = static_cast<uint32_t>(json_int_first(vc, {"merge_size"}, 2));
    const uint32_t pos_h = static_cast<uint32_t>(json_int_first(vc, {"pos_emb_height"}, 32));
    const uint32_t n_embd = static_cast<uint32_t>(json_int_first(vc, {"hidden_size"}, 1536));
    const uint32_t n_ff = static_cast<uint32_t>(json_int_first(vc, {"intermediate_size"}, 8960));
    const uint32_t n_layer = static_cast<uint32_t>(json_int_first(vc, {"num_hidden_layers"}, 50));
    const uint32_t n_head = static_cast<uint32_t>(json_int_first(vc, {"num_attention_heads"}, 16));
    const uint32_t proj_dim = static_cast<uint32_t>(json_int_first(tc, {"hidden_size"}, json_int_first(cfg, {"hidden_size"}, 6656)));
    const float eps = static_cast<float>(json_num_first(vc, {"layer_norm_eps"}, 1e-5));
    const uint32_t image_size = pos_h * patch_size * merge_size;

    const auto mean = read_rgb_triplet(bundle.preproc_json, "image_mean", {0.5f, 0.5f, 0.5f});
    const auto stdv = read_rgb_triplet(bundle.preproc_json, "image_std", {0.5f, 0.5f, 0.5f});

    gw.add_str("general.architecture", "clip");
    gw.add_str("general.type", "mmproj");
    gw.add_u32("general.file_type", 1u);
    gw.add_bool("clip.has_vision_encoder", true);
    gw.add_str("clip.projector_type", fam.projector_type);
    gw.add_u32("clip.vision.projection_dim", proj_dim);
    gw.add_u32("clip.vision.image_size", image_size);
    gw.add_u32("clip.vision.patch_size", patch_size);
    gw.add_u32("clip.vision.embedding_length", n_embd);
    gw.add_u32("clip.vision.feed_forward_length", n_ff);
    gw.add_u32("clip.vision.block_count", n_layer);
    gw.add_u32("clip.vision.attention.head_count", n_head);
    gw.add_u32("clip.vision.spatial_merge_size", merge_size);
    gw.add_f32("clip.vision.attention.layer_norm_epsilon", eps);
    gw.add_arr_f32("clip.vision.image_mean", {mean[0], mean[1], mean[2]});
    gw.add_arr_f32("clip.vision.image_std", {stdv[0], stdv[1], stdv[2]});

    for (const auto& [name, ref] : bundle.tensors) {
        if (name == "model.vision_tower.patch_embedder.patch_embedding.weight") {
            if (ref.shape.size() != 2) {
                err = "Expected MuseGlimmer patch_embedding.weight to be 2D";
                return false;
            }
            const uint64_t out_c = static_cast<uint64_t>(ref.shape[0]);
            const uint64_t expected_cols = static_cast<uint64_t>(patch_temporal) * 3ULL * patch_size * patch_size;
            if (static_cast<uint64_t>(ref.shape[1]) != expected_cols) {
                err = "MuseGlimmer patch_embedding cols mismatch: " + std::to_string(ref.shape[1]) +
                      " != " + std::to_string(expected_cols);
                return false;
            }
            OutputTensorSpec spec;
            spec.name = "v.patch_embd.weight";
            spec.ne = {patch_size, patch_size, 3ULL, out_c};
            spec.type = GgmlTypeId::F16;
            spec.produce = [ref, out_c, patch_temporal, patch_size](std::vector<uint8_t>& out, std::string& perr) -> bool {
                std::vector<float> full;
                if (!read_tensor_f32_slice(ref, 0, shape_nelems(ref.shape), full, perr)) return false;
                const size_t spatial = static_cast<size_t>(3ULL * patch_size * patch_size);
                std::vector<float> summed(static_cast<size_t>(out_c) * spatial, 0.0f);
                for (uint64_t oc = 0; oc < out_c; ++oc) {
                    for (uint32_t t = 0; t < patch_temporal; ++t) {
                        const size_t src_off = (static_cast<size_t>(oc) * patch_temporal + t) * spatial;
                        const size_t dst_off = static_cast<size_t>(oc) * spatial;
                        for (size_t i = 0; i < spatial; ++i) {
                            summed[dst_off + i] += full[src_off + i];
                        }
                    }
                }
                pack_f32_as_type(summed, GgmlTypeId::F16, out);
                return true;
            };
            gw.add_tensor(std::move(spec));
        } else if (name == "model.vision_tower.patch_embedder.position_embedding_table.weight") {
            add_direct_tensor(gw, ref, "v.position_embd.weight", GgmlTypeId::F32);
        } else if (name == "model.vision_tower.ln_pre.weight") {
            add_direct_tensor(gw, ref, "v.pre_ln.weight", GgmlTypeId::F32);
        } else if (name == "model.vision_tower.ln_pre.bias") {
            add_direct_tensor(gw, ref, "v.pre_ln.bias", GgmlTypeId::F32);
        } else if (name == "model.vision_tower.ln_post.weight") {
            add_direct_tensor(gw, ref, "v.post_ln.weight", GgmlTypeId::F32);
        } else if (name == "model.vision_tower.ln_post.bias") {
            add_direct_tensor(gw, ref, "v.post_ln.bias", GgmlTypeId::F32);
        } else if (name == "model.vision_adapter.fc1.weight") {
            add_direct_tensor(gw, ref, "mm.0.weight", GgmlTypeId::F16);
        } else if (name == "model.vision_adapter.fc2.weight") {
            add_direct_tensor(gw, ref, "mm.1.weight", GgmlTypeId::F16);
        } else if (name == "model.vision_projection.weight") {
            add_direct_tensor(gw, ref, "mm.2.weight", GgmlTypeId::F16);
        } else {
            int il = -1;
            std::string_view rest;
            if (parse_block_index(name, "model.vision_tower.layers.", il, rest)) {
                const std::string p = "v.blk." + std::to_string(il) + ".";
                if (rest == "norm1.weight") add_direct_tensor(gw, ref, p + "ln1.weight", GgmlTypeId::F32);
                else if (rest == "norm1.bias") add_direct_tensor(gw, ref, p + "ln1.bias", GgmlTypeId::F32);
                else if (rest == "norm2.weight") add_direct_tensor(gw, ref, p + "ln2.weight", GgmlTypeId::F32);
                else if (rest == "norm2.bias") add_direct_tensor(gw, ref, p + "ln2.bias", GgmlTypeId::F32);
                else if (rest == "attn.q_proj.weight" || rest == "attn.k_proj.weight" ||
                         rest == "attn.q_proj.bias" || rest == "attn.k_proj.bias") {
                    const bool is_q = starts_with(rest, "attn.q_proj.");
                    const bool is_w = ends_with(rest, ".weight");
                    const GgmlTypeId dt = is_w ? GgmlTypeId::F16 : GgmlTypeId::F32;
                    OutputTensorSpec spec;
                    spec.name = p + (is_q ? "attn_q." : "attn_k.") + (is_w ? "weight" : "bias");
                    spec.ne = reverse_shape_to_ggml(ref.shape);
                    spec.type = dt;
                    spec.produce = [ref, is_w, n_head, dt](std::vector<uint8_t>& out, std::string& perr) -> bool {
                        std::vector<float> src, dst;
                        if (!read_tensor_f32_slice(ref, 0, shape_nelems(ref.shape), src, perr)) return false;
                        const size_t rows = static_cast<size_t>(ref.shape[0]);
                        const size_t cols = is_w ? static_cast<size_t>(ref.shape[1]) : 1u;
                        unpermute_for_rope_f32(src, rows, cols, n_head, dst);
                        pack_f32_as_type(dst, dt, out);
                        return true;
                    };
                    gw.add_tensor(std::move(spec));
                } else if (rest == "attn.v_proj.weight") add_direct_tensor(gw, ref, p + "attn_v.weight", GgmlTypeId::F16);
                else if (rest == "attn.v_proj.bias") add_direct_tensor(gw, ref, p + "attn_v.bias", GgmlTypeId::F32);
                else if (rest == "attn.proj.weight") add_direct_tensor(gw, ref, p + "attn_out.weight", GgmlTypeId::F16);
                else if (rest == "attn.proj.bias") add_direct_tensor(gw, ref, p + "attn_out.bias", GgmlTypeId::F32);
                else if (rest == "mlp.fc1.weight") add_direct_tensor(gw, ref, p + "ffn_up.weight", GgmlTypeId::F16);
                else if (rest == "mlp.fc1.bias") add_direct_tensor(gw, ref, p + "ffn_up.bias", GgmlTypeId::F32);
                else if (rest == "mlp.fc2.weight") add_direct_tensor(gw, ref, p + "ffn_down.weight", GgmlTypeId::F16);
                else if (rest == "mlp.fc2.bias") add_direct_tensor(gw, ref, p + "ffn_down.bias", GgmlTypeId::F32);
            }
        }
    }
    return true;
}

bool build_deepseek41v_mmproj(const VisionSourceBundle& bundle,
                              const DetectedFamily& fam,
                              StreamingGgufWriter& gw,
                              std::string& err) {
    const JsonValue& cfg = bundle.config_json;
    const JsonValue& vc = cfg.at_or_null("vision_config");
    const JsonValue& tc = cfg.at_or_null("text_config");

    const uint32_t patch_size = static_cast<uint32_t>(json_int_first(vc, {"patch_size"}, 14));
    const uint32_t ds_ratio = static_cast<uint32_t>(json_int_first(vc, {"downsample_ratio"}, 3));
    const uint32_t n_embd = static_cast<uint32_t>(json_int_first(vc, {"hidden_size"}, 1024));
    const uint32_t n_ff = static_cast<uint32_t>(json_int_first(vc, {"intermediate_size"}, 2816));
    const uint32_t n_layer = static_cast<uint32_t>(json_int_first(vc, {"num_hidden_layers"}, 32));
    const uint32_t n_head = static_cast<uint32_t>(json_int_first(vc, {"num_attention_heads"}, 16));
    const uint32_t min_pixels = static_cast<uint32_t>(json_int_first(vc, {"min_pixels"}, 295936));
    const uint32_t proj_dim = static_cast<uint32_t>(json_int_first(tc, {"hidden_size"}, json_int_first(cfg, {"hidden_size"}, 5120)));
    const uint32_t image_size = patch_size * ds_ratio * 16u;

    const auto mean = read_rgb_triplet(bundle.preproc_json, "image_mean", {0.5f, 0.5f, 0.5f});
    const auto stdv = read_rgb_triplet(bundle.preproc_json, "image_std", {0.5f, 0.5f, 0.5f});

    gw.add_str("general.architecture", "clip");
    gw.add_str("general.type", "mmproj");
    gw.add_u32("general.file_type", 1u);
    gw.add_bool("clip.has_vision_encoder", true);
    gw.add_str("clip.projector_type", fam.projector_type);
    gw.add_bool("clip.use_silu", true);
    gw.add_u32("clip.vision.projection_dim", proj_dim);
    gw.add_u32("clip.vision.image_size", image_size);
    gw.add_u32("clip.vision.patch_size", patch_size);
    gw.add_u32("clip.vision.embedding_length", n_embd);
    gw.add_u32("clip.vision.feed_forward_length", n_ff);
    gw.add_u32("clip.vision.block_count", n_layer);
    gw.add_u32("clip.vision.attention.head_count", n_head);
    gw.add_u32("clip.vision.projector.scale_factor", ds_ratio);
    gw.add_u32("clip.vision.image_min_pixels", min_pixels);
    gw.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gw.add_arr_f32("clip.vision.image_mean", {mean[0], mean[1], mean[2]});
    gw.add_arr_f32("clip.vision.image_std", {stdv[0], stdv[1], stdv[2]});

    for (const auto& [name, ref] : bundle.tensors) {
        if (name == "vision.patch_embed.proj.weight") {
            if (ref.shape.size() != 2 || static_cast<uint64_t>(ref.shape[1]) != 3ULL * patch_size * patch_size) {
                err = "Unexpected DeepSeek-V4.1 patch_embed.proj.weight shape";
                return false;
            }
            const uint64_t out_c = static_cast<uint64_t>(ref.shape[0]);
            add_direct_tensor(gw, ref, "v.patch_embd.weight", GgmlTypeId::F16,
                              {patch_size, patch_size, 3ULL, out_c});
        } else if (name == "vision.patch_embed.proj.bias") {
            add_direct_tensor(gw, ref, "v.patch_embd.bias", GgmlTypeId::F32);
        } else if (name == "vision.norm.weight") {
            add_direct_tensor(gw, ref, "v.post_ln.weight", GgmlTypeId::F32);
        } else if (name == "aligner.w1.weight") {
            add_direct_tensor(gw, ref, "mm.1.weight", GgmlTypeId::F16);
        } else if (name == "aligner.w1.bias") {
            add_direct_tensor(gw, ref, "mm.1.bias", GgmlTypeId::F32);
        } else if (name == "aligner.w2.weight") {
            add_direct_tensor(gw, ref, "mm.2.weight", GgmlTypeId::F16);
        } else if (name == "aligner.w2.bias") {
            add_direct_tensor(gw, ref, "mm.2.bias", GgmlTypeId::F32);
        } else if (name == "image_newline") {
            add_direct_tensor(gw, ref, "v.image_newline", GgmlTypeId::F32);
        } else if (name == "image_start") {
            add_direct_tensor(gw, ref, "v.token_embd.img_start", GgmlTypeId::F32);
        } else if (name == "image_end") {
            add_direct_tensor(gw, ref, "v.token_embd.img_end", GgmlTypeId::F32);
        } else {
            int il = -1;
            std::string_view rest;
            if (parse_block_index(name, "vision.blocks.", il, rest)) {
                const std::string p = "v.blk." + std::to_string(il) + ".";
                if (rest == "norm1.weight") add_direct_tensor(gw, ref, p + "ln1.weight", GgmlTypeId::F32);
                else if (rest == "norm2.weight") add_direct_tensor(gw, ref, p + "ln2.weight", GgmlTypeId::F32);
                else if (rest == "attn.wqkv.weight") add_direct_tensor(gw, ref, p + "attn_qkv.weight", GgmlTypeId::F16);
                else if (rest == "attn.wqkv.bias") add_direct_tensor(gw, ref, p + "attn_qkv.bias", GgmlTypeId::F32);
                else if (rest == "attn.wo.weight") add_direct_tensor(gw, ref, p + "attn_out.weight", GgmlTypeId::F16);
                else if (rest == "attn.wo.bias") add_direct_tensor(gw, ref, p + "attn_out.bias", GgmlTypeId::F32);
                else if (rest == "mlp.w1.weight") {
                    if (ref.shape.size() != 2 || ref.shape[0] % 2 != 0) {
                        err = "DeepSeek-V4.1 mlp.w1.weight shape invalid: " + ref.raw_name;
                        return false;
                    }
                    const uint64_t half_r = static_cast<uint64_t>(ref.shape[0] / 2);
                    const uint64_t cols = static_cast<uint64_t>(ref.shape[1]);
                    const char* names[2] = {"ffn_gate.weight", "ffn_up.weight"};
                    for (int si = 0; si < 2; ++si) {
                        OutputTensorSpec spec;
                        spec.name = p + names[si];
                        spec.ne = {cols, half_r};
                        spec.type = GgmlTypeId::F16;
                        spec.produce = [ref, si, half_r, cols](std::vector<uint8_t>& out, std::string& perr) -> bool {
                            std::vector<float> part;
                            if (!read_tensor_f32_slice(ref, static_cast<uint64_t>(si) * half_r * cols, half_r * cols, part, perr)) {
                                return false;
                            }
                            pack_f32_as_type(part, GgmlTypeId::F16, out);
                            return true;
                        };
                        gw.add_tensor(std::move(spec));
                    }
                } else if (rest == "mlp.w2.weight") {
                    add_direct_tensor(gw, ref, p + "ffn_down.weight", GgmlTypeId::F16);
                }
            }
        }
    }
    return true;
}

} // namespace

EmbeddedVisionProbe probe_embedded_safetensors_vision(const std::string& path_or_manifest) {
    EmbeddedVisionProbe probe;
    VisionSourceBundle bundle;
    if (!load_vision_source_bundle(path_or_manifest, bundle, /*probe_only=*/true)) {
        return probe;
    }
    if (bundle.tensors.empty() && bundle.probed_vision_tensor_count == 0) {
        return probe;
    }
    const DetectedFamily fam = detect_vision_family(bundle);
    probe.vision_tensor_count = !bundle.tensors.empty() ? bundle.tensors.size() : bundle.probed_vision_tensor_count;
    probe.vision_weight_bytes = bundle.total_vision_bytes;
    if (fam.kind == VisionFamily::Unknown) {
        probe.reason_if_unsupported = fam.reason_if_unsupported;
        return probe;
    }
    probe.has_vision = true;
    probe.projector_type = fam.projector_type;
    probe.family = fam.family_name;
    return probe;
}

EmbeddedVisionMaterializeResult materialize_embedded_safetensors_mmproj(
    const std::string& path_or_manifest,
    const std::string& cache_dir_override,
    bool allow_disk_cache,
    bool verbose) {
    EmbeddedVisionMaterializeResult res;
    VisionSourceBundle bundle;
    if (!load_vision_source_bundle(path_or_manifest, bundle)) {
        res.error = bundle.error;
        return res;
    }
    if (bundle.tensors.empty()) {
        res.error = "No embedded vision tensors found in SafeTensors source.";
        return res;
    }
    const DetectedFamily fam = detect_vision_family(bundle);
    if (fam.kind == VisionFamily::Unknown) {
        res.error = fam.reason_if_unsupported.empty()
                        ? "Unsupported embedded vision architecture."
                        : fam.reason_if_unsupported;
        return res;
    }

    const uint64_t fp = compute_bundle_fingerprint(bundle, fam);
    const std::string fname = "mmproj-" + fam.projector_type + "-" + hex64(fp) + ".gguf";
    namespace fs = std::filesystem;
    std::string target_path;
    if (allow_disk_cache) {
        const std::string cdir = resolve_mmproj_cache_dir(cache_dir_override);
        std::error_code ec;
        fs::create_directories(cdir, ec);
        target_path = (fs::path(cdir) / fname).string();
        if (fs::exists(target_path, ec) && file_has_gguf_magic(target_path)) {
            res.ok = true;
            res.cache_hit = true;
            res.is_ephemeral = false;
            res.mmproj_path = target_path;
            res.projector_type = fam.projector_type;
            res.file_bytes = fs::file_size(target_path, ec);
            if (verbose) {
                std::fprintf(stderr, "[phollama] Embedded vision (%s): loaded from cache %s (%.1f MiB)\n",
                             fam.projector_type.c_str(), target_path.c_str(),
                             static_cast<double>(res.file_bytes) / (1024.0 * 1024.0));
            }
            return res;
        }
    } else {
        std::error_code tec;
        const fs::path tmp_root = fs::temp_directory_path(tec);
        const fs::path tmp_base = tec ? fs::path(".") : tmp_root;
        target_path = (tmp_base / ("phollama-mmproj-" +
                                   std::to_string(static_cast<unsigned long>(phollama_getpid())) +
                                   "-" + hex64(fp) + ".gguf")).string();
        res.is_ephemeral = true;
    }

    StreamingGgufWriter gw;
    bool built = false;
    switch (fam.kind) {
        case VisionFamily::Qwen3VL:
            built = build_qwen3vl_mmproj(bundle, fam, gw, res.error);
            break;
        case VisionFamily::Qwen2VL:
        case VisionFamily::Qwen25VL:
            built = build_qwen2vl_mmproj(bundle, fam, gw, res.error);
            break;
        case VisionFamily::MuseGlimmer:
            built = build_muse_glimmer_mmproj(bundle, fam, gw, res.error);
            break;
        case VisionFamily::DeepSeek41V:
            built = build_deepseek41v_mmproj(bundle, fam, gw, res.error);
            break;
        default:
            res.error = "Unsupported vision family";
            built = false;
            break;
    }
    if (!built || gw.tensor_count() == 0) {
        if (res.error.empty()) res.error = "No vision tensors mapped for projector type " + fam.projector_type;
        return res;
    }

    const std::string tmp_path = target_path + ".tmp." + std::to_string(static_cast<unsigned long>(phollama_getpid()));
    uint64_t written_bytes = 0;
    if (!gw.write(tmp_path, res.error, written_bytes)) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        return res;
    }
    std::error_code rec;
    fs::rename(tmp_path, target_path, rec);
    if (rec) {
        fs::remove(tmp_path, rec);
        res.error = "Failed to finalize mmproj cache file: " + target_path;
        return res;
    }

    res.ok = true;
    res.cache_hit = false;
    res.mmproj_path = target_path;
    res.projector_type = fam.projector_type;
    res.tensor_count = gw.tensor_count();
    res.file_bytes = written_bytes;
    if (verbose) {
        std::fprintf(stderr, "[phollama] Embedded vision (%s): materialized %zu tensors -> %s (%.1f MiB)\n",
                     fam.projector_type.c_str(), res.tensor_count, target_path.c_str(),
                     static_cast<double>(res.file_bytes) / (1024.0 * 1024.0));
    }
    return res;
}

} // namespace phollama
