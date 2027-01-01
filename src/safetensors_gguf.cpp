#include "phollama/safetensors_gguf.hpp"
#include "phollama/safetensors_vision.hpp"
#include "phollama/disk_cache_guard.hpp"
#include "phollama/fusion.hpp"
#include "phollama/imatrix.hpp"
#include "phollama/json.hpp"
#include "phollama/model_convert_profile.hpp"
#include "phollama/pull.hpp"
#include "phollama/tensor.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !defined(_WIN32)
#include <fcntl.h>
#endif
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <unordered_set>
#include <sstream>
#include <stdexcept>
#include <thread>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "posix_compat.hpp"
#include <filesystem>
#if !defined(_WIN32)
#include <sys/ioctl.h>
#endif
#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#elif defined(PHOLLAMA_HAS_ICU)
#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#include <unicode/utf16.h>
#endif
#include <unordered_map>

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#endif

namespace phollama {

namespace {

// GGUF & GGML wire constants (verified against third_party/llama.cpp)
constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" LE
constexpr uint32_t kGgufVersion = 3;
constexpr size_t kGgufAlignment = 32;

enum GgufTypeCode : uint32_t {
    kGgufTypeUint8   = 0,
    kGgufTypeInt8    = 1,
    kGgufTypeUint16  = 2,
    kGgufTypeInt16   = 3,
    kGgufTypeUint32  = 4,
    kGgufTypeInt32   = 5,
    kGgufTypeFloat32 = 6,
    kGgufTypeBool    = 7,
    kGgufTypeString  = 8,
    kGgufTypeArray   = 9,
    kGgufTypeUint64  = 10,
    kGgufTypeInt64   = 11,
    kGgufTypeFloat64 = 12,
};

enum GgmlTypeCode : uint32_t {
    kGgmlTypeF32      = 0,
    kGgmlTypeF16      = 1,
    kGgmlTypeQ4_0     = 2,
    kGgmlTypeQ4_1     = 3,
    kGgmlTypeQ8_0     = 8,
    kGgmlTypeQ2_K     = 10,
    kGgmlTypeQ3_K     = 11,
    kGgmlTypeQ4_K     = 12,
    kGgmlTypeQ6_K     = 14,
    kGgmlTypeIQ2_XXS  = 16,
    kGgmlTypeIQ2_XS   = 17,
    kGgmlTypeIQ3_XXS  = 18,
    kGgmlTypeIQ1_S    = 19,
    kGgmlTypeIQ2_S    = 22,
    kGgmlTypeI64      = 27,
    kGgmlTypeBF16     = 30,
    kGgmlTypeMXFP4    = 39,
    kGgmlTypeNVFP4    = 40,
    kGgmlTypeQ2_0     = 42,
    kGgmlTypeMlxNvfp4 = 44,
    kGgmlTypeMlxMxfp8 = 45,
};

enum GgufTokenType : int32_t {
    kTokenNormal      = 1,
    kTokenUnknown     = 2,
    kTokenControl     = 3,
    kTokenUserDefined = 4,
    kTokenUnused      = 5,
    kTokenByte        = 6,
};

#if defined(PHOLLAMA_HAS_LLAMACPP)
static_assert(kGgmlTypeF32      == static_cast<uint32_t>(GGML_TYPE_F32), "GGML_TYPE_F32 mismatch");
static_assert(kGgmlTypeF16      == static_cast<uint32_t>(GGML_TYPE_F16), "GGML_TYPE_F16 mismatch");
static_assert(kGgmlTypeQ4_0     == static_cast<uint32_t>(GGML_TYPE_Q4_0), "GGML_TYPE_Q4_0 mismatch");
static_assert(kGgmlTypeQ4_1     == static_cast<uint32_t>(GGML_TYPE_Q4_1), "GGML_TYPE_Q4_1 mismatch");
static_assert(kGgmlTypeQ8_0     == static_cast<uint32_t>(GGML_TYPE_Q8_0), "GGML_TYPE_Q8_0 mismatch");
static_assert(kGgmlTypeQ2_K     == static_cast<uint32_t>(GGML_TYPE_Q2_K), "GGML_TYPE_Q2_K mismatch");
static_assert(kGgmlTypeQ3_K     == static_cast<uint32_t>(GGML_TYPE_Q3_K), "GGML_TYPE_Q3_K mismatch");
static_assert(kGgmlTypeQ4_K     == static_cast<uint32_t>(GGML_TYPE_Q4_K), "GGML_TYPE_Q4_K mismatch");
static_assert(kGgmlTypeQ6_K     == static_cast<uint32_t>(GGML_TYPE_Q6_K), "GGML_TYPE_Q6_K mismatch");
static_assert(kGgmlTypeIQ2_XXS  == static_cast<uint32_t>(GGML_TYPE_IQ2_XXS), "GGML_TYPE_IQ2_XXS mismatch");
static_assert(kGgmlTypeIQ2_XS   == static_cast<uint32_t>(GGML_TYPE_IQ2_XS), "GGML_TYPE_IQ2_XS mismatch");
static_assert(kGgmlTypeIQ3_XXS  == static_cast<uint32_t>(GGML_TYPE_IQ3_XXS), "GGML_TYPE_IQ3_XXS mismatch");
static_assert(kGgmlTypeIQ1_S    == static_cast<uint32_t>(GGML_TYPE_IQ1_S), "GGML_TYPE_IQ1_S mismatch");
static_assert(kGgmlTypeIQ2_S    == static_cast<uint32_t>(GGML_TYPE_IQ2_S), "GGML_TYPE_IQ2_S mismatch");
static_assert(kGgmlTypeBF16     == static_cast<uint32_t>(GGML_TYPE_BF16), "GGML_TYPE_BF16 mismatch");
static_assert(kGgmlTypeMXFP4    == static_cast<uint32_t>(GGML_TYPE_MXFP4), "GGML_TYPE_MXFP4 mismatch");
static_assert(kGgmlTypeNVFP4    == static_cast<uint32_t>(GGML_TYPE_NVFP4), "GGML_TYPE_NVFP4 mismatch");
static_assert(kGgmlTypeQ2_0     == static_cast<uint32_t>(GGML_TYPE_Q2_0), "GGML_TYPE_Q2_0 mismatch");
static_assert(kGgmlTypeMlxNvfp4 == static_cast<uint32_t>(GGML_TYPE_MLX_NVFP4), "GGML_TYPE_MLX_NVFP4 mismatch");
static_assert(kGgmlTypeMlxMxfp8 == static_cast<uint32_t>(GGML_TYPE_MLX_MXFP8), "GGML_TYPE_MLX_MXFP8 mismatch");
#endif

constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline const std::array<float, 256>& ue4m3_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (size_t u = 0; u < 256; ++u) {
            if (u == 0 || u == 0x7F) {
                t[u] = 0.0f;
            } else {
                const int e = static_cast<int>((u >> 3) & 0xFu);
                const int m = static_cast<int>(u & 0x7u);
                if (e == 0) {
                    t[u] = std::ldexp(static_cast<float>(m), -9);
                } else {
                    t[u] = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
                }
            }
        }
        return t;
    }();
    return lut;
}

inline const std::array<float, 256>& f8_e4m3_lut() {
    static const std::array<float, 256> lut = []() {
        const auto& u = ue4m3_lut();
        std::array<float, 256> t{};
        for (size_t b = 0; b < 256; ++b) {
            const float v = u[b & 0x7Fu];
            t[b] = (b & 0x80u) ? -v : v;
        }
        return t;
    }();
    return lut;
}

inline const std::array<float, 256>& ue8m0_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (size_t e = 0; e < 256; ++e) {
            t[e] = (e == 255) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 127);
        }
        return t;
    }();
    return lut;
}

inline float ue4m3_to_f32(uint8_t u) {
    return ue4m3_lut()[u];
}

inline float f8_e4m3_to_f32(uint8_t b) {
    return f8_e4m3_lut()[b];
}

inline float ue8m0_to_f32(uint8_t e) {
    return ue8m0_lut()[e];
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Single IEEE 754 encoder shared with the tensor kernels (round to nearest, ties to even).
inline uint16_t f32_to_f16(float f) {
    return fp32_to_fp16(f);
}

std::string ascii_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool is_regular_file(const std::string& path, uint64_t* size_out = nullptr) {
    PhollamaStat st {};
    if (phollama_stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (size_out) *size_out = static_cast<uint64_t>(st.st_size);
    return true;
}

bool is_dir(const std::string& path) {
    PhollamaStat st {};
    return phollama_stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string join_path(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.back() == '/') return a + b;
    return a + "/" + b;
}

std::string parent_path(const std::string& p) {
    std::string s = p;
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    size_t slash = s.find_last_of("/\\");
    if (slash == std::string::npos) return "";
    if (slash == 0) return "/";
    return s.substr(0, slash);
}

std::string base_name(const std::string& p) {
    std::string s = p;
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    size_t slash = s.find_last_of("/\\");
    return (slash == std::string::npos) ? s : s.substr(slash + 1);
}

std::string read_text_file(const std::string& path, size_t max_bytes = 256 * 1024 * 1024) {
    uint64_t sz = 0;
    if (!is_regular_file(path, &sz)) {
        throw std::runtime_error("File does not exist: " + path);
    }
    if (sz > max_bytes) {
        throw std::runtime_error("File too large to read into memory: " + path);
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    std::string out(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(out.data(), static_cast<std::streamsize>(sz))) {
        throw std::runtime_error("Failed reading file: " + path);
    }
    return out;
}

void read_file_slice(const std::string& path, uint64_t offset, void* dst, size_t nbytes) {
    if (nbytes == 0) return;
#if !defined(_WIN32)
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open file for reading slice: " + path);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, static_cast<char*>(dst) + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            ::close(fd);
            throw std::runtime_error("Failed reading slice from: " + path);
        }
        done += static_cast<size_t>(r);
    }
    ::close(fd);
#else
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file for reading slice: " + path);
    ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!ifs || !ifs.read(static_cast<char*>(dst), static_cast<std::streamsize>(nbytes))) {
        throw std::runtime_error("Failed reading slice from: " + path);
    }
#endif
}

#if !defined(_WIN32)
struct ScopedNoCacheFd {
    int fd = -1;
    std::string path;

    ScopedNoCacheFd() = default;
    explicit ScopedNoCacheFd(const std::string& p) : path(p) {
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Cannot open file for streaming read: " + p);
        }
#if defined(__APPLE__)
        // Bypass macOS unified buffer cache so streaming multi-GB experts never causes swap.
        ::fcntl(fd, F_NOCACHE, 1);
        ::fcntl(fd, F_RDAHEAD, 1);
#endif
    }
    ~ScopedNoCacheFd() {
        if (fd >= 0) ::close(fd);
    }
    ScopedNoCacheFd(const ScopedNoCacheFd&) = delete;
    ScopedNoCacheFd& operator=(const ScopedNoCacheFd&) = delete;

    void pread_exact(uint64_t offset, void* dst, size_t nbytes) const {
        if (nbytes == 0) return;
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t r = ::pread(
                fd, static_cast<char*>(dst) + done, nbytes - done, static_cast<off_t>(offset + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                throw std::runtime_error("Failed streaming pread from: " + path);
            }
            done += static_cast<size_t>(r);
        }
    }
};
#endif

std::string digest_to_blob_name(const std::string& digest) {
    std::string out = digest;
    for (char& c : out) {
        if (c == ':') c = '-';
    }
    return out;
}

std::string find_ollama_store_root(const std::string& manifest_path) {
    std::string cur = parent_path(manifest_path);
    for (int depth = 0; depth < 12 && !cur.empty(); ++depth) {
        if (is_ollama_models_root(cur)) return cur;
        std::string next = parent_path(cur);
        if (next == cur) break;
        cur = next;
    }
    return "";
}

std::string derive_ollama_model_id(const std::string& manifest_path, const std::string& store_root) {
    if (store_root.empty() || !starts_with(manifest_path, store_root)) {
        return base_name(manifest_path);
    }
    std::string rel = manifest_path.substr(store_root.size());
    while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());

    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos < rel.size()) {
        size_t next = rel.find('/', pos);
        if (next == std::string::npos) {
            parts.push_back(rel.substr(pos));
            break;
        }
        if (next > pos) parts.push_back(rel.substr(pos, next - pos));
        pos = next + 1;
    }
    // Expected: [manifests|manifests-v2, registry, namespace, model, tag]
    if (parts.size() >= 5 && (parts[0] == "manifests" || parts[0] == "manifests-v2")) {
        const std::string& ns = parts[2];
        std::string model = parts[3];
        for (size_t i = 4; i + 1 < parts.size(); ++i) {
            model += "/" + parts[i];
        }
        const std::string& tag = parts.back();
        if (ns == "library") {
            return model + ":" + tag;
        }
        return ns + "/" + model + ":" + tag;
    }
    if (parts.size() >= 2) {
        return parts[parts.size() - 2] + ":" + parts.back();
    }
    return base_name(manifest_path);
}

void collect_files_recursive(const std::string& dir, std::vector<std::string>& out) {
    std::error_code ec;
    std::vector<std::string> subdirs;
    std::vector<std::string> files;
    for (const auto& ent : std::filesystem::directory_iterator(std::filesystem::path(dir), ec)) {
        if (ec) break;
        std::string name = ent.path().filename().string();
        if (name == "." || name == ".." || (!name.empty() && name[0] == '.')) continue;
        std::string full = join_path(dir, name);
        if (is_dir(full)) subdirs.push_back(std::move(full));
        else if (is_regular_file(full)) files.push_back(std::move(full));
    }
    std::sort(files.begin(), files.end());
    std::sort(subdirs.begin(), subdirs.end());
    for (auto& f : files) out.push_back(std::move(f));
    for (const auto& sd : subdirs) collect_files_recursive(sd, out);
}

bool parse_v2_manifest_object(const JsonValue& root,
                              const std::string& store_root,
                              const std::string& model_id,
                              OllamaManifestInfo& out,
                              std::string* err) {
    if (!root.is_object()) {
        if (err) *err = "Manifest is not a JSON object";
        return false;
    }
    const JsonValue& layers = root.at_or_null("layers");
    if (!layers.is_array() || layers.as_array().empty()) {
        if (err) *err = "Manifest has no layers";
        return false;
    }

    out = OllamaManifestInfo{};
    out.store_root = store_root;
    out.model_id = model_id;

    std::string blobs_dir = join_path(store_root, "blobs");
    const JsonValue& cfg_obj = root.at_or_null("config");
    if (cfg_obj.is_object()) {
        std::string cfg_digest = cfg_obj.at_or_null("digest").as_string();
        if (!cfg_digest.empty()) {
            std::string cfg_path = join_path(blobs_dir, digest_to_blob_name(cfg_digest));
            if (is_regular_file(cfg_path)) {
                out.config_blob_path = cfg_path;
                try {
                    JsonValue cfg = JsonValue::parse(read_text_file(cfg_path, 4 * 1024 * 1024));
                    out.file_type = cfg.at_or_null("file_type").as_string();
                } catch (...) {
                }
            }
        }
    }

    for (const auto& layer : layers.as_array()) {
        if (!layer.is_object()) continue;
        std::string mt = layer.at_or_null("mediaType").as_string();
        std::string digest = layer.at_or_null("digest").as_string();
        std::string lname = layer.at_or_null("name").as_string();
        uint64_t lsize = static_cast<uint64_t>(std::max<int64_t>(0, layer.at_or_null("size").as_int(0)));
        if (digest.empty()) continue;
        std::string bpath = join_path(blobs_dir, digest_to_blob_name(digest));

        if (mt == "application/vnd.ollama.image.model") {
            out.is_gguf = true;
            out.gguf_blob_path = bpath;
            out.total_weight_bytes += lsize;
        } else if (mt == "application/vnd.ollama.image.tensor") {
            out.tensor_blobs.emplace_back(lname, bpath);
            out.total_weight_bytes += lsize;
        } else if (mt == "application/vnd.ollama.image.json") {
            if (!lname.empty()) out.json_blobs[lname] = bpath;
        } else if (mt == "application/vnd.ollama.image.template") {
            out.template_blob_path = bpath;
        } else if (mt == "application/vnd.ollama.image.params") {
            out.params_blob_path = bpath;
        } else if (mt == "application/vnd.ollama.image.system") {
            out.system_blob_path = bpath;
        }
    }

    if (out.is_gguf) {
        if (!is_regular_file(out.gguf_blob_path)) {
            if (err) *err = "GGUF blob missing on disk: " + out.gguf_blob_path;
            return false;
        }
        return true;
    }

    if (out.tensor_blobs.empty() || !out.json_blobs.count("config.json")) {
        if (err) *err = "Manifest is neither GGUF nor SafeTensors with config.json";
        return false;
    }
    if (!is_regular_file(out.json_blobs.at("config.json")) ||
        !is_regular_file(out.tensor_blobs.front().second)) {
        if (err) *err = "Referenced SafeTensors/config blobs missing on disk";
        return false;
    }
    return true;
}

// Pure C++ Q8_0 / Q4_0 row quantizers (for photon-only fallback or ggml parity)
#if !defined(PHOLLAMA_HAS_LLAMACPP)
void quantize_row_q8_0_cpp(const float* src, uint8_t* dst, size_t k) {
    const size_t nb = k / 32;
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t d16 = f32_to_f16(d);
        uint8_t* blk = dst + i * 34;
        std::memcpy(blk, &d16, 2);
        for (int j = 0; j < 32; ++j) {
            int v = static_cast<int>(std::roundf(x[j] * id));
            v = std::max(-127, std::min(127, v));
            blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(v));
        }
    }
}

void quantize_row_q4_0_cpp(const float* src, uint8_t* dst, size_t k) {
    const size_t nb = k / 32;
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src + i * 32;
        float amax = 0.0f;
        float max_v = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = std::fabs(x[j]);
            if (av > amax) {
                amax = av;
                max_v = x[j];
            }
        }
        const float d = max_v / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t d16 = f32_to_f16(d);
        uint8_t* blk = dst + i * 18;
        std::memcpy(blk, &d16, 2);
        for (int j = 0; j < 16; ++j) {
            const float x0 = x[j] * id;
            const float x1 = x[j + 16] * id;
            const int xi0 = std::min(15, std::max(0, static_cast<int>(x0 + 8.5f)));
            const int xi1 = std::min(15, std::max(0, static_cast<int>(x1 + 8.5f)));
            blk[2 + j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
        }
    }
}
#endif

template <typename Fn>
void parallel_for_rows(size_t total_rows, size_t min_rows_per_thread, Fn&& fn) {
    unsigned int hw = std::thread::hardware_concurrency();
    size_t max_threads = std::min<size_t>(8, hw > 0 ? static_cast<size_t>(hw) : 1);
    if (max_threads <= 1 || total_rows < min_rows_per_thread * 2) {
        fn(0, total_rows);
        return;
    }
    size_t n_threads = std::min(max_threads, total_rows / min_rows_per_thread);
    if (n_threads <= 1) {
        fn(0, total_rows);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1);
    size_t chunk = (total_rows + n_threads - 1) / n_threads;
    for (size_t t = 1; t < n_threads; ++t) {
        size_t r0 = t * chunk;
        size_t r1 = std::min(total_rows, r0 + chunk);
        if (r0 >= r1) break;
        workers.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    fn(0, std::min(total_rows, chunk));
    for (auto& w : workers) w.join();
}

void quantize_f32_rows(uint32_t ggml_type, const float* src, uint8_t* dst, size_t nrows, size_t ncols) {
    if (nrows == 0 || ncols == 0) return;
    if (ggml_type != kGgmlTypeQ8_0 && ggml_type != kGgmlTypeQ4_0 && ggml_type != kGgmlTypeQ4_1) {
        throw std::runtime_error("Unsupported target quantization type");
    }
    const size_t row_bytes = (ggml_type == kGgmlTypeQ8_0) ? ((ncols / 32) * 34)
                           : (ggml_type == kGgmlTypeQ4_1) ? ((ncols / 32) * 20)
                                                          : ((ncols / 32) * 18);
#if defined(PHOLLAMA_HAS_LLAMACPP)
    const enum ggml_type gtype = (ggml_type == kGgmlTypeQ8_0) ? GGML_TYPE_Q8_0
                               : (ggml_type == kGgmlTypeQ4_1) ? GGML_TYPE_Q4_1
                                                              : GGML_TYPE_Q4_0;
    ggml_quantize_init(gtype);
#endif
    auto run_range = [&](size_t r0, size_t r1) {
        if (r0 >= r1) return;
#if defined(PHOLLAMA_HAS_LLAMACPP)
        ggml_quantize_chunk(gtype, src + r0 * ncols, dst + r0 * row_bytes, 0,
                            static_cast<int64_t>(r1 - r0), static_cast<int64_t>(ncols), nullptr);
#else
        if (ggml_type == kGgmlTypeQ8_0) {
            for (size_t r = r0; r < r1; ++r) {
                quantize_row_q8_0_cpp(src + r * ncols, dst + r * row_bytes, ncols);
            }
        } else {
            for (size_t r = r0; r < r1; ++r) {
                quantize_row_q4_0_cpp(src + r * ncols, dst + r * row_bytes, ncols);
            }
        }
#endif
    };

    if (nrows >= 2048 && nrows * ncols >= 262144) {
        parallel_for_rows(nrows, 256, run_range);
    } else {
        run_range(0, nrows);
    }
}

size_t ggml_row_bytes(uint32_t ggml_type, size_t n_cols) {
    switch (ggml_type) {
        case kGgmlTypeF32:      return n_cols * 4;
        case kGgmlTypeF16:      return n_cols * 2;
        case kGgmlTypeBF16:     return n_cols * 2;
        case kGgmlTypeQ4_0:     return (n_cols / 32) * 18;
        case kGgmlTypeQ4_1:     return (n_cols / 32) * 20;
        case kGgmlTypeQ8_0:     return (n_cols / 32) * 34;
        case kGgmlTypeQ2_K:     return (n_cols / 256) * 84;
        case kGgmlTypeQ3_K:     return (n_cols / 256) * 110;
        case kGgmlTypeQ4_K:     return (n_cols / 256) * 144;
        case kGgmlTypeQ6_K:     return (n_cols / 256) * 210;
        case kGgmlTypeIQ2_XXS:  return (n_cols / 256) * 66;
        case kGgmlTypeIQ2_XS:   return (n_cols / 256) * 74;
        case kGgmlTypeIQ3_XXS:  return (n_cols / 256) * 98;
        case kGgmlTypeIQ1_S:    return (n_cols / 256) * 50;
        case kGgmlTypeIQ2_S:    return (n_cols / 256) * 82;
        case kGgmlTypeNVFP4:    return (n_cols / 64) * 36;
        case kGgmlTypeMXFP4:    return (n_cols / 32) * 17;
        case kGgmlTypeQ2_0:     return (n_cols / 64) * 18;
        case kGgmlTypeMlxNvfp4: return (n_cols / 16) * 8;
        case kGgmlTypeMlxMxfp8: return (n_cols / 32) * 32;
        default: throw std::runtime_error("Unsupported GGML type code: " + std::to_string(ggml_type));
    }
}

bool resolve_moe_quant_type(const std::string& normalized_mode,
                            bool is_down_proj,
                            uint32_t& out_ggml_type,
                            size_t& out_blck_size) {
    if (normalized_mode == "mixed") {
        // down_proj in Q4_0 avoids Q3_K's heavy Metal bit-unpacking while improving precision
        out_ggml_type = is_down_proj ? kGgmlTypeQ4_0 : kGgmlTypeQ2_K;
        out_blck_size = is_down_proj ? 32 : 256;
        return true;
    }
    if (normalized_mode == "q4_0") {
        out_ggml_type = kGgmlTypeQ4_0;
        out_blck_size = 32;
        return true;
    }
    if (normalized_mode == "iq3_xxs") {
        out_ggml_type = kGgmlTypeIQ3_XXS;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "q2_k") {
        out_ggml_type = kGgmlTypeQ2_K;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "q3_k") {
        out_ggml_type = kGgmlTypeQ3_K;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "iq2_s") {
        out_ggml_type = kGgmlTypeIQ2_S;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "iq2_xs") {
        out_ggml_type = kGgmlTypeIQ2_XS;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "iq2_xxs") {
        out_ggml_type = kGgmlTypeIQ2_XXS;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "iq1_s") {
        out_ggml_type = kGgmlTypeIQ1_S;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "q2_0") {
        out_ggml_type = kGgmlTypeQ2_0;
        out_blck_size = 64;
        return true;
    }
    return false;
}

bool resolve_dense_quant_type(const std::string& normalized_mode,
                              uint32_t& out_ggml_type,
                              size_t& out_blck_size) {
    if (normalized_mode == "q4_0") {
        out_ggml_type = kGgmlTypeQ4_0;
        out_blck_size = 32;
        return true;
    }
    if (normalized_mode == "q4_k") {
        out_ggml_type = kGgmlTypeQ4_K;
        out_blck_size = 256;
        return true;
    }
    if (normalized_mode == "q8_0") {
        out_ggml_type = kGgmlTypeQ8_0;
        out_blck_size = 32;
        return true;
    }
    return false;
}

// SafeTensors file / blob metadata structures
struct StTensorEntry {
    std::string file_path;
    uint64_t data_start = 0;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
    std::string dtype; // BF16, F16, F32, I64, U32, U8, F8_E4M3
    std::vector<int64_t> shape;
};

struct StQuantBundle {
    std::string quant_type; // "", "nvfp4", "mxfp8", "fp8_block32", "fp8_e8m0_row", "mxfp4_dsv4", "mlx_affine4", "mlx_affine8"
    StTensorEntry weight;
    bool has_scale = false;
    StTensorEntry scale;
    bool has_bias = false;
    StTensorEntry bias;
    bool has_global_scale = false;
    StTensorEntry global_scale;
    uint32_t group_size = 0;
};

void parse_safetensors_header(const std::string& file_path,
                              std::map<std::string, StTensorEntry>& raw_tensors,
                              std::map<std::string, std::string>& file_meta) {
    uint64_t fsize = 0;
    if (!is_regular_file(file_path, &fsize) || fsize < 8) {
        throw std::runtime_error("Invalid SafeTensors file: " + file_path);
    }
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open SafeTensors file: " + file_path);

    uint64_t hdr_len = 0;
    if (!ifs.read(reinterpret_cast<char*>(&hdr_len), 8) || hdr_len == 0 ||
        hdr_len > 128ULL * 1024ULL * 1024ULL || 8 + hdr_len > fsize) {
        throw std::runtime_error("Invalid SafeTensors header length in: " + file_path);
    }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    if (!ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len))) {
        throw std::runtime_error("Failed reading SafeTensors header: " + file_path);
    }
    JsonValue hdr = JsonValue::parse(hdr_str);
    if (!hdr.is_object()) {
        throw std::runtime_error("SafeTensors header is not a JSON object: " + file_path);
    }
    uint64_t data_start = 8 + hdr_len;

    for (const auto& [k, v] : hdr.as_object()) {
        if (k == "__metadata__") {
            if (v.is_object()) {
                for (const auto& [mk, mv] : v.as_object()) {
                    if (mv.is_string()) file_meta[mk] = mv.as_string();
                }
            }
            continue;
        }
        if (!v.is_object()) continue;
        const JsonValue& offs = v.at_or_null("data_offsets");
        const JsonValue& shp = v.at_or_null("shape");
        if (!offs.is_array() || offs.as_array().size() != 2 || !shp.is_array()) continue;

        StTensorEntry ent;
        ent.file_path = file_path;
        ent.data_start = data_start;
        ent.offset_begin = static_cast<uint64_t>(offs.as_array()[0].as_int(0));
        ent.offset_end = static_cast<uint64_t>(offs.as_array()[1].as_int(0));
        ent.dtype = v.at_or_null("dtype").as_string();
        for (const auto& d : shp.as_array()) {
            ent.shape.push_back(d.as_int(1));
        }
        raw_tensors[k] = std::move(ent);
    }
}

void add_bundle_from_entries(const std::string& base_name_hint,
                             const std::map<std::string, StTensorEntry>& raw,
                             const std::map<std::string, std::string>& meta,
                             std::map<std::string, StQuantBundle>& bundles) {
    std::string qt = ascii_lower(meta.count("quant_type") ? meta.at("quant_type") : "");
    for (const auto& [tname, ent] : raw) {
        if (ends_with(tname, ".global_scale") || ends_with(tname, ".weight_scale_2") ||
            ends_with(tname, ".scale") || ends_with(tname, ".weight_scale") ||
            ends_with(tname, ".input_scale")) {
            continue;
        }
        if (ends_with(tname, ".scales") || ends_with(tname, ".biases")) {
            const size_t suf_len = 7; // ".scales" and ".biases" are both 7 chars
            const std::string wname = tname.substr(0, tname.size() - suf_len) + ".weight";
            if (raw.find(wname) != raw.end()) {
                continue;
            }
        }
        if (ends_with(tname, ".qscale_weight") || ends_with(tname, ".qscale_act")) {
            const size_t suf_len = ends_with(tname, ".qscale_weight") ? 13 : 10;
            const std::string wname = tname.substr(0, tname.size() - suf_len) + "weight";
            auto wit = raw.find(wname);
            if (wit != raw.end() &&
                (wit->second.dtype == "BF16" || wit->second.dtype == "F16" || wit->second.dtype == "F32")) {
                continue;
            }
        }
        StQuantBundle b;
        b.quant_type = qt;
        b.weight = ent;

        auto attach_scale = [&](const std::string& cand) -> bool {
            auto it = raw.find(cand);
            if (it != raw.end()) {
                b.has_scale = true;
                b.scale = it->second;
                return true;
            }
            return false;
        };
        auto attach_gscale = [&](const std::string& cand) -> bool {
            auto it = raw.find(cand);
            if (it != raw.end()) {
                b.has_global_scale = true;
                b.global_scale = it->second;
                return true;
            }
            return false;
        };

        if (!attach_scale(tname + ".scale")) {
            if (ends_with(tname, ".weight")) {
                std::string stem = tname.substr(0, tname.size() - 7);
                if (!attach_scale(stem + ".weight_scale")) {
                    if (!attach_scale(stem + ".scale")) {
                        attach_scale(stem + ".scales");
                    }
                }
                auto bit = raw.find(stem + ".biases");
                if (bit != raw.end()) {
                    b.has_bias = true;
                    b.bias = bit->second;
                }
            }
        }
        if (!attach_gscale(tname + ".global_scale")) {
            if (ends_with(tname, ".weight")) {
                std::string stem = tname.substr(0, tname.size() - 7);
                attach_gscale(stem + ".weight_scale_2");
            }
        }
        if (b.quant_type.empty() && b.has_scale) {
            if (ent.dtype == "U32" && b.has_bias && !ent.shape.empty() && !b.scale.shape.empty() &&
                b.scale.shape.back() > 0) {
                const int64_t pk_cols = ent.shape.back();
                const int64_t sc_cols = b.scale.shape.back();
                // pk_cols / sc_cols == (bits * group_size) / 32
                if (pk_cols > 0 && pk_cols % sc_cols == 0) {
                    const int64_t ratio = pk_cols / sc_cols;
                    if (ratio == 8) {
                        b.quant_type = "mlx_affine4";
                        b.group_size = 64u;
                    } else if (ratio == 4) {
                        b.quant_type = "mlx_affine4";
                        b.group_size = 32u;
                    } else if (ratio == 16) {
                        b.quant_type = "mlx_affine4";
                        b.group_size = 128u;
                    }
                }
            } else if (ent.dtype == "U32") {
                b.quant_type = b.has_global_scale ? "nvfp4" : "mxfp8";
            } else if (ent.dtype == "F8_E4M3" &&
                       (b.scale.dtype == "U8" || b.scale.dtype == "F8_E8M0") &&
                       ent.shape.size() == 2 && b.scale.shape.size() == 2) {
                if (tname.find(".engram.embed.") != std::string::npos) {
                    b.quant_type = "fp8_e8m0_row";
                } else {
                    b.quant_type = "fp8_block32";
                }
            } else if ((ent.dtype == "U8" || ent.dtype == "I8") &&
                       (b.scale.dtype == "U8" || b.scale.dtype == "F8_E8M0") &&
                       ent.shape.size() == 2 && b.scale.shape.size() == 2 &&
                       b.scale.shape[0] == ent.shape[0] &&
                       b.scale.shape[1] * 16 == ent.shape[1]) {
                b.quant_type = "mxfp4_dsv4";
            }
        }
        if ((b.quant_type == "nvfp4" || b.quant_type == "mxfp8") && (!b.has_scale || ent.dtype != "U32")) {
            b.quant_type.clear();
        }
        std::string key = tname.empty() ? base_name_hint : tname;
        bundles[key] = std::move(b);
    }
}

// Abstract GGUF KV sink shared between GGUF binary serializer and in-memory gguf_context
using KvWriter = GgufKvSink;

#if defined(PHOLLAMA_HAS_LLAMACPP)
class GgufCtxKvWriter final : public KvWriter {
public:
    explicit GgufCtxKvWriter(struct gguf_context* ctx) : ctx_(ctx) {}
    void add_kv_string(std::string_view k, std::string_view v) override {
        std::string ks(k);
        std::string vs(v);
        gguf_set_val_str(ctx_, ks.c_str(), vs.c_str());
    }
    void add_kv_u32(std::string_view k, uint32_t v) override { gguf_set_val_u32(ctx_, std::string(k).c_str(), v); }
    void add_kv_i32(std::string_view k, int32_t v) override { gguf_set_val_i32(ctx_, std::string(k).c_str(), v); }
    void add_kv_f32(std::string_view k, float v) override { gguf_set_val_f32(ctx_, std::string(k).c_str(), v); }
    void add_kv_bool(std::string_view k, bool v) override { gguf_set_val_bool(ctx_, std::string(k).c_str(), v); }
    void add_kv_array_str(std::string_view k, const std::vector<std::string>& vals) override {
        std::vector<const char*> ptrs;
        ptrs.reserve(vals.size());
        for (const auto& s : vals) ptrs.push_back(s.c_str());
        const char* dummy = "";
        gguf_set_arr_str(ctx_, std::string(k).c_str(), ptrs.empty() ? &dummy : ptrs.data(), ptrs.size());
    }
    void add_kv_array_f32(std::string_view k, const std::vector<float>& vals) override {
        const float dummy = 0.0f;
        gguf_set_arr_data(ctx_, std::string(k).c_str(), GGUF_TYPE_FLOAT32, vals.empty() ? &dummy : vals.data(), vals.size());
    }
    void add_kv_array_i32(std::string_view k, const std::vector<int32_t>& vals) override {
        const int32_t dummy = 0;
        gguf_set_arr_data(ctx_, std::string(k).c_str(), GGUF_TYPE_INT32, vals.empty() ? &dummy : vals.data(), vals.size());
    }
    void add_kv_array_u32(std::string_view k, const std::vector<uint32_t>& vals) override {
        const uint32_t dummy = 0;
        gguf_set_arr_data(ctx_, std::string(k).c_str(), GGUF_TYPE_UINT32, vals.empty() ? &dummy : vals.data(), vals.size());
    }
    void add_kv_array_u64(std::string_view k, const std::vector<uint64_t>& vals) override {
        const uint64_t dummy = 0;
        gguf_set_arr_data(ctx_, std::string(k).c_str(), GGUF_TYPE_UINT64, vals.empty() ? &dummy : vals.data(), vals.size());
    }
    void add_kv_array_bool(std::string_view k, const std::vector<uint8_t>& vals) override {
        const uint8_t dummy = 0;
        gguf_set_arr_data(ctx_, std::string(k).c_str(), GGUF_TYPE_BOOL, vals.empty() ? &dummy : vals.data(), vals.size());
    }

private:
    struct gguf_context* ctx_ = nullptr;
};
#endif

// GGUF v3 binary serializer
class GgufHeaderWriter final : public KvWriter {
public:
    void reserve_header_placeholder() {
        buf_.assign(24, 0); // magic(4) + ver(4) + tensor_count(8) + kv_count(8)
    }

    void write_u8(uint8_t v) { buf_.push_back(v); }
    void write_i8(int8_t v) { buf_.push_back(static_cast<uint8_t>(v)); }
    void write_bool(bool v) { buf_.push_back(v ? 1 : 0); }

    template <typename T>
    void write_pod(T v) {
        size_t pos = buf_.size();
        buf_.resize(pos + sizeof(T));
        std::memcpy(buf_.data() + pos, &v, sizeof(T));
    }

    void write_str_raw(std::string_view s) {
        write_pod<uint64_t>(static_cast<uint64_t>(s.size()));
        if (!s.empty()) {
            size_t pos = buf_.size();
            buf_.resize(pos + s.size());
            std::memcpy(buf_.data() + pos, s.data(), s.size());
        }
    }

    void add_kv_string(std::string_view k, std::string_view v) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeString);
        write_str_raw(v);
        ++kv_count_;
    }

    void add_kv_u32(std::string_view k, uint32_t v) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeUint32);
        write_pod<uint32_t>(v);
        ++kv_count_;
    }

    void add_kv_i32(std::string_view k, int32_t v) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeInt32);
        write_pod<int32_t>(v);
        ++kv_count_;
    }

    void add_kv_f32(std::string_view k, float v) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeFloat32);
        write_pod<float>(v);
        ++kv_count_;
    }

    void add_kv_bool(std::string_view k, bool v) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeBool);
        write_bool(v);
        ++kv_count_;
    }

    void add_kv_array_str(std::string_view k, const std::vector<std::string>& vals) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeArray);
        write_pod<uint32_t>(kGgufTypeString);
        write_pod<uint64_t>(vals.size());
        for (const auto& s : vals) write_str_raw(s);
        ++kv_count_;
    }

    void add_kv_array_f32(std::string_view k, const std::vector<float>& vals) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeArray);
        write_pod<uint32_t>(kGgufTypeFloat32);
        write_pod<uint64_t>(vals.size());
        for (float f : vals) write_pod<float>(f);
        ++kv_count_;
    }

    void add_kv_array_i32(std::string_view k, const std::vector<int32_t>& vals) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeArray);
        write_pod<uint32_t>(kGgufTypeInt32);
        write_pod<uint64_t>(vals.size());
        for (int32_t v : vals) write_pod<int32_t>(v);
        ++kv_count_;
    }

    void add_kv_array_u32(std::string_view k, const std::vector<uint32_t>& vals) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeArray);
        write_pod<uint32_t>(kGgufTypeUint32);
        write_pod<uint64_t>(vals.size());
        for (uint32_t v : vals) write_pod<uint32_t>(v);
        ++kv_count_;
    }

    void add_kv_array_u64(std::string_view k, const std::vector<uint64_t>& vals) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeArray);
        write_pod<uint32_t>(kGgufTypeUint64);
        write_pod<uint64_t>(vals.size());
        for (uint64_t v : vals) write_pod<uint64_t>(v);
        ++kv_count_;
    }

    void add_kv_array_bool(std::string_view k, const std::vector<uint8_t>& vals) override {
        write_str_raw(k);
        write_pod<uint32_t>(kGgufTypeArray);
        write_pod<uint32_t>(kGgufTypeBool);
        write_pod<uint64_t>(vals.size());
        for (uint8_t v : vals) write_u8(v ? 1 : 0);
        ++kv_count_;
    }

    void add_tensor_info(std::string_view name,
                         const std::vector<uint64_t>& gguf_dims,
                         uint32_t ggml_type,
                         uint64_t data_offset) {
        write_str_raw(name);
        write_pod<uint32_t>(static_cast<uint32_t>(gguf_dims.size()));
        for (uint64_t d : gguf_dims) write_pod<uint64_t>(d);
        write_pod<uint32_t>(ggml_type);
        write_pod<uint64_t>(data_offset);
        ++tensor_count_;
    }

    void finalize() {
        while (buf_.size() % kGgufAlignment != 0) buf_.push_back(0);
        std::memcpy(buf_.data() + 0, &kGgufMagic, 4);
        std::memcpy(buf_.data() + 4, &kGgufVersion, 4);
        std::memcpy(buf_.data() + 8, &tensor_count_, 8);
        std::memcpy(buf_.data() + 16, &kv_count_, 8);
    }

    std::vector<uint8_t>& bytes() { return buf_; }
    const std::vector<uint8_t>& bytes() const { return buf_; }

private:
    std::vector<uint8_t> buf_;
    uint64_t tensor_count_ = 0;
    uint64_t kv_count_ = 0;
};

// Planned tensor descriptor for streaming
enum class TensorTransform {
    None,
    NormPlusOne,
    NegExp,
    SqueezeTo2D,
    VHeadRowReorderFull,    // all rows reordered with head_dim
    VHeadRowReorderTailV,   // rows [2*key_dim ..) reordered with head_v_dim
    VHeadColReorder,        // columns reordered with head_v_dim
    SplitRowRange,          // slice rows [row_begin, row_begin + row_count)
    SyntheticF32,           // constant float vector (rope_freqs or global_scale)
    MlxScaleTensor,         // read global_scale from F32 blob (or fallback 1.0f)
    ConcatShardsQ4_0,       // multi-shard PLE table streamed one shard at a time
    ConcatColsBF16,         // concatenate bundle and bundle_b along columns (ne[0])
    ConcatRows,             // concatenate bundle and bundle_b along rows (ne[1])
    QuantizeBF16ToQ4_0,     // convert BF16 weight matrix to Q4_0 rows in streaming chunks
    QuantizeMoeExperts,     // stream & quantize MoE routed experts in-memory to compact GGML type
    QuantizeDense,          // stream & quantize dense weight projection on load
    DequantFP8Block32,      // stream & dequantize FP8 E4M3 + 2D UE8M0 block scale -> BF16/F32
    FoldMulF32,             // compute F32 elementwise product of bundle and bundle_b (engram gate)
    ExternalMoeMxfp4,       // stream packed MXFP4 per-expert MoE tensors from SafeTensors
    SigmoidF32,             // 1 / (1 + exp(-x)) -> F32
    TwoSigmoidF32,          // 2 / (1 + exp(-x)) -> F32
    DiagRetentionMixF32,    // [N] retention_logit -> [N, N] diagonal F32 matrix
    InterleavedHeadReorder, // reshape (n_heads, group_size, -1, cols) -> transpose(0, 1)
    UnpermuteRope,          // invert HF rotate_half Q/K layout to llama.cpp interleaved (NORM) layout
    PermuteRope,            // convert interleaved Q/K layout to NeoX (rotate_half) layout
    ConcatConv1dQkv,        // concat q_conv1d, reorder(k_conv1d), reorder(v_conv1d) along rows -> F32
};

struct VirtualTensorPlan {
    std::string gguf_name;
    std::vector<uint64_t> gguf_dims; // GGUF order: {ne0, ne1, ...}
    uint32_t ggml_type = kGgmlTypeF32;
    uint64_t rel_offset = 0;         // relative to data_start_offset
    uint64_t byte_size = 0;
    bool is_mtp = false;

    TensorTransform xform = TensorTransform::None;
    TensorTransform pre_xform = TensorTransform::None;
    StQuantBundle bundle;
    StQuantBundle bundle_b;          // second input bundle for ConcatColsBF16 / ConcatRows / FoldMulF32 / ConcatConv1dQkv
    StQuantBundle bundle_c;          // third input bundle for ConcatConv1dQkv (v_conv1d)
    size_t concat_cols_a = 0;
    size_t concat_cols_b = 0;
    size_t concat_rows_a = 0;
    size_t concat_rows_b = 0;
    size_t fp8_block_r = 32;
    size_t fp8_block_c = 32;

    // Extra parameters for transforms
    size_t split_row_begin = 0;
    size_t split_row_count = 0;
    uint32_t v_num_k_heads = 0;
    uint32_t v_num_v_heads = 0;
    uint32_t v_head_dim = 0;
    size_t v_row_offset = 0;
    uint32_t reorder_n_heads = 0;
    uint32_t reorder_group_size = 0;
    float max_forget = 0.1f;

    std::vector<float> synthetic_f32;
    std::vector<StQuantBundle> shards;  // for ConcatShardsQ4_0
    std::vector<StQuantBundle> experts; // for ExternalMoeMxfp4
};

// Read raw tensor payload into F32 (handles BF16, F16, F32, NVFP4, MXFP8, FP8 block32 / rowwise)
std::vector<float> load_bundle_as_f32(const StQuantBundle& b, size_t n_rows, size_t n_cols,
                                      size_t block_r = 32, size_t block_c = 32) {
    const size_t total = n_rows * n_cols;
    std::vector<float> out(total, 0.0f);

    if (b.quant_type == "nvfp4") {
        std::vector<uint8_t> pk(b.weight.offset_end - b.weight.offset_begin);
        read_file_slice(b.weight.file_path, b.weight.data_start + b.weight.offset_begin, pk.data(), pk.size());
        std::vector<uint8_t> sc(b.scale.offset_end - b.scale.offset_begin);
        read_file_slice(b.scale.file_path, b.scale.data_start + b.scale.offset_begin, sc.data(), sc.size());

        std::vector<float> gs(1, 1.0f);
        if (b.has_global_scale) {
            size_t gs_n = (b.global_scale.offset_end - b.global_scale.offset_begin) / 4;
            gs.resize(std::max<size_t>(1, gs_n), 1.0f);
            read_file_slice(b.global_scale.file_path,
                            b.global_scale.data_start + b.global_scale.offset_begin,
                            gs.data(), gs_n * 4);
        }
        const size_t pk_row = n_cols / 2;
        const size_t sc_row = n_cols / 16;
        const size_t n_experts = (b.weight.shape.size() == 3) ? static_cast<size_t>(b.weight.shape[0]) : 1;
        const size_t rows_per_exp = (n_experts > 0) ? (n_rows / n_experts) : n_rows;
        for (size_t r = 0; r < n_rows; ++r) {
            size_t exp_idx = (gs.size() > 1) ? (r / std::max<size_t>(1, rows_per_exp)) : 0;
            float g = (exp_idx < gs.size()) ? gs[exp_idx] : gs[0];
            dequant_mlx_nvfp4_row(pk.data() + r * pk_row, sc.data() + r * sc_row, g,
                                  out.data() + r * n_cols, n_cols);
        }
        return out;
    }

    if (b.quant_type == "mlx_affine4" && b.has_scale && b.has_bias) {
        const size_t group_size = (b.group_size > 0) ? static_cast<size_t>(b.group_size) : 64u;
        const size_t sc_elem_bytes = (b.scale.dtype == "F32") ? 4u : 2u;
        std::vector<uint8_t> pk(b.weight.offset_end - b.weight.offset_begin);
        read_file_slice(b.weight.file_path, b.weight.data_start + b.weight.offset_begin, pk.data(), pk.size());
        std::vector<uint8_t> sc(b.scale.offset_end - b.scale.offset_begin);
        read_file_slice(b.scale.file_path, b.scale.data_start + b.scale.offset_begin, sc.data(), sc.size());
        std::vector<uint8_t> bi(b.bias.offset_end - b.bias.offset_begin);
        read_file_slice(b.bias.file_path, b.bias.data_start + b.bias.offset_begin, bi.data(), bi.size());
        auto read_sb = [&](const uint8_t* p, size_t idx) -> float {
            if (b.scale.dtype == "F32") {
                float f = 0.0f;
                std::memcpy(&f, p + idx * 4, 4);
                return f;
            }
            uint16_t h = 0;
            std::memcpy(&h, p + idx * 2, 2);
            return (b.scale.dtype == "F16") ? f16_to_f32(h) : bf16_to_f32(h);
        };
        const size_t pk_row = (n_cols / 8) * 4;
        const size_t n_groups = n_cols / group_size;
        const size_t sc_row = n_groups * sc_elem_bytes;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wr = reinterpret_cast<const uint32_t*>(pk.data() + r * pk_row);
            const uint8_t* sr = sc.data() + r * sc_row;
            const uint8_t* br = bi.data() + r * sc_row;
            float* dst = out.data() + r * n_cols;
            for (size_t g = 0; g < n_groups; ++g) {
                const float d = read_sb(sr, g);
                const float m = read_sb(br, g);
                const size_t c0 = g * group_size;
                for (size_t k = 0; k < group_size; ++k) {
                    const uint32_t word = wr[(c0 + k) >> 3];
                    const uint32_t q = (word >> (((c0 + k) & 7u) * 4u)) & 0xFu;
                    dst[c0 + k] = static_cast<float>(q) * d + m;
                }
            }
        }
        return out;
    }

    if (b.quant_type == "mxfp8" || b.quant_type == "fp8_e8m0_row") {
        std::vector<uint8_t> pk(b.weight.offset_end - b.weight.offset_begin);
        read_file_slice(b.weight.file_path, b.weight.data_start + b.weight.offset_begin, pk.data(), pk.size());
        std::vector<uint8_t> sc(b.scale.offset_end - b.scale.offset_begin);
        read_file_slice(b.scale.file_path, b.scale.data_start + b.scale.offset_begin, sc.data(), sc.size());
        const size_t pk_row = n_cols;
        const size_t sc_row = n_cols / 32;
        for (size_t r = 0; r < n_rows; ++r) {
            dequant_mlx_mxfp8_row(pk.data() + r * pk_row, sc.data() + r * sc_row,
                                  out.data() + r * n_cols, n_cols);
        }
        return out;
    }

    if (b.quant_type == "fp8_block32") {
        std::vector<uint8_t> fp8(b.weight.offset_end - b.weight.offset_begin);
        read_file_slice(b.weight.file_path, b.weight.data_start + b.weight.offset_begin, fp8.data(), fp8.size());
        std::vector<uint8_t> sc(b.scale.offset_end - b.scale.offset_begin);
        read_file_slice(b.scale.file_path, b.scale.data_start + b.scale.offset_begin, sc.data(), sc.size());
        dequant_fp8_block32_e8m0(fp8.data(), sc.data(), out.data(), n_rows, n_cols, block_r, block_c);
        return out;
    }

    const size_t raw_bytes = static_cast<size_t>(b.weight.offset_end - b.weight.offset_begin);
    std::vector<uint8_t> raw(raw_bytes);
    read_file_slice(b.weight.file_path, b.weight.data_start + b.weight.offset_begin, raw.data(), raw_bytes);

    if (b.weight.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), std::min(raw_bytes, total * 4));
    } else if (b.weight.dtype == "BF16") {
        const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < total; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (b.weight.dtype == "F16") {
        const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < total; ++i) out[i] = f16_to_f32(p[i]);
    } else {
        throw std::runtime_error("Unsupported SafeTensors float dtype: " + b.weight.dtype);
    }
    return out;
}

void build_vhead_perm(uint32_t num_k_heads, uint32_t num_v_heads, uint32_t head_dim, std::vector<size_t>& dst_to_src) {
    const size_t num_v_per_k = num_v_heads / num_k_heads;
    const size_t total = static_cast<size_t>(num_v_heads) * head_dim;
    dst_to_src.resize(total);
    for (size_t k = 0; k < num_k_heads; ++k) {
        for (size_t vl = 0; vl < num_v_per_k; ++vl) {
            for (size_t d = 0; d < head_dim; ++d) {
                size_t old_idx = (k * num_v_per_k + vl) * head_dim + d;
                size_t new_idx = (vl * num_k_heads + k) * head_dim + d;
                dst_to_src[new_idx] = old_idx;
            }
        }
    }
}

void reorder_interleaved_head_updates_f32(uint32_t n_heads,
                                          uint32_t group_size,
                                          size_t n_rows,
                                          size_t n_cols,
                                          std::vector<float>& f32) {
    if (n_heads == 0 || group_size <= 1 || n_rows % (n_heads * group_size) != 0) {
        return;
    }
    const size_t rows_per_hu = n_rows / (static_cast<size_t>(n_heads) * group_size);
    std::vector<float> src = f32;
    const size_t row_bytes = n_cols * sizeof(float);
    for (size_t h = 0; h < n_heads; ++h) {
        for (size_t u = 0; u < group_size; ++u) {
            for (size_t p = 0; p < rows_per_hu; ++p) {
                const size_t src_r = ((h * group_size) + u) * rows_per_hu + p;
                const size_t dst_r = ((u * n_heads) + h) * rows_per_hu + p;
                std::memcpy(f32.data() + dst_r * n_cols, src.data() + src_r * n_cols, row_bytes);
            }
        }
    }
}

void unpermute_for_rope_f32(uint32_t n_heads_u,
                            size_t n_rows,
                            size_t n_cols,
                            std::vector<float>& f32) {
    const size_t n_heads = static_cast<size_t>(n_heads_u);
    if (n_heads == 0) return;
    if (n_rows == 1) {
        if (n_cols % (n_heads * 2) != 0) return;
        const size_t head_dim = n_cols / n_heads;
        const size_t half = head_dim / 2;
        std::vector<float> tmp = f32;
        for (size_t h = 0; h < n_heads; ++h) {
            const size_t base = h * head_dim;
            for (size_t p = 0; p < half; ++p) {
                f32[base + p * 2] = tmp[base + p];
                f32[base + p * 2 + 1] = tmp[base + half + p];
            }
        }
        return;
    }
    if (n_rows % (n_heads * 2) != 0) return;
    const size_t head_dim = n_rows / n_heads;
    const size_t half = head_dim / 2;
    std::vector<float> tmp = f32;
    for (size_t h = 0; h < n_heads; ++h) {
        const size_t base = h * head_dim;
        for (size_t p = 0; p < half; ++p) {
            const size_t dst0 = base + p * 2;
            const size_t dst1 = dst0 + 1;
            const size_t src0 = base + p;
            const size_t src1 = base + half + p;
            std::memcpy(f32.data() + dst0 * n_cols, tmp.data() + src0 * n_cols, n_cols * sizeof(float));
            std::memcpy(f32.data() + dst1 * n_cols, tmp.data() + src1 * n_cols, n_cols * sizeof(float));
        }
    }
}

void permute_for_rope_f32(uint32_t n_heads_u,
                          size_t n_rows,
                          size_t n_cols,
                          std::vector<float>& f32) {
    const size_t n_heads = static_cast<size_t>(n_heads_u);
    if (n_heads == 0) return;
    if (n_rows == 1) {
        if (n_cols % (n_heads * 2) != 0) return;
        const size_t head_dim = n_cols / n_heads;
        const size_t half = head_dim / 2;
        std::vector<float> tmp = f32;
        for (size_t h = 0; h < n_heads; ++h) {
            const size_t base = h * head_dim;
            for (size_t p = 0; p < half; ++p) {
                f32[base + p] = tmp[base + p * 2];
                f32[base + half + p] = tmp[base + p * 2 + 1];
            }
        }
        return;
    }
    if (n_rows % (n_heads * 2) != 0) return;
    const size_t head_dim = n_rows / n_heads;
    const size_t half = head_dim / 2;
    std::vector<float> tmp = f32;
    for (size_t h = 0; h < n_heads; ++h) {
        const size_t base = h * head_dim;
        for (size_t p = 0; p < half; ++p) {
            const size_t src0 = base + p * 2;
            const size_t src1 = src0 + 1;
            const size_t dst0 = base + p;
            const size_t dst1 = base + half + p;
            std::memcpy(f32.data() + dst0 * n_cols, tmp.data() + src0 * n_cols, n_cols * sizeof(float));
            std::memcpy(f32.data() + dst1 * n_cols, tmp.data() + src1 * n_cols, n_cols * sizeof(float));
        }
    }
}

void apply_vhead_f32_transform(const VirtualTensorPlan& plan,
                               TensorTransform xf,
                               size_t n_rows,
                               size_t n_cols,
                               std::vector<float>& f32) {
    if (xf == TensorTransform::UnpermuteRope) {
        unpermute_for_rope_f32(plan.reorder_n_heads, n_rows, n_cols, f32);
        return;
    }
    if (xf == TensorTransform::PermuteRope) {
        permute_for_rope_f32(plan.reorder_n_heads, n_rows, n_cols, f32);
        return;
    }
    if (xf == TensorTransform::InterleavedHeadReorder) {
        reorder_interleaved_head_updates_f32(plan.reorder_n_heads, plan.reorder_group_size, n_rows, n_cols, f32);
        return;
    }
    if (xf == TensorTransform::VHeadRowReorderFull ||
        xf == TensorTransform::VHeadRowReorderTailV) {
        std::vector<size_t> perm;
        build_vhead_perm(plan.v_num_k_heads, plan.v_num_v_heads, plan.v_head_dim, perm);
        std::vector<float> f32_copy = f32;
        for (size_t i = 0; i < perm.size(); ++i) {
            size_t dst_r = plan.v_row_offset + i;
            size_t src_r = plan.v_row_offset + perm[i];
            std::memcpy(f32.data() + dst_r * n_cols, f32_copy.data() + src_r * n_cols, n_cols * sizeof(float));
        }
    } else if (xf == TensorTransform::VHeadColReorder) {
        std::vector<size_t> perm;
        build_vhead_perm(plan.v_num_k_heads, plan.v_num_v_heads, plan.v_head_dim, perm);
        std::vector<float> row_tmp(n_cols);
        for (size_t r = 0; r < n_rows; ++r) {
            float* row_p = f32.data() + r * n_cols;
            std::memcpy(row_tmp.data(), row_p, n_cols * sizeof(float));
            for (size_t c = 0; c < n_cols; ++c) {
                row_p[c] = row_tmp[perm[c]];
            }
        }
    }
}

std::vector<uint8_t> materialize_tensor_bytes(const VirtualTensorPlan& plan) {
    std::vector<uint8_t> out(plan.byte_size, 0);

    if (plan.xform == TensorTransform::SyntheticF32) {
        std::memcpy(out.data(), plan.synthetic_f32.data(),
                    std::min<size_t>(out.size(), plan.synthetic_f32.size() * sizeof(float)));
        return out;
    }

    if (plan.xform == TensorTransform::MlxScaleTensor) {
        if (plan.bundle.has_global_scale) {
            size_t gs_bytes = static_cast<size_t>(
                plan.bundle.global_scale.offset_end - plan.bundle.global_scale.offset_begin);
            read_file_slice(plan.bundle.global_scale.file_path,
                            plan.bundle.global_scale.data_start + plan.bundle.global_scale.offset_begin,
                            out.data(), std::min(out.size(), gs_bytes));
        } else {
            float one = 1.0f;
            for (size_t off = 0; off + 4 <= out.size(); off += 4) {
                std::memcpy(out.data() + off, &one, 4);
            }
        }
        return out;
    }

    if (plan.xform == TensorTransform::ConcatColsBF16) {
        size_t n_rows = 1;
        for (size_t i = 1; i < plan.gguf_dims.size(); ++i) {
            n_rows *= static_cast<size_t>(plan.gguf_dims[i]);
        }
        const size_t a_bytes = n_rows * plan.concat_cols_a * 2;
        const size_t b_bytes = n_rows * plan.concat_cols_b * 2;
        std::vector<uint8_t> raw_a(a_bytes);
        std::vector<uint8_t> raw_b(b_bytes);
        read_file_slice(plan.bundle.weight.file_path,
                        plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                        raw_a.data(), a_bytes);
        read_file_slice(plan.bundle_b.weight.file_path,
                        plan.bundle_b.weight.data_start + plan.bundle_b.weight.offset_begin,
                        raw_b.data(), b_bytes);
        concat_cols_bf16(raw_a.data(), plan.concat_cols_a,
                         raw_b.data(), plan.concat_cols_b,
                         out.data(), n_rows);
        return out;
    }

    // Determine logical row/col dims
    size_t n_cols = static_cast<size_t>(plan.gguf_dims.empty() ? 1 : plan.gguf_dims[0]);
    size_t n_rows = 1;
    for (size_t i = 1; i < plan.gguf_dims.size(); ++i) {
        n_rows *= static_cast<size_t>(plan.gguf_dims[i]);
    }

    if (plan.xform == TensorTransform::ExternalMoeMxfp4) {
        const size_t n_exp = plan.experts.size();
        const size_t exp_rows = (plan.gguf_dims.size() >= 2) ? static_cast<size_t>(plan.gguf_dims[1]) : 1;
        const size_t exp_bytes = exp_rows * ggml_row_bytes(kGgmlTypeMXFP4, n_cols);
        for (size_t eid = 0; eid < n_exp; ++eid) {
            const StQuantBundle& eb = plan.experts[eid];
            const size_t pk_sz = static_cast<size_t>(eb.weight.offset_end - eb.weight.offset_begin);
            const size_t sc_sz = static_cast<size_t>(eb.scale.offset_end - eb.scale.offset_begin);
            std::vector<uint8_t> pk(pk_sz);
            std::vector<uint8_t> sc(sc_sz);
            read_file_slice(eb.weight.file_path, eb.weight.data_start + eb.weight.offset_begin, pk.data(), pk_sz);
            read_file_slice(eb.scale.file_path, eb.scale.data_start + eb.scale.offset_begin, sc.data(), sc_sz);
            repack_dsv4_mxfp4_to_ggml(pk.data(), sc.data(), out.data() + eid * exp_bytes, exp_rows, n_cols);
        }
        return out;
    }

    if (plan.xform == TensorTransform::FoldMulF32) {
        std::vector<float> a = load_bundle_as_f32(plan.bundle, n_rows, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        std::vector<float> b = load_bundle_as_f32(plan.bundle_b, n_rows, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        for (size_t i = 0; i < a.size(); ++i) a[i] *= b[i];
        if (plan.ggml_type == kGgmlTypeF32) {
            std::memcpy(out.data(), a.data(), out.size());
        } else if (plan.ggml_type == kGgmlTypeBF16) {
            auto* dst = reinterpret_cast<uint16_t*>(out.data());
            for (size_t i = 0; i < a.size(); ++i) dst[i] = f32_to_bf16(a[i]);
        } else {
            quantize_f32_rows(plan.ggml_type, a.data(), out.data(), n_rows, n_cols);
        }
        return out;
    }

    if (plan.xform == TensorTransform::QuantizeBF16ToQ4_0 &&
        plan.bundle.quant_type.empty() &&
        plan.bundle.weight.dtype == "BF16") {
        constexpr size_t kChunkRows = 16384;
        const size_t bf16_row_bytes = n_cols * 2;
        const size_t q4_row_bytes = ggml_row_bytes(kGgmlTypeQ4_0, n_cols);
        const size_t buf_rows = std::min(n_rows, kChunkRows);
        std::vector<uint8_t> bf16_chunk(buf_rows * bf16_row_bytes);
        const uint64_t base_offs = plan.bundle.weight.data_start + plan.bundle.weight.offset_begin;
        for (size_t r = 0; r < n_rows; r += kChunkRows) {
            const size_t cnt = std::min(kChunkRows, n_rows - r);
            read_file_slice(plan.bundle.weight.file_path,
                            base_offs + static_cast<uint64_t>(r) * bf16_row_bytes,
                            bf16_chunk.data(),
                            cnt * bf16_row_bytes);
            quantize_bf16_rows_to_q4_0(bf16_chunk.data(),
                                       out.data() + r * q4_row_bytes,
                                       cnt, n_cols);
        }
        return out;
    }

    // Fast path: lossless MLX affine 4-bit -> GGML Q4_1 repacking
    if (plan.ggml_type == kGgmlTypeQ4_1 && plan.bundle.quant_type == "mlx_affine4" &&
        plan.xform == TensorTransform::None && plan.bundle.has_scale && plan.bundle.has_bias) {
        const size_t group_size = (plan.bundle.group_size > 0) ? static_cast<size_t>(plan.bundle.group_size) : 64u;
        const bool is_bf16 = (plan.bundle.scale.dtype != "F16");
        std::vector<uint8_t> pk(plan.bundle.weight.offset_end - plan.bundle.weight.offset_begin);
        read_file_slice(plan.bundle.weight.file_path,
                        plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                        pk.data(), pk.size());
        std::vector<uint8_t> sc(plan.bundle.scale.offset_end - plan.bundle.scale.offset_begin);
        read_file_slice(plan.bundle.scale.file_path,
                        plan.bundle.scale.data_start + plan.bundle.scale.offset_begin,
                        sc.data(), sc.size());
        std::vector<uint8_t> bi(plan.bundle.bias.offset_end - plan.bundle.bias.offset_begin);
        read_file_slice(plan.bundle.bias.file_path,
                        plan.bundle.bias.data_start + plan.bundle.bias.offset_begin,
                        bi.data(), bi.size());
        repack_mlx_affine4_to_q4_1(pk.data(), sc.data(), bi.data(), out.data(), n_rows, n_cols, group_size, is_bf16);
        return out;
    }

    // Fast path: native NVFP4 repacking (preserving block_nvfp4 + optional V-head reorder!)
    if (plan.ggml_type == kGgmlTypeNVFP4 && plan.bundle.quant_type == "nvfp4") {
        std::vector<uint8_t> pk(plan.bundle.weight.offset_end - plan.bundle.weight.offset_begin);
        read_file_slice(plan.bundle.weight.file_path,
                        plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                        pk.data(), pk.size());
        std::vector<uint8_t> sc(plan.bundle.scale.offset_end - plan.bundle.scale.offset_begin);
        read_file_slice(plan.bundle.scale.file_path,
                        plan.bundle.scale.data_start + plan.bundle.scale.offset_begin,
                        sc.data(), sc.size());

        const size_t pk_row = n_cols / 2;
        const size_t sc_row = n_cols / 16;

        if (plan.xform == TensorTransform::VHeadRowReorderFull ||
            plan.xform == TensorTransform::VHeadRowReorderTailV) {
            std::vector<size_t> perm;
            build_vhead_perm(plan.v_num_k_heads, plan.v_num_v_heads, plan.v_head_dim, perm);
            std::vector<uint8_t> pk2 = pk;
            std::vector<uint8_t> sc2 = sc;
            for (size_t i = 0; i < perm.size(); ++i) {
                size_t dst_r = plan.v_row_offset + i;
                size_t src_r = plan.v_row_offset + perm[i];
                std::memcpy(pk2.data() + dst_r * pk_row, pk.data() + src_r * pk_row, pk_row);
                std::memcpy(sc2.data() + dst_r * sc_row, sc.data() + src_r * sc_row, sc_row);
            }
            repack_mlx_nvfp4_to_ggml(pk2.data(), sc2.data(), out.data(), n_rows, n_cols);
            return out;
        }

        repack_mlx_nvfp4_to_ggml(pk.data(), sc.data(), out.data(), n_rows, n_cols);

        if (plan.xform == TensorTransform::VHeadColReorder) {
            // head_v_dim is 128 (= 2 superblocks of 64 = 72 bytes per head)
            std::vector<size_t> perm;
            build_vhead_perm(plan.v_num_k_heads, plan.v_num_v_heads, 1, perm);
            const size_t head_bytes = (plan.v_head_dim / 64) * 36;
            const size_t row_bytes = (n_cols / 64) * 36;
            std::vector<uint8_t> row_tmp(row_bytes);
            for (size_t r = 0; r < n_rows; ++r) {
                uint8_t* dst_r = out.data() + r * row_bytes;
                std::memcpy(row_tmp.data(), dst_r, row_bytes);
                for (size_t h = 0; h < perm.size(); ++h) {
                    std::memcpy(dst_r + h * head_bytes, row_tmp.data() + perm[h] * head_bytes, head_bytes);
                }
            }
        }
        return out;
    }

    // General F32/BF16/Q8_0/Q4_0 path (supports MXFP8, NVFP4->Q8_0/Q4_0, BF16, F16, F32)
    size_t src_rows = n_rows;
    if (plan.xform == TensorTransform::SplitRowRange && !plan.bundle.weight.shape.empty()) {
        src_rows = static_cast<size_t>(plan.bundle.weight.shape[0]);
    }

    // Fast path for unquantized BF16/F16/F32/I64 without F32-only transforms
    if (plan.bundle.quant_type.empty() &&
        plan.xform == TensorTransform::None &&
        ((plan.ggml_type == kGgmlTypeBF16 && plan.bundle.weight.dtype == "BF16") ||
         (plan.ggml_type == kGgmlTypeF16  && plan.bundle.weight.dtype == "F16")  ||
         (plan.ggml_type == kGgmlTypeF32  && plan.bundle.weight.dtype == "F32")  ||
         (plan.ggml_type == kGgmlTypeI64  && plan.bundle.weight.dtype == "I64"))) {
        read_file_slice(plan.bundle.weight.file_path,
                        plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                        out.data(), out.size());
        return out;
    }
    if (plan.ggml_type == kGgmlTypeI64 && plan.bundle.weight.dtype == "I32") {
        const size_t n_el = n_rows * n_cols;
        std::vector<int32_t> raw32(n_el);
        read_file_slice(plan.bundle.weight.file_path,
                        plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                        raw32.data(), raw32.size() * sizeof(int32_t));
        auto* dst64 = reinterpret_cast<int64_t*>(out.data());
        for (size_t i = 0; i < n_el; ++i) {
            dst64[i] = static_cast<int64_t>(raw32[i]);
        }
        return out;
    }

    std::vector<float> f32;
    if (plan.xform == TensorTransform::ConcatRows) {
        std::vector<float> f32_a = load_bundle_as_f32(plan.bundle, plan.concat_rows_a, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        std::vector<float> f32_b = load_bundle_as_f32(plan.bundle_b, plan.concat_rows_b, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        f32.resize(n_rows * n_cols);
        std::memcpy(f32.data(), f32_a.data(), f32_a.size() * sizeof(float));
        std::memcpy(f32.data() + f32_a.size(), f32_b.data(), f32_b.size() * sizeof(float));
    } else if (plan.xform == TensorTransform::ConcatConv1dQkv) {
        const size_t rq = static_cast<size_t>(plan.bundle.weight.shape[0]);
        const size_t rk = static_cast<size_t>(plan.bundle_b.weight.shape[0]);
        const size_t rv = static_cast<size_t>(plan.bundle_c.weight.shape[0]);
        std::vector<float> fq = load_bundle_as_f32(plan.bundle, rq, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        std::vector<float> fk = load_bundle_as_f32(plan.bundle_b, rk, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        std::vector<float> fv = load_bundle_as_f32(plan.bundle_c, rv, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        reorder_interleaved_head_updates_f32(plan.reorder_n_heads, plan.reorder_group_size, rk, n_cols, fk);
        reorder_interleaved_head_updates_f32(plan.reorder_n_heads, plan.reorder_group_size, rv, n_cols, fv);
        f32.resize(n_rows * n_cols);
        std::memcpy(f32.data(), fq.data(), fq.size() * sizeof(float));
        std::memcpy(f32.data() + fq.size(), fk.data(), fk.size() * sizeof(float));
        std::memcpy(f32.data() + fq.size() + fk.size(), fv.data(), fv.size() * sizeof(float));
    } else if (plan.xform == TensorTransform::DiagRetentionMixF32) {
        // plan.bundle is 1D [n_cols]; output is 2D diagonal [n_cols, n_cols]
        std::vector<float> logits = load_bundle_as_f32(plan.bundle, 1, n_cols, plan.fp8_block_r, plan.fp8_block_c);
        f32.assign(n_cols * n_cols, 0.0f);
        for (size_t i = 0; i < n_cols; ++i) {
            const float sig_neg = 1.0f / (1.0f + std::exp(logits[i]));
            f32[i * n_cols + i] = 1.0f - plan.max_forget * sig_neg;
        }
    } else {
        f32 = load_bundle_as_f32(plan.bundle, src_rows, n_cols, plan.fp8_block_r, plan.fp8_block_c);
    }

    if (plan.xform == TensorTransform::SplitRowRange) {
        std::vector<float> sliced(n_rows * n_cols);
        std::memcpy(sliced.data(), f32.data() + plan.split_row_begin * n_cols, sliced.size() * sizeof(float));
        f32 = std::move(sliced);
    } else if (plan.xform == TensorTransform::NormPlusOne) {
        for (float& v : f32) v += 1.0f;
    } else if (plan.xform == TensorTransform::NegExp) {
        for (float& v : f32) v = -std::exp(v);
    } else if (plan.xform == TensorTransform::SigmoidF32) {
        for (float& v : f32) v = 1.0f / (1.0f + std::exp(-v));
    } else if (plan.xform == TensorTransform::TwoSigmoidF32) {
        for (float& v : f32) v = 2.0f / (1.0f + std::exp(-v));
    }

    apply_vhead_f32_transform(plan, plan.xform, n_rows, n_cols, f32);

    if (plan.ggml_type == kGgmlTypeF32) {
        std::memcpy(out.data(), f32.data(), out.size());
    } else if (plan.ggml_type == kGgmlTypeBF16) {
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < f32.size(); ++i) dst[i] = f32_to_bf16(f32[i]);
    } else if (plan.ggml_type == kGgmlTypeF16) {
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < f32.size(); ++i) dst[i] = f32_to_f16(f32[i]);
    } else if (plan.ggml_type == kGgmlTypeQ8_0 || plan.ggml_type == kGgmlTypeQ4_0 || plan.ggml_type == kGgmlTypeQ4_1) {
        quantize_f32_rows(plan.ggml_type, f32.data(), out.data(), n_rows, n_cols);
    } else {
        throw std::runtime_error("Unsupported output GGML type during materialization");
    }

    return out;
}

std::vector<uint8_t> materialize_ple_shard_bytes(const StQuantBundle& shard, size_t n_cols, uint32_t ggml_type) {
    size_t n_rows = static_cast<size_t>(shard.weight.shape[0]);
    std::vector<float> f32 = load_bundle_as_f32(shard, n_rows, n_cols);
    std::vector<uint8_t> out(n_rows * ggml_row_bytes(ggml_type, n_cols));
    if (ggml_type == kGgmlTypeBF16) {
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < f32.size(); ++i) dst[i] = f32_to_bf16(f32[i]);
    } else if (ggml_type == kGgmlTypeF32) {
        std::memcpy(out.data(), f32.data(), out.size());
    } else {
        quantize_f32_rows(ggml_type, f32.data(), out.data(), n_rows, n_cols);
    }
    return out;
}

void write_bytes_checked(FILE* fp, const void* data, size_t nbytes, const std::string& path) {
    if (nbytes == 0) return;
    if (std::fwrite(data, 1, nbytes, fp) != nbytes) {
        throw std::runtime_error("Failed writing GGUF cache file '" + path + "': " + std::strerror(errno));
    }
}

void write_zero_padding(FILE* fp, uint64_t nbytes, const std::string& path) {
    static constexpr size_t kZeroChunk = 65536;
    static const std::array<uint8_t, kZeroChunk> kZeros{};
    while (nbytes > 0) {
        size_t chunk = static_cast<size_t>(std::min<uint64_t>(nbytes, kZeroChunk));
        write_bytes_checked(fp, kZeros.data(), chunk, path);
        nbytes -= chunk;
    }
}

void write_ple_shard_streaming(FILE* out_fp,
                               const std::string& out_path,
                               const StQuantBundle& shard,
                               size_t n_cols,
                               uint32_t ggml_type) {
    const size_t total_rows = static_cast<size_t>(shard.weight.shape[0]);
    if (total_rows == 0 || n_cols == 0) return;

    std::vector<uint8_t> pk;
    std::vector<uint8_t> sc;
    std::vector<uint8_t> raw;
    std::vector<float> gs(1, 1.0f);

    if (shard.quant_type == "nvfp4") {
        pk.resize(shard.weight.offset_end - shard.weight.offset_begin);
        read_file_slice(shard.weight.file_path, shard.weight.data_start + shard.weight.offset_begin,
                        pk.data(), pk.size());
        sc.resize(shard.scale.offset_end - shard.scale.offset_begin);
        read_file_slice(shard.scale.file_path, shard.scale.data_start + shard.scale.offset_begin,
                        sc.data(), sc.size());
        if (shard.has_global_scale) {
            size_t gs_n = (shard.global_scale.offset_end - shard.global_scale.offset_begin) / 4;
            gs.assign(std::max<size_t>(1, gs_n), 1.0f);
            read_file_slice(shard.global_scale.file_path,
                            shard.global_scale.data_start + shard.global_scale.offset_begin,
                            gs.data(), gs_n * 4);
        }
    } else if (shard.quant_type == "mxfp8" || shard.quant_type == "fp8_e8m0_row") {
        pk.resize(shard.weight.offset_end - shard.weight.offset_begin);
        read_file_slice(shard.weight.file_path, shard.weight.data_start + shard.weight.offset_begin,
                        pk.data(), pk.size());
        sc.resize(shard.scale.offset_end - shard.scale.offset_begin);
        read_file_slice(shard.scale.file_path, shard.scale.data_start + shard.scale.offset_begin,
                        sc.data(), sc.size());
    } else {
        const size_t raw_bytes = static_cast<size_t>(shard.weight.offset_end - shard.weight.offset_begin);
        raw.resize(raw_bytes);
        read_file_slice(shard.weight.file_path, shard.weight.data_start + shard.weight.offset_begin,
                        raw.data(), raw_bytes);
    }

    constexpr size_t kChunkRows = 65536;
    const size_t buf_rows = std::min(total_rows, kChunkRows);
    const size_t out_row_bytes = ggml_row_bytes(ggml_type, n_cols);
    std::vector<float> f32_chunk(buf_rows * n_cols);
    std::vector<uint8_t> out_chunk(buf_rows * out_row_bytes);

    const size_t n_experts = (shard.weight.shape.size() == 3) ? static_cast<size_t>(shard.weight.shape[0]) : 1;
    const size_t rows_per_exp = (n_experts > 0) ? (total_rows / n_experts) : total_rows;

    for (size_t r_base = 0; r_base < total_rows; r_base += kChunkRows) {
        const size_t cnt = std::min(kChunkRows, total_rows - r_base);
        parallel_for_rows(cnt, 4096, [&](size_t r0, size_t r1) {
            if (shard.quant_type == "nvfp4") {
                const size_t pk_row = n_cols / 2;
                const size_t sc_row = n_cols / 16;
                for (size_t r = r0; r < r1; ++r) {
                    size_t gr = r_base + r;
                    size_t exp_idx = (gs.size() > 1) ? (gr / std::max<size_t>(1, rows_per_exp)) : 0;
                    float g = (exp_idx < gs.size()) ? gs[exp_idx] : gs[0];
                    dequant_mlx_nvfp4_row(pk.data() + gr * pk_row, sc.data() + gr * sc_row, g,
                                          f32_chunk.data() + r * n_cols, n_cols);
                }
            } else if (shard.quant_type == "mxfp8" || shard.quant_type == "fp8_e8m0_row") {
                const size_t pk_row = n_cols;
                const size_t sc_row = n_cols / 32;
                for (size_t r = r0; r < r1; ++r) {
                    size_t gr = r_base + r;
                    dequant_mlx_mxfp8_row(pk.data() + gr * pk_row, sc.data() + gr * sc_row,
                                          f32_chunk.data() + r * n_cols, n_cols);
                }
            } else if (shard.weight.dtype == "F32") {
                std::memcpy(f32_chunk.data() + r0 * n_cols,
                            raw.data() + (r_base + r0) * n_cols * 4,
                            (r1 - r0) * n_cols * 4);
            } else if (shard.weight.dtype == "BF16") {
                const auto* p = reinterpret_cast<const uint16_t*>(raw.data()) + (r_base + r0) * n_cols;
                float* dst = f32_chunk.data() + r0 * n_cols;
                size_t elems = (r1 - r0) * n_cols;
                for (size_t i = 0; i < elems; ++i) dst[i] = bf16_to_f32(p[i]);
            } else if (shard.weight.dtype == "F16") {
                const auto* p = reinterpret_cast<const uint16_t*>(raw.data()) + (r_base + r0) * n_cols;
                float* dst = f32_chunk.data() + r0 * n_cols;
                size_t elems = (r1 - r0) * n_cols;
                for (size_t i = 0; i < elems; ++i) dst[i] = f16_to_f32(p[i]);
            } else {
                throw std::runtime_error("Unsupported SafeTensors float dtype: " + shard.weight.dtype);
            }
        });

        if (ggml_type == kGgmlTypeF32) {
            write_bytes_checked(out_fp, f32_chunk.data(), cnt * n_cols * 4, out_path);
        } else if (ggml_type == kGgmlTypeBF16) {
            auto* dst = reinterpret_cast<uint16_t*>(out_chunk.data());
            const size_t elems = cnt * n_cols;
            for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16(f32_chunk[i]);
            write_bytes_checked(out_fp, out_chunk.data(), cnt * out_row_bytes, out_path);
        } else if (ggml_type == kGgmlTypeF16) {
            auto* dst = reinterpret_cast<uint16_t*>(out_chunk.data());
            const size_t elems = cnt * n_cols;
            for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_f16(f32_chunk[i]);
            write_bytes_checked(out_fp, out_chunk.data(), cnt * out_row_bytes, out_path);
        } else {
            quantize_f32_rows(ggml_type, f32_chunk.data(), out_chunk.data(), cnt, n_cols);
            write_bytes_checked(out_fp, out_chunk.data(), cnt * out_row_bytes, out_path);
        }
    }
}

class CacheKeyHasher {
public:
    void feed(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h1_ = (h1_ ^ p[i]) * 0x100000001b3ULL;
            h2_ = (h2_ ^ static_cast<uint8_t>(p[i] ^ 0x5Au)) * 0x100000001b3ULL;
        }
    }

    void feed_str(std::string_view s) {
        uint64_t len = static_cast<uint64_t>(s.size());
        feed(&len, sizeof(len));
        if (!s.empty()) feed(s.data(), s.size());
    }

    void feed_u64(uint64_t v) { feed(&v, sizeof(v)); }

    uint64_t h1() const { return h1_; }
    uint64_t h2() const { return h2_; }

    std::string hex() const {
        char buf[33];
        std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                      static_cast<unsigned long long>(h1_),
                      static_cast<unsigned long long>(h2_));
        return std::string(buf);
    }

private:
    uint64_t h1_ = 0xcbf29ce484222325ULL;
    uint64_t h2_ = 0xaf63bd4c8601b7dfULL;
};

std::string sanitize_cache_name(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == '.' || c == '_' || c == '-') {
            out.push_back(c);
        } else if (c == '/' || c == ':') {
            out.push_back('_');
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "model";
    return out;
}

bool mkdir_p(const std::string& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return !ec;
}

uint64_t dir_free_bytes(const std::string& dir) {
    std::string cur = dir;
    while (!cur.empty() && !is_dir(cur)) {
        std::string p = parent_path(cur);
        if (p == cur) break;
        cur = std::move(p);
    }
    std::error_code ec;
    auto info = std::filesystem::space(cur, ec);
    return ec ? 0 : info.available;
}

bool is_valid_gguf_cache_file(const std::string& path) {
    uint64_t sz = 0;
    if (!is_regular_file(path, &sz) || sz < 24) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0;
    if (!ifs.read(reinterpret_cast<char*>(&magic), 4)) return false;
    return magic == kGgufMagic;
}

std::vector<std::string> build_cache_dir_candidates(const std::string& cache_dir_override,
                                                    const std::string& source_cache_anchor) {
    std::vector<std::string> dirs;
    if (!cache_dir_override.empty()) {
        dirs.push_back(cache_dir_override);
        return dirs;
    }
    if (const char* env = std::getenv("PHOLLAMA_GGUF_CACHE_DIR")) {
        if (env[0] != '\0') {
            dirs.emplace_back(env);
            return dirs;
        }
    }
    // Prefer keeping the GGUF cache alongside the source model volume so external models
    // do not silently consume boot/system drive capacity.
    if (!source_cache_anchor.empty()) {
        std::string local_cache = join_path(source_cache_anchor, ".phollama-cache/gguf");
        dirs.push_back(std::move(local_cache));
    }
#ifdef _WIN32
    if (const char* home = std::getenv("USERPROFILE")) {
#else
    if (const char* home = std::getenv("HOME")) {
#endif
        if (home[0] != '\0') {
            std::string user_cache = join_path(home, ".cache/phollama/gguf");
            if (std::find(dirs.begin(), dirs.end(), user_cache) == dirs.end()) {
                dirs.push_back(std::move(user_cache));
            }
        }
    }
    dirs.emplace_back((std::filesystem::temp_directory_path() / "phollama-gguf-cache").string());
    return dirs;
}

} // namespace

// Virtual stream state shared between funopen/fopencookie callbacks and VirtualGgufHandle
class VirtualGgufStreamState {
public:
    std::vector<uint8_t> header_bytes;
    uint64_t data_start_offset = 0;
    uint64_t total_size = 0;
    uint64_t pos = 0;

    std::vector<VirtualTensorPlan> plans;

    // 1-tensor / 1-shard active cache
    int cached_tensor_idx = -1;
    int cached_shard_idx = -1;
    std::vector<uint8_t> cached_bytes;

    int find_plan_for_rel(uint64_t rel) const {
        if (plans.empty()) return -1;
        size_t lo = 0, hi = plans.size();
        while (lo + 1 < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (plans[mid].rel_offset <= rel) lo = mid;
            else hi = mid;
        }
        return static_cast<int>(lo);
    }

    int read(char* dst, int len) {
        if (len <= 0 || pos >= total_size) return 0;
        size_t remaining = static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(len), total_size - pos));
        size_t total_read = 0;

        while (total_read < remaining) {
            if (pos < data_start_offset) {
                size_t avail = static_cast<size_t>(data_start_offset - pos);
                size_t take = std::min(avail, remaining - total_read);
                if (pos < header_bytes.size()) {
                    size_t h_take = std::min(take, header_bytes.size() - static_cast<size_t>(pos));
                    std::memcpy(dst + total_read, header_bytes.data() + pos, h_take);
                    if (h_take < take) {
                        std::memset(dst + total_read + h_take, 0, take - h_take);
                    }
                } else {
                    std::memset(dst + total_read, 0, take);
                }
                pos += take;
                total_read += take;
                continue;
            }

            uint64_t rel = pos - data_start_offset;
            int idx = find_plan_for_rel(rel);
            if (idx < 0) {
                size_t z = remaining - total_read;
                std::memset(dst + total_read, 0, z);
                pos += z;
                total_read += z;
                break;
            }

            const auto& plan = plans[static_cast<size_t>(idx)];
            uint64_t tensor_end = plan.rel_offset + plan.byte_size;

            if (rel >= tensor_end) {
                // Alignment padding between tensors
                uint64_t next_off = (static_cast<size_t>(idx + 1) < plans.size())
                                        ? plans[static_cast<size_t>(idx + 1)].rel_offset
                                        : (total_size - data_start_offset);
                size_t z = static_cast<size_t>(std::min<uint64_t>(next_off - rel, remaining - total_read));
                if (z == 0) z = remaining - total_read;
                std::memset(dst + total_read, 0, z);
                pos += z;
                total_read += z;
                continue;
            }

            uint64_t in_tensor = rel - plan.rel_offset;

            if (plan.xform == TensorTransform::ConcatShardsQ4_0) {
                size_t n_cols = static_cast<size_t>(plan.gguf_dims[0]);
                size_t rbytes = ggml_row_bytes(plan.ggml_type, n_cols);
                uint64_t shard_base = 0;
                int target_shard = -1;
                uint64_t shard_bytes = 0;
                for (size_t s = 0; s < plan.shards.size(); ++s) {
                    uint64_t sb = static_cast<uint64_t>(plan.shards[s].weight.shape[0]) * rbytes;
                    if (in_tensor < shard_base + sb) {
                        target_shard = static_cast<int>(s);
                        shard_bytes = sb;
                        break;
                    }
                    shard_base += sb;
                }
                if (target_shard < 0) break;
                if (cached_tensor_idx != idx || cached_shard_idx != target_shard) {
                    cached_bytes = materialize_ple_shard_bytes(
                        plan.shards[static_cast<size_t>(target_shard)], n_cols, plan.ggml_type);
                    cached_tensor_idx = idx;
                    cached_shard_idx = target_shard;
                }
                uint64_t in_shard = in_tensor - shard_base;
                size_t take = static_cast<size_t>(std::min<uint64_t>(shard_bytes - in_shard, remaining - total_read));
                std::memcpy(dst + total_read, cached_bytes.data() + in_shard, take);
                pos += take;
                total_read += take;
            } else {
                if (cached_tensor_idx != idx) {
                    cached_bytes = materialize_tensor_bytes(plan);
                    cached_tensor_idx = idx;
                    cached_shard_idx = -1;
                }
                size_t take = static_cast<size_t>(std::min<uint64_t>(tensor_end - rel, remaining - total_read));
                std::memcpy(dst + total_read, cached_bytes.data() + in_tensor, take);
                pos += take;
                total_read += take;
            }
        }
        return static_cast<int>(total_read);
    }

    int64_t seek(int64_t offset, int whence) {
        int64_t target = 0;
        if (whence == SEEK_SET) target = offset;
        else if (whence == SEEK_CUR) target = static_cast<int64_t>(pos) + offset;
        else if (whence == SEEK_END) target = static_cast<int64_t>(total_size) + offset;
        else return -1;
        if (target < 0 || static_cast<uint64_t>(target) > total_size) return -1;
        pos = static_cast<uint64_t>(target);
        return target;
    }
};

namespace {

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
int vgguf_read_fn(void* cookie, char* buf, int len) {
    auto* st = static_cast<VirtualGgufStreamState*>(cookie);
    try {
        return st ? st->read(buf, len) : -1;
    } catch (...) {
        return -1;
    }
}

fpos_t vgguf_seek_fn(void* cookie, fpos_t offset, int whence) {
    auto* st = static_cast<VirtualGgufStreamState*>(cookie);
    if (!st) return -1;
    return static_cast<fpos_t>(st->seek(static_cast<int64_t>(offset), whence));
}

FILE* make_virtual_file(VirtualGgufStreamState* st) {
    return ::funopen(st, vgguf_read_fn, nullptr, vgguf_seek_fn, nullptr);
}
#elif defined(__linux__)
ssize_t vgguf_read_cookie(void* cookie, char* buf, size_t len) {
    auto* st = static_cast<VirtualGgufStreamState*>(cookie);
    try {
        int clamped = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(INT_MAX)));
        return st ? st->read(buf, clamped) : -1;
    } catch (...) {
        return -1;
    }
}

int vgguf_seek_cookie(void* cookie, off64_t* offset, int whence) {
    auto* st = static_cast<VirtualGgufStreamState*>(cookie);
    if (!st || !offset) return -1;
    int64_t res = st->seek(static_cast<int64_t>(*offset), whence);
    if (res < 0) return -1;
    *offset = static_cast<off64_t>(res);
    return 0;
}

FILE* make_virtual_file(VirtualGgufStreamState* st) {
    cookie_io_functions_t funcs{};
    funcs.read = vgguf_read_cookie;
    funcs.seek = vgguf_seek_cookie;
    return ::fopencookie(st, "rb", funcs);
}
#else
FILE* make_virtual_file(VirtualGgufStreamState*) { return nullptr; }
#endif

// Helper to parse config.json + tokenizer + tensor bundles for both HF dirs & Ollama manifests
struct LoadedSourceModel {
    std::string display_name;
    JsonValue config;
    JsonValue text_config;
    bool is_mistral_params = false;
    JsonValue tokenizer_json;
    bool has_tokenizer_json = false;
    JsonValue tekken_json;
    bool has_tekken_json = false;
    JsonValue tokenizer_config;
    bool has_tokenizer_config = false;
    JsonValue generation_config;
    bool has_generation_config = false;
    std::string chat_template;
    std::string ollama_params_json;
    std::string ollama_system_prompt;
    uint64_t total_weight_bytes = 0;

    std::map<std::string, StQuantBundle> bundles;
    std::vector<std::pair<int, StQuantBundle>> ple_shards_indexed;
    std::vector<StQuantBundle> ple_shards;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
};

std::vector<uint64_t> read_i64_tensor_values(const StTensorEntry& ent) {
    size_t n = static_cast<size_t>(ent.offset_end - ent.offset_begin) / 8;
    std::vector<int64_t> tmp(n);
    read_file_slice(ent.file_path, ent.data_start + ent.offset_begin, tmp.data(), n * 8);
    std::vector<uint64_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(tmp[i]);
    return out;
}

std::string strip_model_prefixes(const std::string& raw, bool& is_skipped) {
    is_skipped = false;
    std::string s = raw;
    if (starts_with(s, "visual.") || starts_with(s, "vision.") ||
        starts_with(s, "model.vision.") || starts_with(s, "vision_tower.") ||
        starts_with(s, "vision_model.") ||
        starts_with(s, "model.visual.") || starts_with(s, "model.vision_tower.") ||
        starts_with(s, "model.vision_adapter.") || starts_with(s, "model.vision_projection.") ||
        starts_with(s, "aligner.") || starts_with(s, "model.aligner.") ||
        starts_with(s, "image_") || starts_with(s, "model.image_") ||
        starts_with(s, "audio_tower.") || starts_with(s, "model.audio_tower.") ||
        starts_with(s, "model.embed_vision.") || starts_with(s, "model.embed_audio.") ||
        starts_with(s, "vision_encoder.") || starts_with(s, "patch_merger.") ||
        starts_with(s, "pre_mm_projector_norm.") || starts_with(s, "vision_language_adapter.") ||
        starts_with(s, "draft.")) {
        is_skipped = true;
        return s;
    }
    if (starts_with(s, "model.mtp.")) return s.substr(6);
    if (starts_with(s, "mtp.")) return s;
    if (starts_with(s, "language_model.backbone.")) s = s.substr(24);
    else if (starts_with(s, "model.backbone.")) s = s.substr(15);
    else if (starts_with(s, "backbone.")) s = s.substr(9);
    else if (starts_with(s, "language_model.model.")) s = s.substr(21);
    else if (starts_with(s, "model.language_model.")) s = s.substr(21);
    else if (starts_with(s, "language_model.")) s = s.substr(15);
    else if (starts_with(s, "model.")) s = s.substr(6);
    return s;
}

int extract_mtp_layer_index(const std::string& s, std::string& after_layer) {
    if (!starts_with(s, "mtp.layers.")) return -1;
    size_t dot = s.find('.', 11);
    if (dot == std::string::npos) return -1;
    std::string num = s.substr(11, dot - 11);
    for (char c : num) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return -1;
    }
    after_layer = s.substr(dot + 1);
    return std::stoi(num);
}

int extract_layer_index(const std::string& s, std::string& after_layer) {
    if (!starts_with(s, "layers.")) return -1;
    size_t dot = s.find('.', 7);
    if (dot == std::string::npos) return -1;
    std::string num = s.substr(7, dot - 7);
    for (char c : num) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return -1;
    }
    after_layer = s.substr(dot + 1);
    return std::stoi(num);
}

using StageProgressFn = std::function<void(double, std::string_view)>;

LoadedSourceModel load_source_model(const std::string& path_or_manifest,
                                    bool load_tensor_headers,
                                    const StageProgressFn& stage_cb = {}) {
    LoadedSourceModel src;
    if (is_regular_file(path_or_manifest) && !ends_with(path_or_manifest, ".safetensors")) {
        OllamaManifestInfo mi;
        std::string err;
        if (!parse_ollama_manifest(path_or_manifest, mi, &err)) {
            throw std::runtime_error("Invalid Ollama manifest '" + path_or_manifest + "': " + err);
        }
        if (mi.is_gguf) {
            throw std::runtime_error("Manifest points to a GGUF blob, not SafeTensors: " + path_or_manifest);
        }
        src.display_name = mi.model_id;
        src.total_weight_bytes = mi.total_weight_bytes;
        src.config = JsonValue::parse(read_text_file(mi.json_blobs.at("config.json"), 8 * 1024 * 1024));

        if (mi.json_blobs.count("tokenizer_config.json")) {
            src.tokenizer_config = JsonValue::parse(read_text_file(mi.json_blobs.at("tokenizer_config.json"), 8 * 1024 * 1024));
            src.has_tokenizer_config = true;
        }
        if (mi.json_blobs.count("generation_config.json")) {
            src.generation_config = JsonValue::parse(read_text_file(mi.json_blobs.at("generation_config.json"), 4 * 1024 * 1024));
            src.has_generation_config = true;
        }
        if (!mi.template_blob_path.empty() && is_regular_file(mi.template_blob_path)) {
            src.chat_template = read_text_file(mi.template_blob_path, 1024 * 1024);
        }
        if (!mi.params_blob_path.empty() && is_regular_file(mi.params_blob_path)) {
            src.ollama_params_json = read_text_file(mi.params_blob_path, 1024 * 1024);
        }

        if (load_tensor_headers) {
            if (stage_cb) {
                stage_cb(0.01, "reading tokenizer & headers");
            }
            std::string tok_blob_path;
            if (mi.json_blobs.count("tokenizer.json")) {
                tok_blob_path = mi.json_blobs.at("tokenizer.json");
            } else if (mi.json_blobs.count("tokenizer-compat/tokenizer.json")) {
                tok_blob_path = mi.json_blobs.at("tokenizer-compat/tokenizer.json");
            }
            std::exception_ptr tok_err;
            std::thread tok_thread;
            if (!tok_blob_path.empty()) {
                tok_thread = std::thread([&]() {
                    try {
                        src.tokenizer_json = JsonValue::parse(read_text_file(tok_blob_path, 128 * 1024 * 1024));
                        src.has_tokenizer_json = true;
                    } catch (...) {
                        tok_err = std::current_exception();
                    }
                });
            }

            struct ParsedBlob {
                std::string lname;
                std::map<std::string, StTensorEntry> raw;
                std::map<std::string, std::string> meta;
                std::vector<std::pair<int, StQuantBundle>> ple_shards;
                std::vector<uint64_t> ple_i64;
                enum Kind { Normal, PleShard, PleMult, PleOff, PleVocab } kind = Normal;
            };
            std::vector<ParsedBlob> jobs;
            jobs.reserve(mi.tensor_blobs.size());
            std::vector<std::string> job_paths;
            job_paths.reserve(mi.tensor_blobs.size());
            for (const auto& [lname, bpath] : mi.tensor_blobs) {
                bool skipped = false;
                strip_model_prefixes(lname, skipped);
                if (skipped) continue;
                ParsedBlob jb;
                jb.lname = lname;
                if (lname.find(".ngram_embedding.shard_") != std::string::npos) {
                    jb.kind = ParsedBlob::PleShard;
                } else if (ends_with(lname, "ple_embedding.layer_multipliers")) {
                    jb.kind = ParsedBlob::PleMult;
                } else if (ends_with(lname, "ple_embedding.ngram_heads_offsets")) {
                    jb.kind = ParsedBlob::PleOff;
                } else if (ends_with(lname, "ple_embedding.ngram_heads_vocab_sizes")) {
                    jb.kind = ParsedBlob::PleVocab;
                }
                jobs.push_back(std::move(jb));
                job_paths.push_back(bpath);
            }

            auto process_blob = [&](size_t idx) {
                auto& jb = jobs[idx];
                parse_safetensors_header(job_paths[idx], jb.raw, jb.meta);
                if (jb.kind == ParsedBlob::PleShard) {
                    int sidx = 0;
                    size_t pos = jb.lname.rfind("shard_");
                    if (pos != std::string::npos) sidx = std::atoi(jb.lname.c_str() + pos + 6);
                    std::map<std::string, StQuantBundle> shard_map;
                    add_bundle_from_entries(jb.lname, jb.raw, jb.meta, shard_map);
                    for (auto& [sname, sb] : shard_map) {
                        jb.ple_shards.emplace_back(sidx, std::move(sb));
                    }
                } else if (jb.kind != ParsedBlob::Normal && !jb.raw.empty()) {
                    jb.ple_i64 = read_i64_tensor_values(jb.raw.begin()->second);
                }
            };

            std::atomic<size_t> headers_done{0};
            if (jobs.size() > 8) {
                const size_t n_threads = std::min<size_t>(8, std::max<size_t>(1, std::thread::hardware_concurrency()));
                std::atomic<size_t> next_job{0};
                std::exception_ptr first_err;
                std::mutex err_mtx;
                std::vector<std::thread> workers;
                workers.reserve(n_threads);
                for (size_t wi = 0; wi < n_threads; ++wi) {
                    workers.emplace_back([&]() {
                        try {
                            while (true) {
                                const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= jobs.size()) break;
                                process_blob(idx);
                                const size_t done = headers_done.fetch_add(1, std::memory_order_relaxed) + 1;
                                if (stage_cb) {
                                    stage_cb(0.01 + 0.04 * (static_cast<double>(done) / static_cast<double>(jobs.size())),
                                             "headers " + std::to_string(done) + "/" + std::to_string(jobs.size()));
                                }
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (!first_err) first_err = std::current_exception();
                        }
                    });
                }
                for (auto& th : workers) th.join();
                if (tok_thread.joinable()) tok_thread.join();
                if (first_err) std::rethrow_exception(first_err);
                if (tok_err) std::rethrow_exception(tok_err);
            } else {
                try {
                    for (size_t idx = 0; idx < jobs.size(); ++idx) {
                        process_blob(idx);
                        if (stage_cb) {
                            const size_t done = idx + 1;
                            stage_cb(0.01 + 0.04 * (static_cast<double>(done) / static_cast<double>(jobs.size())),
                                     "headers " + std::to_string(done) + "/" + std::to_string(jobs.size()));
                        }
                    }
                } catch (...) {
                    if (tok_thread.joinable()) tok_thread.join();
                    throw;
                }
                if (tok_thread.joinable()) tok_thread.join();
                if (tok_err) std::rethrow_exception(tok_err);
            }

            for (auto& jb : jobs) {
                if (jb.kind == ParsedBlob::PleShard) {
                    for (auto& entry : jb.ple_shards) {
                        src.ple_shards_indexed.push_back(std::move(entry));
                    }
                } else if (jb.kind == ParsedBlob::PleMult) {
                    if (!jb.raw.empty()) src.ple_layer_multipliers = std::move(jb.ple_i64);
                } else if (jb.kind == ParsedBlob::PleOff) {
                    if (!jb.raw.empty()) src.ple_head_offsets = std::move(jb.ple_i64);
                } else if (jb.kind == ParsedBlob::PleVocab) {
                    if (!jb.raw.empty()) src.ple_head_vocab_sizes = std::move(jb.ple_i64);
                } else {
                    add_bundle_from_entries(jb.lname, jb.raw, jb.meta, src.bundles);
                }
            }
        }
    } else {
        // Standard HuggingFace SafeTensors directory or Mistral params.json directory
        std::string dir = is_dir(path_or_manifest) ? path_or_manifest : parent_path(path_or_manifest);
        src.display_name = base_name(dir);
        std::string cfg_path = join_path(dir, "config.json");
        std::string params_path = join_path(dir, "params.json");
        if (is_regular_file(cfg_path)) {
            src.config = JsonValue::parse(read_text_file(cfg_path, 8 * 1024 * 1024));
        } else if (is_regular_file(params_path)) {
            src.config = JsonValue::parse(read_text_file(params_path, 8 * 1024 * 1024));
            src.is_mistral_params = true;
        } else {
            throw std::runtime_error("Model directory is missing config.json or params.json: " + dir);
        }

        std::string tmpl_path = join_path(dir, "chat_template.jinja");
        if (is_regular_file(tmpl_path)) {
            src.chat_template = read_text_file(tmpl_path, 1024 * 1024);
        }
        std::string tcfg_path = join_path(dir, "tokenizer_config.json");
        if (is_regular_file(tcfg_path)) {
            src.tokenizer_config = JsonValue::parse(read_text_file(tcfg_path, 8 * 1024 * 1024));
            src.has_tokenizer_config = true;
        }
        std::string gcfg_path = join_path(dir, "generation_config.json");
        if (is_regular_file(gcfg_path)) {
            src.generation_config = JsonValue::parse(read_text_file(gcfg_path, 4 * 1024 * 1024));
            src.has_generation_config = true;
        }

        std::vector<std::string> st_files;
        {
            std::error_code ec;
            for (const auto& ent : std::filesystem::directory_iterator(std::filesystem::path(dir), ec)) {
                if (ec) break;
                std::string nm = ent.path().filename().string();
                if (!nm.empty() && nm[0] != '.' && ends_with(nm, ".safetensors")) {
                    std::string fp = join_path(dir, nm);
                    uint64_t fsz = 0;
                    if (is_regular_file(fp, &fsz)) {
                        src.total_weight_bytes += fsz;
                        st_files.push_back(std::move(fp));
                    }
                }
            }
        }
        std::sort(st_files.begin(), st_files.end());

        if (load_tensor_headers) {
            if (stage_cb) {
                stage_cb(0.01, "reading tokenizer & headers");
            }
            std::string tok_path = join_path(dir, "tokenizer.json");
            if (!is_regular_file(tok_path)) {
                std::string compat = join_path(dir, "tokenizer-compat/tokenizer.json");
                if (is_regular_file(compat)) tok_path = compat;
            }
            const bool has_hf_tok = is_regular_file(tok_path);
            std::string tekken_path = has_hf_tok ? std::string() : join_path(dir, "tekken.json");
            const bool has_tekken = !has_hf_tok && is_regular_file(tekken_path);

            std::exception_ptr tok_err;
            std::thread tok_thread;
            if (has_hf_tok || has_tekken) {
                tok_thread = std::thread([&]() {
                    try {
                        if (has_hf_tok) {
                            src.tokenizer_json = JsonValue::parse(read_text_file(tok_path, 128 * 1024 * 1024));
                            src.has_tokenizer_json = true;
                        } else {
                            src.tekken_json = JsonValue::parse(read_text_file(tekken_path, 128 * 1024 * 1024));
                            src.has_tekken_json = true;
                        }
                    } catch (...) {
                        tok_err = std::current_exception();
                    }
                });
            }

            std::map<std::string, StTensorEntry> all_raw;
            std::map<std::string, std::string> last_meta;
            std::exception_ptr hdr_err;
            if (st_files.size() > 1) {
                std::vector<std::map<std::string, StTensorEntry>> per_file_raw(st_files.size());
                std::vector<std::map<std::string, std::string>> per_file_meta(st_files.size());
                const size_t n_threads = std::min<size_t>(
                    st_files.size(),
                    std::min<size_t>(8, std::max<size_t>(1, std::thread::hardware_concurrency())));
                std::atomic<size_t> next_file{0};
                std::atomic<size_t> headers_done{0};
                std::mutex err_mtx;
                std::vector<std::thread> workers;
                workers.reserve(n_threads);
                for (size_t wi = 0; wi < n_threads; ++wi) {
                    workers.emplace_back([&]() {
                        try {
                            while (true) {
                                const size_t idx = next_file.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= st_files.size()) break;
                                parse_safetensors_header(st_files[idx], per_file_raw[idx], per_file_meta[idx]);
                                const size_t done = headers_done.fetch_add(1, std::memory_order_relaxed) + 1;
                                if (stage_cb) {
                                    stage_cb(0.01 + 0.04 * (static_cast<double>(done) / static_cast<double>(st_files.size())),
                                             "headers " + std::to_string(done) + "/" + std::to_string(st_files.size()));
                                }
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (!hdr_err) hdr_err = std::current_exception();
                        }
                    });
                }
                for (auto& th : workers) th.join();
                if (tok_thread.joinable()) tok_thread.join();
                if (hdr_err) std::rethrow_exception(hdr_err);
                if (tok_err) std::rethrow_exception(tok_err);
                for (size_t idx = 0; idx < st_files.size(); ++idx) {
                    if (idx == 0) {
                        all_raw = std::move(per_file_raw[0]);
                    } else {
                        all_raw.merge(per_file_raw[idx]);
                        for (auto& kv : per_file_raw[idx]) {
                            all_raw.insert_or_assign(kv.first, std::move(kv.second));
                        }
                    }
                    for (auto& kv : per_file_meta[idx]) {
                        last_meta.insert_or_assign(kv.first, std::move(kv.second));
                    }
                }
            } else {
                try {
                    for (size_t idx = 0; idx < st_files.size(); ++idx) {
                        parse_safetensors_header(st_files[idx], all_raw, last_meta);
                        if (stage_cb) {
                            stage_cb(0.01 + 0.04 * (static_cast<double>(idx + 1) / static_cast<double>(st_files.size())),
                                     "headers " + std::to_string(idx + 1) + "/" + std::to_string(st_files.size()));
                        }
                    }
                } catch (...) {
                    if (tok_thread.joinable()) tok_thread.join();
                    throw;
                }
                if (tok_thread.joinable()) tok_thread.join();
                if (tok_err) std::rethrow_exception(tok_err);
            }
            add_bundle_from_entries("", all_raw, last_meta, src.bundles);
            // Pull out PLE shard / hash constants / DeepSeek-V4.1 engram embed tables if present in HF layout
            std::vector<std::string> to_erase;
            for (auto& [k, b] : src.bundles) {
                bool sk = false;
                std::string stripped = strip_model_prefixes(k, sk);
                if (!sk && ends_with(stripped, ".engram.embed.weight")) {
                    std::string tail;
                    int bid = extract_layer_index(stripped, tail);
                    if (bid >= 0 && tail == "engram.embed.weight") {
                        src.ple_shards_indexed.emplace_back(bid, b);
                        to_erase.push_back(k);
                        continue;
                    }
                }
                if (k.find(".ngram_embedding.shard_") != std::string::npos) {
                    int sidx = 0;
                    size_t pos = k.rfind("shard_");
                    if (pos != std::string::npos) sidx = std::atoi(k.c_str() + pos + 6);
                    src.ple_shards_indexed.emplace_back(sidx, b);
                    to_erase.push_back(k);
                } else if (ends_with(k, "ple_embedding.layer_multipliers")) {
                    src.ple_layer_multipliers = read_i64_tensor_values(b.weight);
                    to_erase.push_back(k);
                } else if (ends_with(k, "ple_embedding.ngram_heads_offsets")) {
                    src.ple_head_offsets = read_i64_tensor_values(b.weight);
                    to_erase.push_back(k);
                } else if (ends_with(k, "ple_embedding.ngram_heads_vocab_sizes")) {
                    src.ple_head_vocab_sizes = read_i64_tensor_values(b.weight);
                    to_erase.push_back(k);
                }
            }
            for (const auto& k : to_erase) src.bundles.erase(k);
        }
    }

    // Sort PLE shards numerically by shard_N index
    if (!src.ple_shards_indexed.empty()) {
        std::sort(src.ple_shards_indexed.begin(), src.ple_shards_indexed.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        src.ple_shards.reserve(src.ple_shards_indexed.size());
        for (auto& [idx, sb] : src.ple_shards_indexed) {
            (void)idx;
            src.ple_shards.push_back(std::move(sb));
        }
    }

    if (src.config.contains("text_config") && src.config.at_or_null("text_config").is_object()) {
        src.text_config = src.config.at_or_null("text_config");
    } else {
        src.text_config = src.config;
    }
    return src;
}

ModelSamplingDefaults extract_model_sampling_defaults(const LoadedSourceModel& src) {
    ModelSamplingDefaults out;
    if (src.has_generation_config) {
        apply_sampling_defaults_from_json(src.generation_config, out);
    }
    if (!src.ollama_params_json.empty()) {
        try {
            JsonValue pj = JsonValue::parse(src.ollama_params_json);
            apply_sampling_defaults_from_json(pj, out);
        } catch (...) {
        }
    }
    return out;
}

int64_t get_hparam_int(const LoadedSourceModel& src, std::initializer_list<const char*> keys, int64_t def = 0) {
    for (const char* k : keys) {
        if (src.text_config.contains(k) && src.text_config.at_or_null(k).is_number()) {
            return src.text_config.at_or_null(k).as_int(def);
        }
        if (src.config.contains(k) && src.config.at_or_null(k).is_number()) {
            return src.config.at_or_null(k).as_int(def);
        }
    }
    return def;
}

double get_hparam_double(const LoadedSourceModel& src, std::initializer_list<const char*> keys, double def = 0.0) {
    for (const char* k : keys) {
        if (src.text_config.contains(k) && src.text_config.at_or_null(k).is_number()) {
            return src.text_config.at_or_null(k).as_double(def);
        }
        if (src.config.contains(k) && src.config.at_or_null(k).is_number()) {
            return src.config.at_or_null(k).as_double(def);
        }
    }
    return def;
}

bool get_hparam_bool(const LoadedSourceModel& src, std::initializer_list<const char*> keys, bool def = false) {
    for (const char* k : keys) {
        if (src.text_config.contains(k) && src.text_config.at_or_null(k).is_bool()) {
            return src.text_config.at_or_null(k).as_bool(def);
        }
        if (src.config.contains(k) && src.config.at_or_null(k).is_bool()) {
            return src.config.at_or_null(k).as_bool(def);
        }
    }
    return def;
}

std::string encode_spaces_for_gguf_merge(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == ' ') {
            // U+0120 ('Ġ') in UTF-8: 0xC4 0xA0 (matches llama.cpp SpecialVocab)
            out.push_back(static_cast<char>(0xC4));
            out.push_back(static_cast<char>(0xA0));
        } else {
            out.push_back(c);
        }
    }
    return out;
}

int32_t find_token_id_by_value(const JsonValue& tok_json,
                                const JsonValue& val,
                                const std::map<std::string, int32_t>& tok_to_id) {
    if (val.is_int()) return static_cast<int32_t>(val.as_int(-1));
    std::string s;
    if (val.is_string()) s = val.as_string();
    else if (val.is_object()) s = val.at_or_null("content").as_string();
    if (!s.empty()) {
        auto it = tok_to_id.find(s);
        if (it != tok_to_id.end()) return it->second;
    }
    (void)tok_json;
    return -1;
}

std::string base64_decode_bytes(std::string_view in) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = kDec[c];
        if (d < 0) continue;
        val = (val << 6) + static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

std::array<std::string, 256> build_gpt2_bytes_to_unicode_utf8() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
    std::array<std::string, 256> table;
    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : next_cp++;
        std::string u8;
        if (cp < 0x80u) {
            u8.push_back(static_cast<char>(cp));
        } else {
            u8.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            u8.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        table[static_cast<size_t>(b)] = std::move(u8);
    }
    return table;
}

std::string tekken_bytes_to_bpe_utf8(std::string_view raw, const std::array<std::string, 256>& table) {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out += table[c];
    }
    return out;
}

void write_tekken_tokenizer_kv(KvWriter& gw,
                               const LoadedSourceModel& src,
                               const ModelConvertProfile& profile,
                               uint32_t config_vocab_size) {
    const JsonValue& cfg = src.tekken_json.at_or_null("config");
    uint32_t vocab_size = static_cast<uint32_t>(cfg.at_or_null("default_vocab_size").as_int(
        config_vocab_size > 0 ? static_cast<int64_t>(config_vocab_size) : 262144));
    uint32_t num_special = static_cast<uint32_t>(cfg.at_or_null("default_num_special_tokens").as_int(1000));
    if (vocab_size <= num_special) {
        throw std::runtime_error("Invalid tekken.json vocab_size / num_special_tokens");
    }
    const uint32_t num_vocab = vocab_size - num_special;
    const std::string pattern = cfg.at_or_null("pattern").as_string();

    std::vector<std::string> tokens(vocab_size);
    std::vector<float> scores(vocab_size, 0.0f);
    std::vector<int32_t> toktypes(vocab_size, kTokenNormal);

    int32_t bos_id = 1;
    int32_t eos_id = 2;
    int32_t unk_id = 0;
    int32_t pad_id = -1;

    for (uint32_t i = 0; i < num_special; ++i) {
        tokens[i] = "<SPECIAL_" + std::to_string(i) + ">";
        toktypes[i] = kTokenControl;
    }
    const JsonValue& sp_arr = src.tekken_json.at_or_null("special_tokens");
    if (sp_arr.is_array()) {
        for (const auto& entry : sp_arr.as_array()) {
            int64_t rk = entry.at_or_null("rank").as_int(-1);
            if (rk < 0 || rk >= static_cast<int64_t>(num_special)) continue;
            std::string ts = entry.at_or_null("token_str").as_string();
            tokens[static_cast<size_t>(rk)] = ts;
            toktypes[static_cast<size_t>(rk)] = kTokenControl;
            if (ts == "<s>") bos_id = static_cast<int32_t>(rk);
            else if (ts == "</s>") eos_id = static_cast<int32_t>(rk);
            else if (ts == "<unk>") unk_id = static_cast<int32_t>(rk);
            else if (ts == "<pad>") pad_id = static_cast<int32_t>(rk);
        }
    }
    if (pad_id < 0) pad_id = eos_id;

    const auto b2u_table = build_gpt2_bytes_to_unicode_utf8();
    std::vector<std::string> raw_by_rank(num_vocab);
    std::vector<std::string> b2u_by_rank(num_vocab);

    const JsonValue& vb_arr = src.tekken_json.at_or_null("vocab");
    if (!vb_arr.is_array()) {
        throw std::runtime_error("tekken.json missing 'vocab' array");
    }
    for (const auto& entry : vb_arr.as_array()) {
        int64_t rk = entry.at_or_null("rank").as_int(-1);
        if (rk < 0 || rk >= static_cast<int64_t>(num_vocab)) continue;
        std::string raw = base64_decode_bytes(entry.at_or_null("token_bytes").as_string());
        std::string b2u = tekken_bytes_to_bpe_utf8(raw, b2u_table);
        raw_by_rank[static_cast<size_t>(rk)] = std::move(raw);
        b2u_by_rank[static_cast<size_t>(rk)] = b2u;
        tokens[num_special + static_cast<size_t>(rk)] = std::move(b2u);
        toktypes[num_special + static_cast<size_t>(rk)] = kTokenNormal;
    }

    std::unordered_map<std::string_view, uint32_t> raw_to_rank;
    raw_to_rank.reserve(num_vocab * 2);
    for (uint32_t i = 0; i < num_vocab; ++i) {
        if (!raw_by_rank[i].empty()) {
            raw_to_rank.emplace(std::string_view(raw_by_rank[i]), i);
        }
    }

    std::vector<std::string> merges;
    auto append_token_merges = [&](uint32_t i,
                                   std::vector<std::string>& dst,
                                   std::vector<std::pair<uint32_t, uint32_t>>& local_splits) {
        std::string_view tok = raw_by_rank[i];
        if (tok.size() < 2) return;
        local_splits.clear();
        for (size_t j = 1; j < tok.size(); ++j) {
            auto it_l = raw_to_rank.find(tok.substr(0, j));
            if (it_l == raw_to_rank.end()) continue;
            auto it_r = raw_to_rank.find(tok.substr(j));
            if (it_r == raw_to_rank.end()) continue;
            local_splits.emplace_back(it_l->second, it_r->second);
        }
        std::sort(local_splits.begin(), local_splits.end());
        for (const auto& [lr, rr] : local_splits) {
            std::string m;
            m.reserve(b2u_by_rank[lr].size() + 1 + b2u_by_rank[rr].size());
            m += b2u_by_rank[lr];
            m.push_back(' ');
            m += b2u_by_rank[rr];
            dst.push_back(std::move(m));
        }
    };

    if (num_vocab > 2048) {
        const uint32_t span = num_vocab - 256;
        const size_t n_threads = std::min<size_t>(
            8, std::max<size_t>(1, std::thread::hardware_concurrency()));
        std::vector<std::vector<std::string>> chunk_merges(n_threads);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t ti = 0; ti < n_threads; ++ti) {
            const uint32_t b_i = 256 + static_cast<uint32_t>((static_cast<uint64_t>(span) * ti) / n_threads);
            const uint32_t e_i = 256 + static_cast<uint32_t>((static_cast<uint64_t>(span) * (ti + 1)) / n_threads);
            workers.emplace_back([&, ti, b_i, e_i]() {
                chunk_merges[ti].reserve(static_cast<size_t>(e_i - b_i) * 2);
                std::vector<std::pair<uint32_t, uint32_t>> local_splits;
                for (uint32_t i = b_i; i < e_i; ++i) {
                    append_token_merges(i, chunk_merges[ti], local_splits);
                }
            });
        }
        for (auto& th : workers) th.join();
        size_t total_merges = 0;
        for (const auto& cm : chunk_merges) total_merges += cm.size();
        merges.reserve(total_merges);
        for (auto& cm : chunk_merges) {
            for (auto& m : cm) {
                merges.push_back(std::move(m));
            }
        }
    } else {
        merges.reserve(num_vocab * 2);
        std::vector<std::pair<uint32_t, uint32_t>> local_splits;
        for (uint32_t i = 256; i < num_vocab; ++i) {
            append_token_merges(i, merges, local_splits);
        }
    }

    const bool has_num3 =
        (pattern.find("\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))") != std::string::npos);

    gw.add_kv_string("tokenizer.ggml.model", "gpt2");
    gw.add_kv_string("tokenizer.ggml.pre", has_num3 ? "tekken-num3" : "tekken");
    gw.add_kv_array_str("tokenizer.ggml.tokens", tokens);
    gw.add_kv_array_f32("tokenizer.ggml.scores", scores);
    gw.add_kv_array_i32("tokenizer.ggml.token_type", toktypes);
    if (!merges.empty()) {
        gw.add_kv_array_str("tokenizer.ggml.merges", merges);
    }
    gw.add_kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(bos_id));
    gw.add_kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(eos_id));
    gw.add_kv_u32("tokenizer.ggml.unknown_token_id", static_cast<uint32_t>(unk_id));
    gw.add_kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(pad_id));
    gw.add_kv_bool("tokenizer.ggml.add_bos_token", true);
    gw.add_kv_bool("tokenizer.ggml.add_eos_token", false);

    if (!src.chat_template.empty()) {
        gw.add_kv_string("tokenizer.chat_template", src.chat_template);
    } else if (!profile.fallback_chat_template().empty()) {
        gw.add_kv_string("tokenizer.chat_template", std::string(profile.fallback_chat_template()));
    }
}

void write_tokenizer_kv(KvWriter& gw,
                        const LoadedSourceModel& src,
                        const ModelConvertProfile& profile,
                        uint32_t config_vocab_size,
                        std::vector<int32_t>* out_dsv41_token_map = nullptr) {
    if (!src.has_tokenizer_json && src.has_tekken_json) {
        write_tekken_tokenizer_kv(gw, src, profile, config_vocab_size);
        return;
    }
    if (!src.has_tokenizer_json) {
        throw std::runtime_error("Model is missing tokenizer.json");
    }
    const JsonValue& mod = src.tokenizer_json.at_or_null("model");
    std::string mod_type = ascii_lower(mod.at_or_null("type").as_string_or("BPE"));

    int32_t max_id = static_cast<int32_t>(config_vocab_size) - 1;
    std::map<int32_t, std::string> id_to_tok;
    std::map<std::string, int32_t> tok_to_id;
    std::map<int32_t, float> id_to_score;
    std::set<int32_t> special_ids;

    const JsonValue& vocab_val = mod.at_or_null("vocab");
    if (vocab_val.is_object()) {
        for (const auto& [t, idv] : vocab_val.as_object()) {
            int32_t id = static_cast<int32_t>(idv.as_int(0));
            id_to_tok[id] = t;
            tok_to_id[t] = id;
            max_id = std::max(max_id, id);
        }
    } else if (vocab_val.is_array()) {
        int32_t idx = 0;
        for (const auto& entry : vocab_val.as_array()) {
            if (entry.is_array() && !entry.as_array().empty()) {
                std::string t = entry.as_array()[0].as_string();
                float sc = (entry.as_array().size() > 1) ? static_cast<float>(entry.as_array()[1].as_double(0.0)) : 0.0f;
                id_to_tok[idx] = t;
                tok_to_id[t] = idx;
                id_to_score[idx] = sc;
                max_id = std::max(max_id, idx);
            }
            ++idx;
        }
    }

    const JsonValue& added_arr = src.tokenizer_json.at_or_null("added_tokens");
    std::set<int32_t> added_user_defined;
    if (added_arr.is_array()) {
        for (const auto& at : added_arr.as_array()) {
            if (!at.is_object()) continue;
            int32_t id = static_cast<int32_t>(at.at_or_null("id").as_int(-1));
            std::string content = at.at_or_null("content").as_string();
            bool is_spec = at.at_or_null("special").as_bool(false);
            if (id >= 0 && !content.empty()) {
                id_to_tok[id] = content;
                tok_to_id[content] = id;
                max_id = std::max(max_id, id);
                if (is_spec) special_ids.insert(id);
                else added_user_defined.insert(id);
            }
        }
    }

    const size_t n_vocab = static_cast<size_t>(std::max<int32_t>(1, max_id + 1));
    std::vector<std::string> tokens(n_vocab);
    std::vector<float> scores(n_vocab, -1000.0f);
    std::vector<int32_t> toktypes(n_vocab, kTokenNormal);

    static const std::set<std::string> kVisibleStructuralTokens = {
        "<think>", "</think>",
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "｜DSML｜"
    };

    for (size_t i = 0; i < n_vocab; ++i) {
        int32_t id = static_cast<int32_t>(i);
        auto it = id_to_tok.find(id);
        if (it == id_to_tok.end()) {
            tokens[i] = "[PAD" + std::to_string(i) + "]";
            toktypes[i] = kTokenUnused;
            continue;
        }
        tokens[i] = it->second;
        if (id_to_score.count(id)) scores[i] = id_to_score[id];

        const std::string& t = tokens[i];
        if (profile.classify_visible_token(t) == ConvertTokenClass::UserDefined ||
            kVisibleStructuralTokens.count(t)) {
            toktypes[i] = kTokenUserDefined;
        } else if (t.size() == 6 && starts_with(t, "<0x") && t.back() == '>') {
            toktypes[i] = kTokenByte;
        } else if (profile.classify_control_token(t) == ConvertTokenClass::Control) {
            toktypes[i] = kTokenControl;
        } else if (special_ids.count(id)) {
            toktypes[i] = kTokenControl;
        } else if (added_user_defined.count(id)) {
            toktypes[i] = kTokenUserDefined;
        } else {
            toktypes[i] = kTokenNormal;
        }
    }

    if (out_dsv41_token_map && config_vocab_size > 0) {
        bool is_byte_level = false;
        const JsonValue& dec = src.tokenizer_json.at_or_null("decoder");
        if (dec.is_object()) {
            std::string dt = ascii_lower(dec.at_or_null("type").as_string());
            if (dt == "bytelevel") {
                is_byte_level = true;
            } else if (dt == "sequence") {
                const JsonValue& decs = dec.at_or_null("decoders");
                if (decs.is_array()) {
                    for (const auto& d : decs.as_array()) {
                        if (ascii_lower(d.at_or_null("type").as_string()) == "bytelevel") {
                            is_byte_level = true;
                            break;
                        }
                    }
                }
            }
        }
        std::vector<std::string> base_toks(config_vocab_size);
        std::vector<uint8_t> is_added(config_vocab_size, 0);
        for (uint32_t i = 0; i < config_vocab_size; ++i) {
            int32_t id = static_cast<int32_t>(i);
            base_toks[i] = (i < tokens.size()) ? tokens[i] : "";
            if (special_ids.count(id) || added_user_defined.count(id)) {
                is_added[i] = 1;
            }
        }
        *out_dsv41_token_map = compute_dsv41_engram_token_map(base_toks, is_added, is_byte_level);
    }

    std::string gguf_tok_model = profile.tokenizer_model_name(mod_type);

    gw.add_kv_string("tokenizer.ggml.model", gguf_tok_model);
    gw.add_kv_array_str("tokenizer.ggml.tokens", tokens);
    gw.add_kv_array_f32("tokenizer.ggml.scores", scores);
    gw.add_kv_array_i32("tokenizer.ggml.token_type", toktypes);

    if (mod_type == "bpe") {
        const JsonValue& merges_val = mod.at_or_null("merges");
        if (merges_val.is_array() && !merges_val.as_array().empty()) {
            std::vector<std::string> merges;
            merges.reserve(merges_val.as_array().size());
            for (const auto& m : merges_val.as_array()) {
                if (m.is_string()) {
                    merges.push_back(m.as_string());
                } else if (m.is_array() && m.as_array().size() == 2) {
                    std::string p0 = encode_spaces_for_gguf_merge(m.as_array()[0].as_string());
                    std::string p1 = encode_spaces_for_gguf_merge(m.as_array()[1].as_string());
                    merges.push_back(std::move(p0) + " " + std::move(p1));
                }
            }
            if (!merges.empty()) {
                gw.add_kv_array_str("tokenizer.ggml.merges", merges);
            }
        }
    }

    std::string tok_pre = profile.tokenizer_pre_name(mod.at_or_null("ignore_merges").as_bool(false));
    if (gguf_tok_model != "llama" && gguf_tok_model != "t5") {
        gw.add_kv_string("tokenizer.ggml.pre", tok_pre);
    }

    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t pad_id = -1;
    int32_t unk_id = -1;
    if (mod.contains("unk_id") && mod.at_or_null("unk_id").is_int()) {
        int64_t u = mod.at_or_null("unk_id").as_int(-1);
        if (u >= 0) unk_id = static_cast<int32_t>(u);
    }
    if (src.has_tokenizer_config) {
        bos_id = find_token_id_by_value(src.tokenizer_json, src.tokenizer_config.at_or_null("bos_token"), tok_to_id);
        eos_id = find_token_id_by_value(src.tokenizer_json, src.tokenizer_config.at_or_null("eos_token"), tok_to_id);
        pad_id = find_token_id_by_value(src.tokenizer_json, src.tokenizer_config.at_or_null("pad_token"), tok_to_id);
        if (unk_id < 0) {
            unk_id = find_token_id_by_value(src.tokenizer_json, src.tokenizer_config.at_or_null("unk_token"), tok_to_id);
        }
    }
    if (bos_id < 0 && src.has_generation_config) {
        bos_id = static_cast<int32_t>(src.generation_config.at_or_null("bos_token_id").as_int(-1));
    }
    if (bos_id < 0) {
        int64_t c_bos = get_hparam_int(src, {"bos_token_id"}, -1);
        if (c_bos >= 0) bos_id = static_cast<int32_t>(c_bos);
    }
    if (eos_id < 0 && src.has_generation_config) {
        const JsonValue& ev = src.generation_config.at_or_null("eos_token_id");
        if (ev.is_int()) eos_id = static_cast<int32_t>(ev.as_int(-1));
        else if (ev.is_array() && !ev.as_array().empty()) eos_id = static_cast<int32_t>(ev.as_array()[0].as_int(-1));
    }
    if (eos_id < 0) {
        int64_t c_eos = get_hparam_int(src, {"eos_token_id"}, -1);
        if (c_eos >= 0) eos_id = static_cast<int32_t>(c_eos);
    }
    if (pad_id < 0 && src.has_generation_config) {
        pad_id = static_cast<int32_t>(src.generation_config.at_or_null("pad_token_id").as_int(-1));
    }

    if (bos_id >= 0) gw.add_kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(bos_id));
    if (eos_id >= 0) gw.add_kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(eos_id));
    if (pad_id >= 0) gw.add_kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(pad_id));
    if (unk_id >= 0) gw.add_kv_u32("tokenizer.ggml.unknown_token_id", static_cast<uint32_t>(unk_id));
    if (gguf_tok_model == "t5") {
        auto check_prepends_metaspace = [](const auto& self, const JsonValue& node) -> bool {
            if (!node.is_object()) return false;
            const std::string t = node.at_or_null("type").as_string();
            if (t == "Sequence") {
                const JsonValue& items = node.contains("normalizers")
                    ? node.at_or_null("normalizers")
                    : node.at_or_null("pretokenizers");
                if (items.is_array()) {
                    for (const auto& it : items.as_array()) {
                        if (self(self, it)) return true;
                    }
                }
                return false;
            }
            if (t == "Prepend" && node.at_or_null("prepend").as_string() == "▁") {
                return true;
            }
            if (t == "Replace" && node.at_or_null("content").as_string() == "▁") {
                const JsonValue& pat = node.at_or_null("pattern");
                if (pat.is_object() && pat.at_or_null("Regex").as_string().find('^') != std::string::npos) {
                    return true;
                }
            }
            if (t == "Metaspace") {
                if (node.contains("add_prefix_space") && node.at_or_null("add_prefix_space").as_bool(false)) {
                    return true;
                }
                if (node.contains("prepend_scheme") && node.at_or_null("prepend_scheme").as_string() != "never") {
                    return true;
                }
            }
            return false;
        };
        if (check_prepends_metaspace(check_prepends_metaspace, src.tokenizer_json.at_or_null("normalizer")) ||
            check_prepends_metaspace(check_prepends_metaspace, src.tokenizer_json.at_or_null("pre_tokenizer"))) {
            gw.add_kv_bool("tokenizer.ggml.add_space_prefix", true);
            gw.add_kv_bool("tokenizer.ggml.remove_extra_whitespaces", false);
        }
    }
    const std::string_view eot_text = profile.extra_eot_token_text();
    if (!eot_text.empty()) {
        auto eit = tok_to_id.find(std::string(eot_text));
        if (eit != tok_to_id.end()) {
            gw.add_kv_u32("tokenizer.ggml.eot_token_id", static_cast<uint32_t>(eit->second));
        }
    }

    profile.write_extra_tokenizer_kv(gw, src.tokenizer_config, src.has_tokenizer_config);

    if (src.has_generation_config && src.generation_config.contains("suppress_tokens")) {
        const JsonValue& sup = src.generation_config.at_or_null("suppress_tokens");
        if (sup.is_array() && !sup.as_array().empty()) {
            std::vector<int32_t> sup_ids;
            for (const auto& sv : sup.as_array()) sup_ids.push_back(static_cast<int32_t>(sv.as_int(0)));
            gw.add_kv_array_i32("tokenizer.ggml.suppress_tokens", sup_ids);
        }
    }

    if (src.has_tokenizer_config && src.tokenizer_config.contains("chat_template") &&
        src.tokenizer_config.at_or_null("chat_template").is_string()) {
        gw.add_kv_string("tokenizer.chat_template", src.tokenizer_config.at_or_null("chat_template").as_string());
    } else if (!src.chat_template.empty()) {
        gw.add_kv_string("tokenizer.chat_template", src.chat_template);
    }
}

std::vector<uint64_t> gguf_dims_for_bundle(const StQuantBundle& b, bool squeeze_1d = false) {
    const auto& shp = b.weight.shape;
    std::vector<uint64_t> out;
    if (shp.empty()) {
        out.push_back(1);
        return out;
    }
    // Reverse SafeTensors dims into GGUF dims, unpacking packed U32 cols
    for (size_t i = shp.size(); i-- > 0;) {
        uint64_t d = static_cast<uint64_t>(shp[i]);
        if (i + 1 == shp.size()) {
            if (b.quant_type == "nvfp4" || b.quant_type == "mlx_affine4") d *= 8;
            else if (b.quant_type == "mxfp8") d *= 4;
            else if (b.quant_type == "mxfp4_dsv4") d *= 2;
        }
        if (squeeze_1d && d == 1 && shp.size() > 1) continue;
        out.push_back(d);
    }
    if (out.empty()) out.push_back(1);
    return out;
}

uint32_t choose_ggml_type(const StQuantBundle& b,
                          bool is_norm_or_1d,
                          bool is_embed,
                          bool is_gate_router,
                          bool native_mlx = false,
                          uint32_t col_align_req = 1) {
    if (is_norm_or_1d) return kGgmlTypeF32;
    if (is_embed) {
        if (b.quant_type == "nvfp4") {
            if (native_mlx) {
                uint64_t ncols = static_cast<uint64_t>(b.weight.shape.back()) * 8;
                if (ncols % 16 == 0) return kGgmlTypeMlxNvfp4;
            }
            return kGgmlTypeQ8_0;
        }
        if (b.quant_type == "mxfp8") {
            if (native_mlx) {
                uint64_t ncols = static_cast<uint64_t>(b.weight.shape.back()) * 4;
                if (ncols % 32 == 0) return kGgmlTypeMlxMxfp8;
            }
            return kGgmlTypeQ8_0;
        }
        if (b.quant_type == "mlx_affine4") {
            uint64_t ncols = static_cast<uint64_t>(b.weight.shape.back()) * 8;
            const uint32_t gs = (b.group_size > 0) ? b.group_size : 64u;
            if (ncols % 32 == 0 && (gs == 32u || gs == 64u || gs == 128u) && ncols % gs == 0) {
                return kGgmlTypeQ4_1;
            }
            return (ncols % 32 == 0) ? kGgmlTypeQ8_0 : kGgmlTypeBF16;
        }
        if (b.quant_type == "fp8_block32") return kGgmlTypeBF16;
        if (b.weight.dtype == "F32") return kGgmlTypeF32;
        if (b.weight.dtype == "F16") return kGgmlTypeF16;
        return kGgmlTypeBF16;
    }
    if (is_gate_router) {
        if (b.quant_type == "nvfp4" || b.quant_type == "mxfp8" || b.quant_type == "fp8_block32" ||
            b.quant_type == "mlx_affine4") {
            return native_mlx ? kGgmlTypeF32 : kGgmlTypeQ8_0;
        }
        return kGgmlTypeF32;
    }
    if (b.quant_type == "mlx_affine4") {
        uint64_t ncols = static_cast<uint64_t>(b.weight.shape.back()) * 8;
        const uint32_t gs = (b.group_size > 0) ? b.group_size : 64u;
        if (ncols % 32 == 0 && (gs == 32u || gs == 64u || gs == 128u) && ncols % gs == 0) {
            return kGgmlTypeQ4_1;
        }
        return (ncols % 32 == 0) ? kGgmlTypeQ8_0 : kGgmlTypeBF16;
    }
    if (b.quant_type == "nvfp4") {
        uint64_t ncols = static_cast<uint64_t>(b.weight.shape.back()) * 8;
        if (native_mlx) {
            if (ncols % 16 == 0 && (col_align_req <= 1 || col_align_req % 16 == 0)) {
                return kGgmlTypeMlxNvfp4;
            }
            return kGgmlTypeQ8_0;
        }
        if (ncols % 64 == 0) return kGgmlTypeNVFP4;
        return kGgmlTypeQ8_0;
    }
    if (b.quant_type == "mxfp8") {
        uint64_t ncols = static_cast<uint64_t>(b.weight.shape.back()) * 4;
        if (native_mlx) {
            if (ncols % 32 == 0 && (col_align_req <= 1 || col_align_req % 32 == 0)) {
                return kGgmlTypeMlxMxfp8;
            }
            return kGgmlTypeBF16;
        }
        if (ncols % 32 == 0) return kGgmlTypeQ8_0;
        return kGgmlTypeBF16;
    }
    if (b.quant_type == "fp8_block32") {
        return kGgmlTypeBF16;
    }
    if (b.quant_type == "mxfp4_dsv4") {
        return kGgmlTypeMXFP4;
    }
    if (b.weight.dtype == "F32") return kGgmlTypeF32;
    if (b.weight.dtype == "F16") return kGgmlTypeF16;
    return kGgmlTypeBF16;
}

} // namespace

void apply_sampling_defaults_from_json(const JsonValue& obj, ModelSamplingDefaults& out) {
    if (!obj.is_object()) {
        return;
    }
    auto read_f = [&](const char* key, bool& has_flag, float& dst, bool require_positive, bool allow_negative) {
        if (!obj.contains(key)) return;
        const JsonValue& v = obj.at_or_null(key);
        if (!v.is_number()) return;
        const double d = v.as_double(0.0);
        if (!std::isfinite(d)) return;
        if (require_positive && d <= 0.0) return;
        if (!allow_negative && d < 0.0) return;
        has_flag = true;
        dst = static_cast<float>(d);
    };
    read_f("temperature", out.has_temperature, out.temperature, false, false);
    read_f("top_p", out.has_top_p, out.top_p, false, false);
    if (obj.contains("top_k") && obj.at_or_null("top_k").is_number()) {
        const int64_t k = obj.at_or_null("top_k").as_int(-1);
        if (k >= 0) {
            out.has_top_k = true;
            out.top_k = static_cast<uint32_t>(k);
        }
    }
    read_f("min_p", out.has_min_p, out.min_p, false, false);
    if (obj.contains("repeat_penalty")) {
        read_f("repeat_penalty", out.has_repeat_penalty, out.repeat_penalty, true, false);
    } else {
        read_f("repetition_penalty", out.has_repeat_penalty, out.repeat_penalty, true, false);
    }
    read_f("presence_penalty", out.has_presence_penalty, out.presence_penalty, false, true);
    read_f("frequency_penalty", out.has_frequency_penalty, out.frequency_penalty, false, true);
}

bool normalize_moe_quant_mode(std::string_view raw, std::string& normalized_out) {
    std::string s = ascii_lower(raw);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty() || s == "none" || s == "off" || s == "0" || s == "false") {
        normalized_out = "none";
        return true;
    }
    if (s == "auto" || s == "mixed" || s == "q4_0" || s == "iq3_xxs" ||
        s == "q2_k" || s == "q3_k" || s == "iq2_s" || s == "iq2_xs" ||
        s == "iq2_xxs" || s == "iq1_s" || s == "q2_0") {
        normalized_out = std::move(s);
        return true;
    }
    return false;
}

bool normalize_dense_quant_mode(std::string_view raw, std::string& normalized_out) {
    std::string s = ascii_lower(raw);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty() || s == "none" || s == "off" || s == "0" || s == "false") {
        normalized_out = "none";
        return true;
    }
    if (s == "q4_0" || s == "q4_k" || s == "q8_0") {
        normalized_out = std::move(s);
        return true;
    }
    return false;
}

bool is_precision_sensitive_dense_tensor(std::string_view gname, bool is_embd) {
    if (is_embd || gname == "token_embd.weight" || gname == "output.weight") {
        return true;
    }
    return gname.find("hc_") != std::string_view::npos;
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
namespace {
size_t get_stderr_tty_cols() {
#if !defined(_WIN32)
    struct winsize ws {};
    if (::ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 20) {
        return static_cast<size_t>(ws.ws_col);
    }
#endif
    return 80;
}

std::string format_progress_bar_12(double ratio, int& pct_out) {
    const double clamped = std::clamp(ratio, 0.0, 1.0);
    pct_out = static_cast<int>(std::round(clamped * 100.0));
    constexpr int kBar = 12;
    const int filled = static_cast<int>(std::round(clamped * kBar));
    std::string bar(kBar, ' ');
    for (int i = 0; i < kBar; ++i) {
        if (i < filled) bar[static_cast<size_t>(i)] = '=';
        else if (i == filled && pct_out < 100) bar[static_cast<size_t>(i)] = '>';
    }
    return bar;
}

std::string format_load_progress(const std::string& label,
                                 double ratio,
                                 size_t moe_done,
                                 size_t moe_total,
                                 uint64_t moe_dst_done,
                                 uint64_t moe_dst_total,
                                 uint64_t moe_src_done,
                                 double moe_elapsed_sec,
                                 size_t dense_done,
                                 size_t dense_total,
                                 size_t max_cols) {
    int pct = 0;
    const std::string bar = format_progress_bar_12(ratio, pct);

    char buf[256];
    if (moe_done > 0 && moe_total > 0) {
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        constexpr double kMiB = 1024.0 * 1024.0;
        const double dst_done_g = static_cast<double>(moe_dst_done) / kGiB;
        const double dst_tot_g = static_cast<double>(moe_dst_total) / kGiB;
        const double mb_s = (moe_elapsed_sec > 0.05 && moe_src_done > 0)
            ? (static_cast<double>(moe_src_done) / kMiB / moe_elapsed_sec)
            : 0.0;
        const bool show_eta = (moe_done > 0 && moe_done < moe_total && moe_elapsed_sec > 0.05);
        const double eta_s = show_eta
            ? (moe_elapsed_sec * static_cast<double>(moe_total - moe_done) / static_cast<double>(moe_done))
            : 0.0;
        if (show_eta) {
            std::snprintf(buf, sizeof(buf),
                          "Loading (%s) [%s] %d%% (MoE %zu/%zu) %.1f/%.1fG %.0fMB/s ETA %.0fs",
                          label.c_str(), bar.c_str(), pct, moe_done, moe_total,
                          dst_done_g, dst_tot_g, mb_s, eta_s);
        } else {
            std::snprintf(buf, sizeof(buf),
                          "Loading (%s) [%s] %d%% (MoE %zu/%zu) %.1f/%.1fG %.0fMB/s",
                          label.c_str(), bar.c_str(), pct, moe_done, moe_total,
                          dst_done_g, dst_tot_g, mb_s);
        }
        std::string out(buf);
        if (max_cols > 0 && out.size() > max_cols) {
            if (show_eta) {
                std::snprintf(buf, sizeof(buf),
                              "Loading (%s) [%s] %d%% (%zu/%zu) %.0fMB/s ETA %.0fs",
                              label.c_str(), bar.c_str(), pct, moe_done, moe_total, mb_s, eta_s);
            } else {
                std::snprintf(buf, sizeof(buf),
                              "Loading (%s) [%s] %d%% (%zu/%zu) %.0fMB/s",
                              label.c_str(), bar.c_str(), pct, moe_done, moe_total, mb_s);
            }
            out = buf;
            if (out.size() > max_cols) out.resize(max_cols);
        }
        return out;
    }

    if (dense_done > 0 && dense_total > 0) {
        std::snprintf(buf, sizeof(buf),
                      "Loading (%s) [%s] %d%% (Dense %zu/%zu)",
                      label.c_str(), bar.c_str(), pct, dense_done, dense_total);
    } else {
        std::snprintf(buf, sizeof(buf),
                      "Loading (%s) [%s] %d%%",
                      label.c_str(), bar.c_str(), pct);
    }
    std::string out(buf);
    if (max_cols > 0 && out.size() > max_cols) {
        out.resize(max_cols);
    }
    return out;
}

class LoadPhaseProgress {
public:
    explicit LoadPhaseProgress(std::string label)
        : label_(label.empty() ? std::string("model") : std::move(label)),
#if !defined(_WIN32)
          is_tty_(::isatty(STDERR_FILENO) != 0)
#else
          is_tty_(false)
#endif
    {}

    ~LoadPhaseProgress() { clear(); }

    void update(double ratio, std::string_view detail, bool force = false) {
        report_load_progress(detail, std::clamp(ratio, 0.0, 0.99));
        std::lock_guard<std::mutex> lk(mtx_);
        if (is_tty_) {
            const auto now = std::chrono::steady_clock::now();
            if (!force && printed_ && detail == last_stage_ &&
                last_print_.time_since_epoch().count() != 0 &&
                std::chrono::duration_cast<std::chrono::milliseconds>(now - last_print_).count() < 80) {
                return;
            }
            last_print_ = now;
            last_stage_ = std::string(detail);
            int pct = 0;
            const std::string bar = format_progress_bar_12(std::clamp(ratio, 0.0, 0.99), pct);
            pct = std::clamp(pct, 0, 99);
            const size_t max_cols = std::max<size_t>(1, get_stderr_tty_cols() - 1);
            std::string line = "Loading (" + label_ + ") [" + bar + "] " + std::to_string(pct) + "%";
            if (!detail.empty()) {
                line += " (" + std::string(detail) + ")";
            }
            if (line.size() > max_cols) {
                line.resize(max_cols);
            }
            std::fprintf(stderr, "\r\x1b[2K%s", line.c_str());
            std::fflush(stderr);
            printed_ = true;
        } else if (!non_tty_announced_) {
            non_tty_announced_ = true;
            std::fprintf(stderr, "[phollama] Loading %s...\n", label_.c_str());
            std::fflush(stderr);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (is_tty_ && printed_) {
            std::fprintf(stderr, "\r\x1b[2K");
            std::fflush(stderr);
            printed_ = false;
        }
    }

private:
    std::string label_;
    bool is_tty_ = false;
    bool printed_ = false;
    bool non_tty_announced_ = false;
    std::string last_stage_;
    std::chrono::steady_clock::time_point last_print_{};
    std::mutex mtx_;
};
} // namespace
#endif

std::string format_moe_quant_progress(const std::string& mode,
                                      size_t done_tensors,
                                      size_t total_tensors,
                                      uint64_t src_bytes_done,
                                      uint64_t src_bytes_total,
                                      uint64_t dst_bytes_done,
                                      uint64_t dst_bytes_total,
                                      double elapsed_sec,
                                      size_t max_cols) {
    (void)src_bytes_total;
    const size_t safe_total = std::max<size_t>(1, total_tensors);
    const size_t clamped_done = std::min(done_tensors, safe_total);
    const double ratio = static_cast<double>(clamped_done) / static_cast<double>(safe_total);
    const int pct = static_cast<int>(std::round(ratio * 100.0));

    constexpr int kBarWidth = 12;
    const int filled = static_cast<int>(std::round(ratio * kBarWidth));
    std::string bar(kBarWidth, ' ');
    for (int i = 0; i < kBarWidth; ++i) {
        if (i < filled) bar[static_cast<size_t>(i)] = '=';
        else if (i == filled && clamped_done < safe_total) bar[static_cast<size_t>(i)] = '>';
    }

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    const double dst_done_g = static_cast<double>(dst_bytes_done) / kGiB;
    const double dst_tot_g = static_cast<double>(dst_bytes_total) / kGiB;
    const double mb_s = (elapsed_sec > 0.05 && src_bytes_done > 0)
        ? (static_cast<double>(src_bytes_done) / kMiB / elapsed_sec)
        : 0.0;

    char buf[256];
    const bool show_eta = (clamped_done > 0 && clamped_done < safe_total && elapsed_sec > 0.05);
    const double eta_s = show_eta
        ? (elapsed_sec * static_cast<double>(safe_total - clamped_done) / static_cast<double>(clamped_done))
        : 0.0;

    if (show_eta) {
        std::snprintf(buf, sizeof(buf),
                      "MoE (%s) [%s] %zu/%zu (%d%%) %.1f/%.1fG %.0fMB/s ETA %.0fs",
                      mode.c_str(), bar.c_str(), clamped_done, safe_total, pct,
                      dst_done_g, dst_tot_g, mb_s, eta_s);
    } else {
        std::snprintf(buf, sizeof(buf),
                      "MoE (%s) [%s] %zu/%zu (%d%%) %.1f/%.1fG %.0fMB/s",
                      mode.c_str(), bar.c_str(), clamped_done, safe_total, pct,
                      dst_done_g, dst_tot_g, mb_s);
    }
    std::string out(buf);
    if (max_cols > 0 && out.size() > max_cols) {
        if (show_eta) {
            std::snprintf(buf, sizeof(buf),
                          "MoE (%s) [%s] %zu/%zu (%d%%) %.0fMB/s ETA %.0fs",
                          mode.c_str(), bar.c_str(), clamped_done, safe_total, pct, mb_s, eta_s);
        } else {
            std::snprintf(buf, sizeof(buf),
                          "MoE (%s) [%s] %zu/%zu (%d%%) %.0fMB/s",
                          mode.c_str(), bar.c_str(), clamped_done, safe_total, pct, mb_s);
        }
        out = buf;
        if (out.size() > max_cols) {
            out.resize(max_cols);
        }
    }
    return out;
}

std::string select_auto_moe_quant_mode(uint64_t moe_elements,
                                       uint64_t dense_bytes,
                                       uint64_t avail_ram_bytes,
                                       uint64_t total_ram_bytes) {
    if (total_ram_bytes == 0) {
        return "mixed";
    }
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    const uint64_t k1_5GiB = 1536ULL * 1024ULL * 1024ULL;
    const uint64_t k2GiB = 2ULL * kGiB;
    const uint64_t q4_0_est = dense_bytes + (moe_elements * 18ULL) / 32ULL + k2GiB;
    const uint64_t mixed_est = dense_bytes + (moe_elements * 104ULL) / 256ULL + k2GiB;

    if (avail_ram_bytes >= q4_0_est + k1_5GiB ||
        (total_ram_bytes >= 48ULL * kGiB && avail_ram_bytes >= q4_0_est)) {
        return "q4_0";
    }
    if (total_ram_bytes >= 24ULL * kGiB && avail_ram_bytes >= mixed_est) {
        return "mixed";
    }
    if (total_ram_bytes >= 48ULL * kGiB && avail_ram_bytes + k2GiB >= mixed_est) {
        return "mixed";
    }
    return "q2_k";
}

bool is_huggingface_safetensors_dir(const std::string& path) {
    if (!is_dir(path)) return false;
    if (!is_regular_file(join_path(path, "config.json")) &&
        !is_regular_file(join_path(path, "params.json"))) {
        return false;
    }
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(std::filesystem::path(path), ec)) {
        if (ec) break;
        std::string nm = ent.path().filename().string();
        if (!nm.empty() && nm[0] != '.' && ends_with(nm, ".safetensors") &&
            is_regular_file(join_path(path, nm))) {
            return true;
        }
    }
    return false;
}

bool is_ollama_models_root(const std::string& dir_path) {
    if (!is_dir(dir_path)) return false;
    return is_dir(join_path(dir_path, "blobs")) &&
           (is_dir(join_path(dir_path, "manifests")) || is_dir(join_path(dir_path, "manifests-v2")));
}

bool parse_ollama_manifest(const std::string& manifest_path,
                           OllamaManifestInfo& out,
                           std::string* err) {
    uint64_t sz = 0;
    if (!is_regular_file(manifest_path, &sz) || sz == 0 || sz > 16ULL * 1024ULL * 1024ULL) {
        if (err) *err = "Not a valid manifest file size";
        return false;
    }
    std::string store_root = find_ollama_store_root(manifest_path);
    if (store_root.empty()) {
        if (err) *err = "Could not locate Ollama blobs/ directory for manifest";
        return false;
    }
    std::string text;
    try {
        text = read_text_file(manifest_path, 16 * 1024 * 1024);
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
    size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || text[first] != '{') {
        if (err) *err = "Manifest does not start with JSON object";
        return false;
    }

    JsonValue root;
    try {
        root = JsonValue::parse(text);
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }

    std::string model_id = derive_ollama_model_id(manifest_path, store_root);
    std::string mt = root.at_or_null("mediaType").as_string();
    if (mt == "application/vnd.ollama.manifest.list.v2+json" || root.contains("manifests")) {
        const JsonValue& list = root.at_or_null("manifests");
        if (!list.is_array()) {
            if (err) *err = "Manifest list missing 'manifests' array";
            return false;
        }
        // Check gguf variants first if blobs exist locally, otherwise safetensors variants
        std::vector<std::string> ordered_digests;
        for (const auto& item : list.as_array()) {
            if (item.at_or_null("format").as_string() == "gguf") {
                std::string d = item.at_or_null("digest").as_string();
                if (!d.empty()) ordered_digests.push_back(d);
            }
        }
        for (const auto& item : list.as_array()) {
            if (item.at_or_null("format").as_string() != "gguf") {
                std::string d = item.at_or_null("digest").as_string();
                if (!d.empty()) ordered_digests.push_back(d);
            }
        }
        std::string blobs_dir = join_path(store_root, "blobs");
        for (const auto& dig : ordered_digests) {
            std::string cand_path = join_path(blobs_dir, digest_to_blob_name(dig));
            if (!is_regular_file(cand_path)) continue;
            try {
                JsonValue sub = JsonValue::parse(read_text_file(cand_path, 16 * 1024 * 1024));
                if (parse_v2_manifest_object(sub, store_root, model_id, out, err)) {
                    return true;
                }
            } catch (...) {
            }
        }
        if (err && err->empty()) *err = "No locally available variant in manifest list";
        return false;
    }

    return parse_v2_manifest_object(root, store_root, model_id, out, err);
}

std::vector<DiscoveredOllamaModel> discover_ollama_models(const std::string& store_root) {
    std::vector<DiscoveredOllamaModel> result;
    std::set<std::string> seen_ids;
    std::vector<std::string> candidates;

    for (const char* sub : {"manifests", "manifests-v2"}) {
        std::string p = join_path(store_root, sub);
        if (is_dir(p)) collect_files_recursive(p, candidates);
    }

    for (const auto& mf : candidates) {
        OllamaManifestInfo mi;
        if (!parse_ollama_manifest(mf, mi, nullptr)) continue;
        if (seen_ids.count(mi.model_id)) continue;
        seen_ids.insert(mi.model_id);
        result.push_back({mi.model_id, mf});
    }
    return result;
}

bool parse_proc_meminfo_bytes(std::string_view meminfo_text,
                              uint64_t& avail_ram_out,
                              uint64_t& total_ram_out) {
    avail_ram_out = 0;
    total_ram_out = 0;
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    bool has_avail = false;
    uint64_t mem_free_kb = 0;
    uint64_t buffers_kb = 0;
    uint64_t cached_kb = 0;
    uint64_t sreclaimable_kb = 0;

    auto parse_kb = [](std::string_view rest, uint64_t& out) {
        size_t pos = 0;
        while (pos < rest.size() && (rest[pos] == ' ' || rest[pos] == '\t')) ++pos;
        uint64_t val = 0;
        size_t digits = 0;
        while (pos < rest.size() && rest[pos] >= '0' && rest[pos] <= '9') {
            val = val * 10ULL + static_cast<uint64_t>(rest[pos] - '0');
            ++pos;
            ++digits;
        }
        if (digits > 0) {
            out = val;
            return true;
        }
        return false;
    };

    size_t start = 0;
    while (start < meminfo_text.size()) {
        size_t end = meminfo_text.find('\n', start);
        std::string_view line = (end == std::string_view::npos)
                                    ? meminfo_text.substr(start)
                                    : meminfo_text.substr(start, end - start);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.rfind("MemTotal:", 0) == 0) {
            parse_kb(line.substr(9), mem_total_kb);
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            if (parse_kb(line.substr(13), mem_avail_kb)) {
                has_avail = true;
            }
        } else if (line.rfind("MemFree:", 0) == 0) {
            parse_kb(line.substr(8), mem_free_kb);
        } else if (line.rfind("Buffers:", 0) == 0) {
            parse_kb(line.substr(8), buffers_kb);
        } else if (line.rfind("Cached:", 0) == 0) {
            parse_kb(line.substr(7), cached_kb);
        } else if (line.rfind("SReclaimable:", 0) == 0) {
            parse_kb(line.substr(13), sreclaimable_kb);
        }
        if (end == std::string_view::npos) break;
        start = end + 1;
    }

    if (mem_total_kb > 0) {
        total_ram_out = mem_total_kb * 1024ULL;
    }
    if (has_avail && mem_avail_kb > 0) {
        avail_ram_out = mem_avail_kb * 1024ULL;
    } else if (mem_free_kb + buffers_kb + cached_kb + sreclaimable_kb > 0) {
        uint64_t fallback = (mem_free_kb + buffers_kb + cached_kb + sreclaimable_kb) * 1024ULL;
        if (total_ram_out > 0 && fallback > total_ram_out) {
            fallback = total_ram_out;
        }
        avail_ram_out = fallback;
    }
    if (total_ram_out > 0 && avail_ram_out > total_ram_out) {
        avail_ram_out = total_ram_out;
    }
    return (total_ram_out > 0 || avail_ram_out > 0);
}

uint64_t compute_macos_available_ram_bytes(uint64_t total_ram_bytes,
                                           uint64_t page_size,
                                           uint64_t free_count,
                                           uint64_t inactive_count,
                                           uint64_t speculative_count,
                                           uint64_t purgeable_count,
                                           uint64_t internal_page_count,
                                           uint64_t wire_count,
                                           uint64_t compressor_page_count) {
    if (total_ram_bytes == 0 || page_size == 0) {
        return 0;
    }
    const uint64_t classic_avail =
        (free_count + inactive_count + speculative_count + purgeable_count) * page_size;
    const uint64_t anon_pages = (internal_page_count > purgeable_count)
                                    ? (internal_page_count - purgeable_count)
                                    : 0ULL;
    const uint64_t non_evict_bytes =
        (anon_pages + wire_count + compressor_page_count) * page_size;
    const uint64_t reclaimable = (total_ram_bytes > non_evict_bytes)
                                     ? (total_ram_bytes - non_evict_bytes)
                                     : 0ULL;
    return std::min(classic_avail, reclaimable);
}

size_t compute_uma_moe_cache_safe_cap_bytes(const UmaMoeSafetyClampInput& in) {
    constexpr size_t kMinCacheBytes = 256ULL * 1024ULL * 1024ULL;
    constexpr size_t kAlignBytes    = 64ULL * 1024ULL * 1024ULL;
    size_t safe_cap = in.active_moe_bytes;
    if (safe_cap == 0) {
        return 0;
    }
    if (in.avail_ram_bytes > 0) {
        const size_t ram_cap = (in.avail_ram_bytes > in.reserve_bytes)
            ? std::max<size_t>(kMinCacheBytes, static_cast<size_t>((in.avail_ram_bytes - in.reserve_bytes) & ~(kAlignBytes - 1ULL)))
            : std::min<size_t>(in.active_moe_bytes, kMinCacheBytes);
        safe_cap = std::min(safe_cap, ram_cap);
    }
    if (in.cap_gpu_total_bytes > 0) {
        const uint64_t cap_gpu_free = (in.cap_gpu_total_bytes > in.max_gpu_used_bytes)
            ? (in.cap_gpu_total_bytes - in.max_gpu_used_bytes)
            : 0ULL;
        const size_t gpu_cap = (cap_gpu_free > in.gpu_reserve_bytes)
            ? std::max<size_t>(kMinCacheBytes, static_cast<size_t>((cap_gpu_free - in.gpu_reserve_bytes) & ~(kAlignBytes - 1ULL)))
            : std::min<size_t>(in.active_moe_bytes, kMinCacheBytes);
        safe_cap = std::min(safe_cap, gpu_cap);
    } else if (in.total_ram_bytes > 0) {
        const uint64_t uma_headroom = (in.total_ram_bytes > in.max_gpu_used_bytes)
            ? (in.total_ram_bytes - in.max_gpu_used_bytes)
            : 0ULL;
        const size_t total_uma_cap = (uma_headroom > in.reserve_bytes)
            ? std::max<size_t>(kMinCacheBytes, static_cast<size_t>((uma_headroom - in.reserve_bytes) & ~(kAlignBytes - 1ULL)))
            : std::min<size_t>(in.active_moe_bytes, kMinCacheBytes);
        safe_cap = std::min(safe_cap, total_uma_cap);
    }
    return safe_cap;
}

void query_system_ram_bytes(uint64_t& avail_ram_out, uint64_t& total_ram_out) {
    avail_ram_out = 0;
    total_ram_out = 0;
#if defined(__APPLE__)
    size_t sz = sizeof(total_ram_out);
    ::sysctlbyname("hw.memsize", &total_ram_out, &sz, nullptr, 0);
    vm_size_t page_sz = 16384;
    ::host_page_size(::mach_host_self(), &page_sz);
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                           reinterpret_cast<host_info64_t>(&vm), &cnt) == KERN_SUCCESS) {
        avail_ram_out = compute_macos_available_ram_bytes(
            total_ram_out,
            static_cast<uint64_t>(page_sz),
            static_cast<uint64_t>(vm.free_count),
            static_cast<uint64_t>(vm.inactive_count),
            static_cast<uint64_t>(vm.speculative_count),
            static_cast<uint64_t>(vm.purgeable_count),
            static_cast<uint64_t>(vm.internal_page_count),
            static_cast<uint64_t>(vm.wire_count),
            static_cast<uint64_t>(vm.compressor_page_count));
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (::GlobalMemoryStatusEx(&st)) {
        total_ram_out = static_cast<uint64_t>(st.ullTotalPhys);
        avail_ram_out = static_cast<uint64_t>(st.ullAvailPhys);
    }
#else
    const long pg_sz = ::sysconf(_SC_PAGESIZE);
    const long phys_pg = ::sysconf(_SC_PHYS_PAGES);
    const long av_pg = ::sysconf(_SC_AVPHYS_PAGES);
    if (pg_sz > 0 && phys_pg > 0) total_ram_out = static_cast<uint64_t>(pg_sz) * static_cast<uint64_t>(phys_pg);
    if (pg_sz > 0 && av_pg > 0) avail_ram_out = static_cast<uint64_t>(pg_sz) * static_cast<uint64_t>(av_pg);
#if defined(__linux__)
    {
        std::ifstream meminfo("/proc/meminfo");
        if (meminfo) {
            std::string contents((std::istreambuf_iterator<char>(meminfo)),
                                 std::istreambuf_iterator<char>());
            uint64_t proc_avail = 0;
            uint64_t proc_total = 0;
            if (parse_proc_meminfo_bytes(contents, proc_avail, proc_total)) {
                if (proc_total > 0) total_ram_out = proc_total;
                if (proc_avail > 0) avail_ram_out = proc_avail;
            }
        }
    }
#endif
#endif
    if (const char* cap_env = std::getenv("PHOLLAMA_UMA_CAP_MIB"); cap_env && cap_env[0] != '\0') {
        const uint64_t cap_mib = std::strtoull(cap_env, nullptr, 10);
        if (cap_mib >= 512ULL) {
            const uint64_t cap_bytes = cap_mib * 1024ULL * 1024ULL;
            if (total_ram_out == 0 || cap_bytes < total_ram_out) {
                total_ram_out = cap_bytes;
                const uint64_t cap_avail = (cap_bytes * 4ULL) / 5ULL;
                avail_ram_out = (avail_ram_out > 0) ? std::min(avail_ram_out, cap_avail) : cap_avail;
            }
        }
    }
}

double probe_model_uncached_read_mbps(const std::string& model_path) {
    if (model_path.empty()) {
        return 0.0;
    }
    namespace fs = std::filesystem;
    std::string target = model_path;
    std::error_code ec;
    const ModelFormat fmt = detect_model_format(model_path);
    if (fmt == ModelFormat::OllamaManifest) {
        OllamaManifestInfo mi;
        if (!parse_ollama_manifest(model_path, mi, nullptr) || !mi.is_gguf || mi.gguf_blob_path.empty()) {
            return 0.0;
        }
        target = mi.gguf_blob_path;
    } else if (fs::is_directory(target, ec) && !ec) {
        std::string best_path;
        uint64_t best_size = 0;
        for (const auto& entry : fs::directory_iterator(target, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) continue;
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (ext != ".gguf" && ext != ".safetensors") continue;
            const uint64_t sz = entry.file_size(ec);
            if (!ec && sz > best_size) {
                best_size = sz;
                best_path = entry.path().string();
            }
        }
        if (best_path.empty()) {
            return 0.0;
        }
        target = std::move(best_path);
    }

    const uint64_t fsize = fs::is_regular_file(target, ec) && !ec ? fs::file_size(target, ec) : 0ULL;
    constexpr uint64_t kMinProbeFileBytes = 4ULL * 1024ULL * 1024ULL;
    if (ec || fsize < kMinProbeFileBytes) {
        return 0.0;
    }

    const std::string cache_key = target + "#" + std::to_string(fsize);
    static std::mutex s_probe_mtx;
    static std::unordered_map<std::string, double> s_probe_cache;
    {
        std::lock_guard<std::mutex> lk(s_probe_mtx);
        if (auto it = s_probe_cache.find(cache_key); it != s_probe_cache.end()) {
            return it->second;
        }
    }

    constexpr size_t kBlockBytes = 1024ULL * 1024ULL;
    constexpr size_t kNumThreads = 4u;
    constexpr size_t kBlocksPerThread = 2u;
    constexpr size_t kTotalBlocks = kNumThreads * kBlocksPerThread;
    const uint64_t span = (fsize > kBlockBytes) ? (fsize - kBlockBytes) : 0ULL;
    double mbps = 0.0;
    std::atomic<size_t> total_read{0};

#if defined(_WIN32)
    const std::wstring wpath = fs::path(target).wstring();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(kNumThreads);
    for (size_t tid = 0; tid < kNumThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            void* aligned_buf = _aligned_malloc(kBlockBytes, 4096);
            if (aligned_buf == nullptr) return;
            HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                h = CreateFileW(wpath.c_str(), GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            }
            if (h != INVALID_HANDLE_VALUE) {
                size_t local_read = 0;
                for (size_t bi = 0; bi < kBlocksPerThread; ++bi) {
                    const size_t idx = tid * kBlocksPerThread + bi;
                    uint64_t off = (kTotalBlocks > 1) ? (span * static_cast<uint64_t>(idx)) / (kTotalBlocks - 1ULL) : 0ULL;
                    off &= ~4095ULL;
                    LARGE_INTEGER li{};
                    li.QuadPart = static_cast<LONGLONG>(off);
                    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
                        break;
                    }
                    DWORD nread = 0;
                    if (!ReadFile(h, aligned_buf, static_cast<DWORD>(kBlockBytes), &nread, nullptr) || nread == 0) {
                        break;
                    }
                    local_read += static_cast<size_t>(nread);
                }
                CloseHandle(h);
                total_read.fetch_add(local_read, std::memory_order_relaxed);
            }
            _aligned_free(aligned_buf);
        });
    }
    for (auto& w : workers) w.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const size_t read_bytes = total_read.load(std::memory_order_relaxed);
    if (read_bytes > 0 && elapsed > 0.0) {
        mbps = (static_cast<double>(read_bytes) / (1024.0 * 1024.0)) / elapsed;
    }
#elif defined(__APPLE__) || defined(__linux__)
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(kNumThreads);
    for (size_t tid = 0; tid < kNumThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            void* aligned_buf = nullptr;
            if (posix_memalign(&aligned_buf, 4096, kBlockBytes) != 0 || aligned_buf == nullptr) return;
            int fd = -1;
#if defined(__linux__)
            fd = ::open(target.c_str(), O_RDONLY | O_DIRECT);
            bool used_direct = (fd >= 0);
            if (fd < 0) {
                fd = ::open(target.c_str(), O_RDONLY);
            }
            if (fd >= 0 && !used_direct) {
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
#else
            fd = ::open(target.c_str(), O_RDONLY);
            if (fd >= 0) {
                (void)::fcntl(fd, F_NOCACHE, 1);
            }
#endif
            if (fd >= 0) {
                size_t local_read = 0;
                for (size_t bi = 0; bi < kBlocksPerThread; ++bi) {
                    const size_t idx = tid * kBlocksPerThread + bi;
                    uint64_t off = (kTotalBlocks > 1) ? (span * static_cast<uint64_t>(idx)) / (kTotalBlocks - 1ULL) : 0ULL;
                    off &= ~4095ULL;
                    size_t got = 0;
                    while (got < kBlockBytes) {
                        const ssize_t n = ::pread(fd, static_cast<uint8_t*>(aligned_buf) + got,
                                                  kBlockBytes - got, static_cast<off_t>(off + got));
                        if (n < 0 && errno == EINTR) {
                            continue;
                        }
                        if (n <= 0) {
                            break;
                        }
                        got += static_cast<size_t>(n);
                    }
                    if (got == 0) {
                        break;
                    }
                    local_read += got;
                }
                ::close(fd);
                total_read.fetch_add(local_read, std::memory_order_relaxed);
            }
            std::free(aligned_buf);
        });
    }
    for (auto& w : workers) w.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const size_t read_bytes = total_read.load(std::memory_order_relaxed);
    if (read_bytes > 0 && elapsed > 0.0) {
        mbps = (static_cast<double>(read_bytes) / (1024.0 * 1024.0)) / elapsed;
    }
#endif

    {
        std::lock_guard<std::mutex> lk(s_probe_mtx);
        s_probe_cache[cache_key] = mbps;
    }
    return mbps;
}

SmartLoadTuneResult apply_smart_load_defaults(EngineLoadOptions& lopts,
                                              const ExplicitEngineOptions& explicit_opts,
                                              ModelFormat fmt,
                                              bool is_safetensors_origin,
                                              uint64_t weight_bytes,
                                              uint64_t total_ram_bytes,
                                              std::string_view arch) {
    return apply_smart_load_defaults(
        lopts, explicit_opts, fmt, is_safetensors_origin, weight_bytes, total_ram_bytes, arch, SmartLoadModelHints{});
}

SmartLoadTuneResult apply_smart_load_defaults(EngineLoadOptions& lopts,
                                              const ExplicitEngineOptions& explicit_opts,
                                              ModelFormat fmt,
                                              bool is_safetensors_origin,
                                              uint64_t weight_bytes,
                                              uint64_t total_ram_bytes,
                                              std::string_view arch,
                                              const SmartLoadModelHints& hints) {
    SmartLoadTuneResult out;
    if (weight_bytes == 0 || (total_ram_bytes == 0 && hints.discrete_gpu_vram_total_bytes == 0)) {
        return out;
    }

    const bool has_discrete_gpu =
        (hints.discrete_gpu_vram_total_bytes > 0) && (lopts.n_gpu_layers != 0);
    const uint64_t gpu_vram_total = has_discrete_gpu ? hints.discrete_gpu_vram_total_bytes : 0ULL;
    const uint64_t gpu_vram_free = has_discrete_gpu
        ? ((hints.discrete_gpu_vram_free_bytes > 0)
               ? std::min(hints.discrete_gpu_vram_free_bytes, gpu_vram_total)
               : gpu_vram_total)
        : 0ULL;

    std::vector<std::string> applied_items;

    constexpr uint64_t kGiBBytes = 1024ULL * 1024ULL * 1024ULL;
    const bool is_hybrid_sparse_kv_arch =
        (arch == "qwen4exp" || arch == "nemotron_h" || arch == "nemotron_h_moe" ||
         arch == "qwen3next" || arch == "qwen35moe");
    const uint64_t kv_bytes_per_extra_tok = is_hybrid_sparse_kv_arch ? (24ULL * 1024ULL) : (128ULL * 1024ULL);
    auto is_vkv_explicit_off = [&]() -> bool {
        std::string vm = lopts.kv_virtual_mode;
        std::transform(vm.begin(), vm.end(), vm.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return vm == "off" || vm == "0" || vm == "false";
    };
    const uint64_t ctx_mem_ref = has_discrete_gpu ? std::max(total_ram_bytes, gpu_vram_total) : total_ram_bytes;
    auto default_agent_ctx = [&]() -> uint32_t {
        constexpr uint64_t k14GiB = 14ULL * 1024ULL * 1024ULL * 1024ULL;
        constexpr uint64_t k24GiB = 24ULL * 1024ULL * 1024ULL * 1024ULL;
        if (arch == "qwen4exp" && !is_vkv_explicit_off()) {
            return 131072u;
        }
        if (is_hybrid_sparse_kv_arch) {
            return (ctx_mem_ref >= k14GiB) ? 32768u : 16384u;
        }
        if (lopts.kv_grow && ctx_mem_ref >= k14GiB) {
            return (ctx_mem_ref >= k24GiB) ? 16384u : 8192u;
        }
        return 4096u;
    };
    const uint64_t non_ple_bytes =
        (hints.ple_weight_bytes > 0 && hints.ple_weight_bytes < weight_bytes)
            ? (weight_bytes - hints.ple_weight_bytes)
            : weight_bytes;
    const uint64_t effective_kv_bpt = (hints.kv_q8_bytes_per_token > 0)
        ? std::clamp<uint64_t>((hints.kv_q8_bytes_per_token * 5ULL) / 4ULL, 4096ULL, 131072ULL)
        : kv_bytes_per_extra_tok;
    auto is_vkv_active_for_ctx = [&](uint32_t ctx_tokens) -> bool {
        std::string vm = lopts.kv_virtual_mode;
        std::transform(vm.begin(), vm.end(), vm.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (vm == "off" || vm == "0" || vm == "false") return false;
        if (vm == "on" || vm == "1" || vm == "true") return true;
        return ctx_tokens >= 65536u;
    };
    auto resident_kv_tokens_for_ctx = [&](uint32_t ctx_tokens) -> uint32_t {
        if (!is_vkv_active_for_ctx(ctx_tokens)) return ctx_tokens;
        const uint32_t cap = std::max<uint32_t>(512u, lopts.kv_virtual_hot_tokens) + 8192u;
        return std::min<uint32_t>(ctx_tokens, cap);
    };
    constexpr uint64_t kDiscreteVramComputeReserve = 1024ULL * 1024ULL * 1024ULL;
    auto kv_dtype_scale_x2 = [](std::string_view dt) -> uint64_t {
        std::string low(dt);
        std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (low == "q4_0" || low == "q4" || low == "q4_1" || low == "hq4_0" ||
            low == "q4_0_h" || low == "iq4_nl") {
            return 1ULL;
        }
        if (low == "q8_0" || low == "q8" || low == "f8_e4m3" || low == "fp8") {
            return 2ULL;
        }
        if (low == "q5_0" || low == "q5_1") {
            return 3ULL;
        }
        if (low == "f32" || low == "fp32") {
            return 8ULL;
        }
        return 4ULL; // f16 / bf16
    };
    const uint64_t eff_k_x2 = explicit_opts.cache_type_k ? kv_dtype_scale_x2(lopts.cache_type_k) : 2ULL;
    const uint64_t eff_v_x2 = explicit_opts.cache_type_v ? kv_dtype_scale_x2(lopts.cache_type_v) : 2ULL;
    const uint64_t kv_mult_x4 = eff_k_x2 + eff_v_x2;
    const uint32_t eff_parallel_for_vram = explicit_opts.n_parallel ? std::max<uint32_t>(1u, lopts.n_parallel) : 1u;

    uint64_t os_and_kv_reserve = std::max<uint64_t>(2560ULL * 1024ULL * 1024ULL, total_ram_bytes / 5ULL);
    if (!is_safetensors_origin &&
        (fmt == ModelFormat::Gguf || fmt == ModelFormat::OllamaManifest) &&
        is_hybrid_sparse_kv_arch &&
        hints.ple_weight_bytes >= (256ULL * 1024ULL * 1024ULL)) {
        const uint64_t ple_ws_reserve = std::min<uint64_t>(2048ULL * 1024ULL * 1024ULL, hints.ple_weight_bytes / 4ULL);
        os_and_kv_reserve = std::max<uint64_t>(4608ULL * 1024ULL * 1024ULL, total_ram_bytes / 4ULL) + ple_ws_reserve;
    }
    if ((explicit_opts.context_size || (explicit_opts.n_parallel && lopts.n_parallel > 1u)) && lopts.context_size > 0u) {
        const uint32_t res_ctx = resident_kv_tokens_for_ctx(lopts.context_size);
        const uint64_t total_res_tokens =
            static_cast<uint64_t>(res_ctx) * static_cast<uint64_t>(eff_parallel_for_vram);
        if (total_res_tokens > 4096ULL) {
            os_and_kv_reserve +=
                ((total_res_tokens - 4096ULL) * effective_kv_bpt * kv_mult_x4) / 4ULL;
        }
    }
    uint64_t uma_fit_budget = (total_ram_bytes > os_and_kv_reserve)
        ? (total_ram_bytes - os_and_kv_reserve)
        : (total_ram_bytes / 2ULL);
    if (hints.avail_ram_bytes > 0) {
        const bool mmap_gguf_reclaimable_fit =
            !is_safetensors_origin &&
            (fmt == ModelFormat::Gguf || fmt == ModelFormat::OllamaManifest) &&
            (non_ple_bytes + (10ULL << 30) <= total_ram_bytes) &&
            (hints.avail_ram_bytes * 4ULL >= non_ple_bytes * 3ULL);
        if (!mmap_gguf_reclaimable_fit) {
            const uint64_t base_avail_reserve = (non_ple_bytes + (6ULL << 30) <= total_ram_bytes)
                ? (512ULL * 1024ULL * 1024ULL)
                : (1536ULL * 1024ULL * 1024ULL);
            const uint64_t avail_reserve = (hints.ple_weight_bytes >= (1024ULL * 1024ULL * 1024ULL))
                ? std::max<uint64_t>(base_avail_reserve, 2560ULL * 1024ULL * 1024ULL)
                : base_avail_reserve;
            const uint64_t avail_budget = (hints.avail_ram_bytes > avail_reserve)
                ? (hints.avail_ram_bytes - avail_reserve)
                : (hints.avail_ram_bytes / 2ULL);
            uma_fit_budget = std::min(uma_fit_budget, avail_budget);
        }
    }

    auto vram_kv_bytes_for_ctx = [&](uint32_t ctx_tokens) -> uint64_t {
        const uint64_t res_ctx = static_cast<uint64_t>(resident_kv_tokens_for_ctx(ctx_tokens));
        return (res_ctx * effective_kv_bpt * kv_mult_x4 * static_cast<uint64_t>(eff_parallel_for_vram)) / 4ULL;
    };
    auto discrete_budget_for_ctx = [&](uint32_t ctx_tokens) -> uint64_t {
        const uint64_t reserve = kDiscreteVramComputeReserve + vram_kv_bytes_for_ctx(ctx_tokens);
        return (gpu_vram_free > reserve) ? (gpu_vram_free - reserve) : 0ULL;
    };

    bool fits_discrete_vram = false;
    uint64_t discrete_vram_fit_budget = 0ULL;
    uint32_t discrete_vram_auto_ctx = 0u;
    if (has_discrete_gpu) {
        if (explicit_opts.context_size && lopts.context_size > 0) {
            discrete_vram_fit_budget = discrete_budget_for_ctx(lopts.context_size);
            fits_discrete_vram = (non_ple_bytes <= discrete_vram_fit_budget);
        } else {
            const uint32_t base_ctx = default_agent_ctx();
            discrete_vram_fit_budget = discrete_budget_for_ctx(base_ctx);
            if (non_ple_bytes <= discrete_vram_fit_budget) {
                fits_discrete_vram = true;
                discrete_vram_auto_ctx = base_ctx;
            } else {
                for (uint32_t cand : {65536u, 32768u, 16384u, 8192u, 4096u}) {
                    if (cand >= base_ctx) continue;
                    const uint64_t cand_budget = discrete_budget_for_ctx(cand);
                    if (non_ple_bytes <= cand_budget) {
                        fits_discrete_vram = true;
                        discrete_vram_auto_ctx = cand;
                        discrete_vram_fit_budget = cand_budget;
                        break;
                    }
                }
            }
        }
    }

    const bool known_dense = hints.has_moe_info && !hints.is_moe;
    const uint64_t effective_fit_budget = has_discrete_gpu ? discrete_vram_fit_budget : uma_fit_budget;
    const uint64_t effective_pressure_mem = has_discrete_gpu ? gpu_vram_total : total_ram_bytes;

    const bool profile_ext_moe =
        !arch.empty() && get_model_convert_profile(arch).requires_external_moe_cache();
    const bool st_compact_moe_stream = has_discrete_gpu
        ? (is_safetensors_origin && hints.is_moe && hints.is_compact_quant && !fits_discrete_vram)
        : (is_safetensors_origin && hints.is_moe && hints.is_compact_quant && (non_ple_bytes > uma_fit_budget));
    const bool st_ultra_moe = has_discrete_gpu
        ? (is_safetensors_origin &&
           (profile_ext_moe || st_compact_moe_stream ||
            (!fits_discrete_vram && !known_dense && weight_bytes >= gpu_vram_total * 3ULL)))
        : (is_safetensors_origin &&
           (weight_bytes >= total_ram_bytes * 3ULL || profile_ext_moe || st_compact_moe_stream));
    const bool gguf_ultra_moe = has_discrete_gpu
        ? (!is_safetensors_origin &&
           (fmt == ModelFormat::Gguf || fmt == ModelFormat::OllamaManifest) &&
           !fits_discrete_vram &&
           (hints.is_moe || (!known_dense && weight_bytes >= gpu_vram_total * 2ULL)))
        : (!is_safetensors_origin &&
           (fmt == ModelFormat::Gguf || fmt == ModelFormat::OllamaManifest) &&
           ((weight_bytes >= total_ram_bytes * 2ULL) ||
            (hints.is_moe && non_ple_bytes > uma_fit_budget)));

    if (!explicit_opts.kv_virtual_hot_tokens && arch == "qwen4exp" &&
        !is_vkv_explicit_off() && lopts.kv_virtual_hot_tokens <= 512u &&
        !has_discrete_gpu &&
        (gguf_ultra_moe || st_ultra_moe || lopts.cpu_moe || lopts.moe_cache_mib > 0) &&
        ctx_mem_ref >= 16ULL * kGiBBytes) {
        const uint32_t base_hot = (ctx_mem_ref >= 24ULL * kGiBBytes) ? 16384u : 8192u;
        lopts.kv_virtual_hot_tokens = std::max<uint32_t>(512u, base_hot / eff_parallel_for_vram);
    }

    auto compute_moe_budget_bytes = [&]() -> uint64_t {
        const uint64_t moe_b = std::min<uint64_t>(hints.moe_weight_bytes, non_ple_bytes);
        const uint64_t dense_b = (non_ple_bytes > moe_b) ? (non_ple_bytes - moe_b) : (non_ple_bytes / 5ULL);
        const uint64_t ple_res_b = (hints.ple_weight_bytes >= (256ULL << 20)) ? (256ULL << 20) : hints.ple_weight_bytes;
        const uint64_t draft_res_b = (arch == "qwen4exp")
            ? (!lopts.draft_model_path.empty() ? (128ULL << 20) : (lopts.enable_mtp ? (576ULL << 20) : 0ULL))
            : 0ULL;
        const uint32_t eff_ctx = (explicit_opts.context_size && lopts.context_size > 0) ? lopts.context_size : default_agent_ctx();
        if (has_discrete_gpu) {
            const uint64_t fixed_vram_b = dense_b + ple_res_b + draft_res_b +
                kDiscreteVramComputeReserve + vram_kv_bytes_for_ctx(eff_ctx);
            uint64_t cap_b = (gpu_vram_free > fixed_vram_b) ? (gpu_vram_free - fixed_vram_b) : 0ULL;
            cap_b = std::min<uint64_t>(cap_b, (gpu_vram_free * 85ULL) / 100ULL);
            return cap_b;
        }
        const uint32_t res_eff_ctx = resident_kv_tokens_for_ctx(eff_ctx);
        const uint64_t total_res_tokens =
            static_cast<uint64_t>(res_eff_ctx) * static_cast<uint64_t>(eff_parallel_for_vram);
        const uint64_t kv_comp_b = (896ULL << 20) +
            ((total_res_tokens > 4096ULL)
                 ? ((total_res_tokens - 4096ULL) * effective_kv_bpt * kv_mult_x4) / 4ULL
                 : 0ULL);
        const uint64_t os_res_b = std::max<uint64_t>(3072ULL << 20, (total_ram_bytes * 12ULL) / 100ULL);
        const uint64_t fixed_b = os_res_b + dense_b + ple_res_b + draft_res_b + kv_comp_b;
        uint64_t cap_b = (total_ram_bytes > fixed_b) ? (total_ram_bytes - fixed_b) : 0ULL;
        if (hints.avail_ram_bytes > 0) {
            const uint64_t avail_floor_b = (1536ULL << 20) + dense_b + ple_res_b + draft_res_b + kv_comp_b;
            const uint64_t avail_cap_b = (hints.avail_ram_bytes > avail_floor_b)
                ? (hints.avail_ram_bytes - avail_floor_b)
                : 0ULL;
            cap_b = std::min(cap_b, avail_cap_b);
        }
        return cap_b;
    };
    auto compute_dense_aware_moe_cache_mib = [&](size_t fallback_mib) -> size_t {
        if (hints.moe_weight_bytes == 0) {
            return fallback_mib;
        }
        const uint64_t moe_b = std::min<uint64_t>(hints.moe_weight_bytes, non_ple_bytes);
        uint64_t cap_b = compute_moe_budget_bytes();
        if (cap_b < (512ULL << 20)) cap_b = (512ULL << 20);
        if (has_discrete_gpu) {
            cap_b = std::min<uint64_t>(cap_b, (moe_b * 90ULL) / 100ULL);
        } else {
            cap_b = std::min<uint64_t>({cap_b, (total_ram_bytes * 72ULL) / 100ULL, (moe_b * 95ULL) / 100ULL});
        }
        const size_t rounded_mib = static_cast<size_t>((cap_b / (256ULL << 20)) * 256ULL);
        return std::max<size_t>(512u, rounded_mib);
    };

    if (st_ultra_moe) {
        if (!explicit_opts.cpu_moe && !explicit_opts.n_cpu_moe && !explicit_opts.tensor_buft_overrides &&
            !lopts.cpu_moe && lopts.n_cpu_moe <= 0) {
            lopts.cpu_moe = true;
            applied_items.push_back("--cpu-moe");
        }
        if (!explicit_opts.moe_quant && lopts.moe_quant != "none") {
            lopts.moe_quant = "none";
        }
        if (!explicit_opts.enable_mtp && !explicit_opts.draft_model_path && lopts.enable_mtp &&
            total_ram_bytes > 0 && non_ple_bytes > total_ram_bytes &&
            ((lopts.cpu_moe && arch == "qwen4exp")
                 ? (total_ram_bytes < 16ULL * kGiBBytes)
                 : (total_ram_bytes <= 24ULL * kGiBBytes))) {
            lopts.enable_mtp = false;
            applied_items.push_back("--no-mtp");
        }
        if (!explicit_opts.dense_quant && !hints.is_compact_quant && effective_pressure_mem <= 40ULL * kGiBBytes &&
            (lopts.dense_quant.empty() || lopts.dense_quant == "none")) {
            lopts.dense_quant = "q4_k";
            applied_items.push_back("--dense-quant q4_k");
        }
        if (!explicit_opts.moe_cache_mib && lopts.moe_cache_mib == 0) {
            size_t fallback_mib = 0;
            if (has_discrete_gpu) {
                const size_t vram_free_mib = static_cast<size_t>(gpu_vram_free / (1024ULL * 1024ULL));
                fallback_mib = std::clamp<size_t>((vram_free_mib * 5u) / 16u, 512u, 10240u);
            } else {
                const size_t total_ram_mib = static_cast<size_t>(total_ram_bytes / (1024ULL * 1024ULL));
                fallback_mib = (total_ram_mib <= 20480u)
                    ? std::clamp<size_t>(total_ram_mib / 4u, 512u, 4096u)
                    : std::clamp<size_t>((total_ram_mib * 5u) / 16u, 2048u, 10240u);
            }
            lopts.moe_cache_mib = compute_dense_aware_moe_cache_mib(fallback_mib);
            applied_items.push_back("--moe-cache-mib " + std::to_string(lopts.moe_cache_mib));
        }
        if (!explicit_opts.moe_cache_aware && !lopts.moe_cache_aware) {
            const bool high_l1_dflash = (arch == "qwen4exp") && (hints.moe_weight_bytes > 0) &&
                (static_cast<uint64_t>(lopts.moe_cache_mib) * 1024ULL * 1024ULL * 100ULL >= hints.moe_weight_bytes * 45ULL);
            if (!high_l1_dflash) {
                lopts.moe_cache_aware = true;
                applied_items.push_back("--moe-cache-aware");
            }
        }
        if (!explicit_opts.moe_cache_cpu_share) {
            lopts.moe_cache_cpu_share = 0.5f;
        }
        if (!explicit_opts.lazy_mode && lopts.lazy_mode != "on") {
            lopts.lazy_mode = "on";
            applied_items.push_back("--lazy-mode on");
        }
        if (!explicit_opts.cache_type_k && lopts.cache_type_k != "q8_0") {
            lopts.cache_type_k = "q8_0";
        }
        if (!explicit_opts.cache_type_v && lopts.cache_type_v != "q8_0") {
            lopts.cache_type_v = "q8_0";
        }
        if ((!explicit_opts.cache_type_k || !explicit_opts.cache_type_v) &&
            lopts.cache_type_k == "q8_0" && lopts.cache_type_v == "q8_0") {
            applied_items.push_back("KV q8_0");
        }
        if (!explicit_opts.n_parallel && lopts.n_parallel > 1) {
            lopts.n_parallel = 1;
            applied_items.push_back("--parallel 1");
        }
        if (!explicit_opts.context_size && lopts.context_size == 0) {
            lopts.context_size = default_agent_ctx();
            applied_items.push_back("--ctx-size " + std::to_string(lopts.context_size));
        }
        if (!explicit_opts.n_batch && lopts.n_batch > 256) {
            lopts.n_batch = 256u;
            applied_items.push_back("--batch-size 256");
        }
    } else if (is_safetensors_origin && weight_bytes * 100ULL >= effective_pressure_mem * 60ULL) {
        if (known_dense) {
            if (!explicit_opts.dense_quant && !hints.is_compact_quant &&
                non_ple_bytes > effective_fit_budget &&
                (lopts.dense_quant.empty() || lopts.dense_quant == "none")) {
                const uint64_t est_q8_bytes = (non_ple_bytes * 34ULL) / 64ULL;
                const uint64_t companion_reserve = (arch == "muse-glimmer") ? (2048ULL << 20) : 0ULL;
                const uint64_t q8_fit_cap = std::min<uint64_t>(effective_fit_budget, (effective_pressure_mem * 65ULL) / 100ULL);
                const char* auto_dq = (est_q8_bytes + companion_reserve <= q8_fit_cap) ? "q8_0" : "q4_0";
                lopts.dense_quant = auto_dq;
                applied_items.push_back(std::string("--dense-quant ") + auto_dq);
            }
        } else if (!(has_discrete_gpu && fits_discrete_vram)) {
            const bool user_moe_strategy = explicit_opts.moe_quant || explicit_opts.cpu_moe ||
                                           explicit_opts.n_cpu_moe || explicit_opts.moe_cache_mib ||
                                           explicit_opts.tensor_buft_overrides;
            if (!user_moe_strategy && (lopts.moe_quant.empty() || lopts.moe_quant == "none")) {
                lopts.moe_quant = "auto";
                applied_items.push_back("--moe-quant auto");
            }
        }
        if (!explicit_opts.lazy_mode && lopts.lazy_mode != "on") {
            lopts.lazy_mode = "on";
            applied_items.push_back("--lazy-mode on");
        }
        if (!explicit_opts.cache_type_k && lopts.cache_type_k != "q8_0") {
            lopts.cache_type_k = "q8_0";
        }
        if (!explicit_opts.cache_type_v && lopts.cache_type_v != "q8_0") {
            lopts.cache_type_v = "q8_0";
        }
        if ((!explicit_opts.cache_type_k || !explicit_opts.cache_type_v) &&
            lopts.cache_type_k == "q8_0" && lopts.cache_type_v == "q8_0") {
            applied_items.push_back("KV q8_0");
        }
        if (!explicit_opts.n_parallel && lopts.n_parallel > 1) {
            lopts.n_parallel = 1;
            applied_items.push_back("--parallel 1");
        }
        if (!explicit_opts.context_size && lopts.context_size == 0) {
            if (has_discrete_gpu && discrete_vram_auto_ctx > 0) {
                lopts.context_size = discrete_vram_auto_ctx;
            } else {
                lopts.context_size = (weight_bytes * 100ULL >= effective_pressure_mem * 70ULL)
                                         ? default_agent_ctx()
                                         : std::max<uint32_t>(8192u, default_agent_ctx());
            }
            applied_items.push_back("--ctx-size " + std::to_string(lopts.context_size));
        }
    } else if (!is_safetensors_origin &&
               (fmt == ModelFormat::Gguf || fmt == ModelFormat::OllamaManifest) &&
               (gguf_ultra_moe ||
                weight_bytes * 100ULL >= effective_pressure_mem * 60ULL ||
                hints.ple_weight_bytes >= (256ULL * 1024ULL * 1024ULL))) {
        if (gguf_ultra_moe) {
            if (!explicit_opts.cpu_moe && !explicit_opts.n_cpu_moe && !explicit_opts.tensor_buft_overrides &&
                !lopts.cpu_moe && lopts.n_cpu_moe <= 0) {
                lopts.cpu_moe = true;
                applied_items.push_back("--cpu-moe");
            }
            if (!explicit_opts.enable_mtp && !explicit_opts.draft_model_path && lopts.enable_mtp &&
                total_ram_bytes > 0 && non_ple_bytes > total_ram_bytes &&
                ((lopts.cpu_moe && arch == "qwen4exp")
                     ? (total_ram_bytes < 16ULL * kGiBBytes)
                     : (total_ram_bytes <= 24ULL * kGiBBytes))) {
                lopts.enable_mtp = false;
                applied_items.push_back("--no-mtp");
            }
            if (!explicit_opts.moe_cache_mib && lopts.moe_cache_mib == 0) {
                size_t fallback_mib = 0;
                if (has_discrete_gpu) {
                    const size_t vram_free_mib = static_cast<size_t>(gpu_vram_free / (1024ULL * 1024ULL));
                    fallback_mib = std::clamp<size_t>((vram_free_mib * 5u) / 16u, 512u, 10240u);
                } else {
                    const size_t total_ram_mib = static_cast<size_t>(total_ram_bytes / (1024ULL * 1024ULL));
                    fallback_mib = (total_ram_mib <= 20480u)
                        ? std::clamp<size_t>(total_ram_mib / 4u, 512u, 4096u)
                        : std::clamp<size_t>(total_ram_mib / 4u, 2048u, 8192u);
                }
                lopts.moe_cache_mib = compute_dense_aware_moe_cache_mib(fallback_mib);
                applied_items.push_back("--moe-cache-mib " + std::to_string(lopts.moe_cache_mib));
            }
            if (!explicit_opts.moe_cache_aware && !lopts.moe_cache_aware) {
                const uint64_t resident_moe_b = static_cast<uint64_t>(lopts.moe_cache_mib) * 1024ULL * 1024ULL;
                const bool high_l1_dflash = (arch == "qwen4exp") && (hints.moe_weight_bytes > 0) &&
                    (resident_moe_b * 100ULL >= hints.moe_weight_bytes * 45ULL);
                const bool fast_nvme_gguf = (hints.backing_read_mbps >= 450.0);
                if (!high_l1_dflash && !fast_nvme_gguf) {
                    lopts.moe_cache_aware = true;
                    applied_items.push_back("--moe-cache-aware");
                }
            }
            if (!explicit_opts.moe_cache_cpu_share) {
                const bool fast_nvme_l1_retain = (hints.backing_read_mbps >= 450.0) && (lopts.moe_cache_mib >= 4096u);
                lopts.moe_cache_cpu_share = fast_nvme_l1_retain ? 0.0f : 0.5f;
            }
            if (!explicit_opts.lazy_mode && lopts.lazy_mode != "on") {
                lopts.lazy_mode = "on";
                applied_items.push_back("--lazy-mode on");
            }
            if (!explicit_opts.n_batch && lopts.n_batch > 256) {
                lopts.n_batch = 256u;
                applied_items.push_back("--batch-size 256");
            }
        } else if (hints.ple_weight_bytes >= (256ULL * 1024ULL * 1024ULL)) {
            if (!explicit_opts.lazy_mode && lopts.lazy_mode != "on") {
                lopts.lazy_mode = "on";
                applied_items.push_back("--lazy-mode on");
            }
        }
        if (!explicit_opts.cache_type_k && lopts.cache_type_k != "q8_0") {
            lopts.cache_type_k = "q8_0";
        }
        if (!explicit_opts.cache_type_v && lopts.cache_type_v != "q8_0") {
            lopts.cache_type_v = "q8_0";
        }
        if ((!explicit_opts.cache_type_k || !explicit_opts.cache_type_v) &&
            lopts.cache_type_k == "q8_0" && lopts.cache_type_v == "q8_0") {
            applied_items.push_back("KV q8_0");
        }
        if (!explicit_opts.n_parallel && lopts.n_parallel > 1) {
            lopts.n_parallel = 1;
            applied_items.push_back("--parallel 1");
        }
        if (!explicit_opts.context_size && lopts.context_size == 0) {
            if (has_discrete_gpu && !gguf_ultra_moe && discrete_vram_auto_ctx > 0) {
                lopts.context_size = discrete_vram_auto_ctx;
            } else {
                lopts.context_size = default_agent_ctx();
            }
            applied_items.push_back("--ctx-size " + std::to_string(lopts.context_size));
        }
    }

    if (lopts.hyper_fast) {
        if (!explicit_opts.dense_quant && (lopts.dense_quant.empty() || lopts.dense_quant == "none")) {
            lopts.dense_quant = "q4_0";
            applied_items.push_back("--dense-quant q4_0");
        }
        bool kv_changed = false;
        if (!explicit_opts.cache_type_k && lopts.cache_type_k != "q8_0") {
            lopts.cache_type_k = "q8_0";
            kv_changed = true;
        }
        if (!explicit_opts.cache_type_v && lopts.cache_type_v != "q8_0") {
            lopts.cache_type_v = "q8_0";
            kv_changed = true;
        }
        if (kv_changed && lopts.cache_type_k == "q8_0" && lopts.cache_type_v == "q8_0" &&
            std::find(applied_items.begin(), applied_items.end(), "KV q8_0") == applied_items.end()) {
            applied_items.push_back("KV q8_0");
        }
        if (!explicit_opts.n_parallel && lopts.n_parallel > 1) {
            lopts.n_parallel = 1;
            applied_items.push_back("--parallel 1");
        }
        if (!explicit_opts.context_size && lopts.context_size == 0) {
            lopts.context_size = default_agent_ctx();
            applied_items.push_back("--ctx-size " + std::to_string(lopts.context_size));
        }
    }

    if (applied_items.empty()) {
        return out;
    }

    out.applied = true;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char hdr[224];
    if (has_discrete_gpu) {
        std::snprintf(hdr, sizeof(hdr),
                      "[phollama] auto-tuned for %.1f GiB model on %.1f GiB VRAM (%.1f GiB free) + %.1f GiB RAM: ",
                      static_cast<double>(weight_bytes) / kGiB,
                      static_cast<double>(gpu_vram_total) / kGiB,
                      static_cast<double>(gpu_vram_free) / kGiB,
                      static_cast<double>(total_ram_bytes) / kGiB);
    } else {
        std::snprintf(hdr, sizeof(hdr),
                      "[phollama] auto-tuned for %.1f GiB model on %.1f GiB RAM: ",
                      static_cast<double>(weight_bytes) / kGiB,
                      static_cast<double>(total_ram_bytes) / kGiB);
    }
    std::ostringstream oss;
    oss << hdr;
    for (size_t i = 0; i < applied_items.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << applied_items[i];
    }
    oss << " (override with explicit flags)";
    out.summary = oss.str();
    return out;
}

UmaKvComputeReserveResult estimate_uma_kv_and_compute_bytes(const UmaKvComputeReserveInput& in) {
    UmaKvComputeReserveResult out;
    const uint32_t n_slots = std::max<uint32_t>(1u, in.n_parallel);
    const uint32_t n_ctx_total = std::max<uint32_t>(32u, in.n_ctx_total);
    const uint32_t n_batch = std::max<uint32_t>(1u, in.n_batch > 0 ? in.n_batch : 512u);
    const uint32_t per_slot_ctx = std::max<uint32_t>(32u, n_ctx_total / n_slots);

    auto row_bytes_for_type = [](uint32_t t, uint64_t n_elem) -> uint64_t {
        if (n_elem == 0) return 0ULL;
#if defined(PHOLLAMA_HAS_LLAMACPP)
        return static_cast<uint64_t>(ggml_row_size(static_cast<ggml_type>(t), static_cast<int64_t>(n_elem)));
#else
        return static_cast<uint64_t>(ggml_row_bytes(t, static_cast<size_t>(n_elem)));
#endif
    };

    for (const auto& layer : in.layers) {
        if (layer.n_head_kv == 0 || (layer.head_dim_k == 0 && layer.head_dim_v == 0)) {
            continue;
        }
        uint64_t eff_ctx = n_ctx_total;
        if (layer.swa_window > 0) {
            const uint64_t swa_cells_per_slot =
                static_cast<uint64_t>(layer.swa_window) + std::min<uint64_t>(n_batch, per_slot_ctx);
            eff_ctx = std::min<uint64_t>(n_ctx_total, swa_cells_per_slot * n_slots);
        }
        const uint64_t k_row = row_bytes_for_type(in.type_k, static_cast<uint64_t>(layer.n_head_kv) * layer.head_dim_k);
        const uint64_t v_row = row_bytes_for_type(in.type_v, static_cast<uint64_t>(layer.n_head_kv) * layer.head_dim_v);
        out.kv_cache_bytes += eff_ctx * (k_row + v_row);
        if (layer.has_indexer && in.indexer_head_dim > 0) {
            out.kv_cache_bytes += eff_ctx * row_bytes_for_type(in.type_k, static_cast<uint64_t>(in.indexer_head_dim));
        }
    }

    const uint64_t ubatch = std::min<uint64_t>(n_batch, 512ULL);
    const uint64_t act_bytes = ubatch *
        (4ULL * in.n_embd + 2ULL * in.n_ff + static_cast<uint64_t>(in.n_head) * in.head_dim_k) * 4ULL;
    const uint64_t logit_bytes = ubatch * static_cast<uint64_t>(in.vocab_size) * 4ULL;
    constexpr uint64_t kMetalRuntimeOverheadBytes = 512ULL * 1024ULL * 1024ULL;
    out.compute_buffer_bytes = act_bytes + logit_bytes + kMetalRuntimeOverheadBytes;
    return out;
}

UmaDenseBudgetResult compute_uma_dense_gpu_layers(const UmaDenseBudgetInput& in) {
    UmaDenseBudgetResult out;
    out.total_block_count = static_cast<uint32_t>(in.layer_bytes.size());
    out.kv_cache_bytes = in.kv_cache_bytes;
    out.compute_buffer_bytes = in.compute_buffer_bytes;

    uint64_t sum_layers = 0;
    for (uint64_t lb : in.layer_bytes) {
        sum_layers += lb;
    }
    out.total_text_weight_bytes = in.input_layer_bytes + in.output_layer_gpu_bytes + sum_layers;
    out.gpu_offloadable_bytes = in.output_layer_gpu_bytes + sum_layers;

    const uint64_t reserve = in.kv_cache_bytes + in.compute_buffer_bytes + in.external_reserve_bytes;
    out.gpu_budget_bytes = (in.gpu_working_set_bytes > reserve)
        ? (in.gpu_working_set_bytes - reserve)
        : 0ULL;

    if (in.gpu_working_set_bytes == 0 || in.layer_bytes.empty()) {
        out.capped = false;
        out.gpu_layers = 999;
        out.gpu_block_count = static_cast<int32_t>(in.layer_bytes.size());
        out.gpu_weight_bytes = out.gpu_offloadable_bytes;
        return out;
    }

    if (out.gpu_offloadable_bytes <= out.gpu_budget_bytes) {
        out.capped = false;
        out.gpu_layers = 999;
        out.gpu_block_count = static_cast<int32_t>(in.layer_bytes.size());
        out.gpu_weight_bytes = out.gpu_offloadable_bytes;
        return out;
    }

    out.capped = true;
    // Partial offload requires CPU layers to stream through the OS page cache via mmap.
    // Bound Metal wired residency by real available RAM minus OS & CPU-layer streaming headroom
    // so Metal's 5ms requestResidency loop never pushes macOS into swap or livelocks against CPU faults.
    if (in.avail_ram_bytes > 0) {
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        uint64_t max_layer_bytes = 0;
        for (uint64_t lb : in.layer_bytes) {
            max_layer_bytes = std::max(max_layer_bytes, lb);
        }
        // Keep >= 3 GiB above macOS vm_page_free_target + >= 3 GiB (or 2x max layer)
        // for BLAS FP32 scratch & sequential CPU-layer mmap streaming so vm_pageout never swaps.
        const uint64_t os_free_headroom = 3ULL * kGiB;
        const uint64_t cpu_stream_headroom = std::max<uint64_t>(3ULL * kGiB, 2ULL * max_layer_bytes);
        const uint64_t total_ram_reserve = reserve + os_free_headroom + cpu_stream_headroom;
        const uint64_t ram_gpu_cap = (in.avail_ram_bytes > total_ram_reserve)
            ? (in.avail_ram_bytes - total_ram_reserve)
            : 0ULL;
        out.gpu_budget_bytes = std::min(out.gpu_budget_bytes, ram_gpu_cap);
    }

    if (in.output_layer_gpu_bytes > out.gpu_budget_bytes) {
        out.gpu_layers = 0;
        out.gpu_block_count = 0;
        out.gpu_weight_bytes = 0;
        return out;
    }

    // llama.cpp assigns dev_output (slot n_layers) first when n_gpu_layers >= 1,
    // then transformer blocks in reverse order from (n_layers - 1) down to 0:
    //   i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)
    uint64_t used = in.output_layer_gpu_bytes;
    int32_t blocks = 0;
    for (size_t i = in.layer_bytes.size(); i > 0; --i) {
        const uint64_t lb = in.layer_bytes[i - 1];
        if (used + lb <= out.gpu_budget_bytes) {
            used += lb;
            ++blocks;
        } else {
            break;
        }
    }
    out.gpu_block_count = blocks;
    out.gpu_layers = blocks + 1;
    out.gpu_weight_bytes = used;
    return out;
}

namespace {

bool is_safetensors_dflash_config(const JsonValue& cfg, const JsonValue& tcfg) {
    auto check_obj = [](const JsonValue& obj) -> bool {
        if (!obj.is_object()) return false;
        const JsonValue& archs = obj.at_or_null("architectures");
        if (archs.is_array()) {
            for (const auto& a : archs.as_array()) {
                const std::string ar = a.as_string();
                if (ar.find("MuseGlimmerAssistant") != std::string::npos ||
                    ar.find("DFlash") != std::string::npos ||
                    ar.find("DSpark") != std::string::npos) {
                    return true;
                }
            }
        }
        const std::string mt = ascii_lower(obj.at_or_null("model_type").as_string());
        if (mt == "dflash" || mt == "dflash2" || mt == "muse_glimmer_assistant" || mt == "dspark") {
            return true;
        }
        const JsonValue& dc = obj.at_or_null("dflash_config");
        if (dc.is_object() && !dc.as_object().empty()) {
            return true;
        }
        const JsonValue& tl = obj.at_or_null("target_layer_ids");
        if (tl.is_array() && !tl.as_array().empty()) {
            return true;
        }
        return false;
    };
    return check_obj(cfg) || check_obj(tcfg);
}

} // namespace

ModelMetadata probe_safetensors_metadata(const std::string& path, const std::string& alias) {
    LoadedSourceModel src = load_source_model(path, false);
    std::string arch = is_safetensors_dflash_config(src.config, src.text_config)
        ? std::string("dflash")
        : resolve_convert_arch_name(src.config, src.text_config);

    uint32_t vocab_size = static_cast<uint32_t>(get_hparam_int(src, {"vocab_size"}, 0));
    uint32_t ctx_len = static_cast<uint32_t>(get_hparam_int(src, {"max_position_embeddings", "n_ctx"}, 4096));

    ModelMetadata meta;
    meta.model_name = alias.empty() ? src.display_name : alias;
    meta.architecture = arch;
    meta.format = "safetensors";
    meta.quantization = "SafeTensors";
    meta.path = path;
    meta.vocab_size = vocab_size;
    meta.max_context_tokens = ctx_len;
    meta.weight_bytes = src.total_weight_bytes;
    meta.is_photon = false;
    meta.supports_prefix_cache = true;
    meta.default_sampling = extract_model_sampling_defaults(src);
    meta.extra_details["backend"] = "llama.cpp";
    uint32_t n_blocks = static_cast<uint32_t>(get_hparam_int(src, {"num_hidden_layers", "n_layers"}, 0));
    uint32_t n_exp = static_cast<uint32_t>(get_hparam_int(src, {"n_routed_experts", "num_experts", "num_local_experts"}, 0));
    ConvertProbeExtras pe;
    pe.n_blocks = n_blocks;
    pe.n_experts = n_exp;
    get_model_convert_profile(arch).refine_probe_metadata(src.config, src.text_config, pe);
    n_blocks = pe.n_blocks;
    n_exp = pe.n_experts;
    if (!pe.quantization.empty()) {
        meta.quantization = pe.quantization;
    }
    if (n_blocks > 0) meta.extra_details["block_count"] = static_cast<int64_t>(n_blocks);
    if (n_exp > 0) {
        meta.extra_details["expert_count"] = static_cast<int64_t>(n_exp);
        meta.extra_details["is_moe"] = true;
    }
    uint64_t ple_bytes = 0;
    for (const auto& sh : src.ple_shards) {
        if (sh.weight.offset_end > sh.weight.offset_begin) {
            ple_bytes += (sh.weight.offset_end - sh.weight.offset_begin);
        }
        if (sh.has_scale && sh.scale.offset_end > sh.scale.offset_begin) {
            ple_bytes += (sh.scale.offset_end - sh.scale.offset_begin);
        }
    }
    if (ple_bytes > 0) {
        meta.extra_details["ple_weight_bytes"] = static_cast<int64_t>(ple_bytes);
    }
    uint64_t moe_bytes = 0;
    for (const auto& [bname, b] : src.bundles) {
        if (bname.find("shared_expert") != std::string::npos) continue;
        if (bname.find(".experts.") == std::string::npos && bname.find(".switch_mlp.") == std::string::npos) continue;
        if (b.weight.offset_end > b.weight.offset_begin) {
            moe_bytes += (b.weight.offset_end - b.weight.offset_begin);
        }
        if (b.has_scale && b.scale.offset_end > b.scale.offset_begin) {
            moe_bytes += (b.scale.offset_end - b.scale.offset_begin);
        }
        if (b.has_bias && b.bias.offset_end > b.bias.offset_begin) {
            moe_bytes += (b.bias.offset_end - b.bias.offset_begin);
        }
    }
    if (moe_bytes == 0 && n_exp >= 8 && meta.weight_bytes > ple_bytes) {
        const uint64_t non_ple = meta.weight_bytes - ple_bytes;
        moe_bytes = std::min<uint64_t>(
            (non_ple * 90ULL) / 100ULL,
            (non_ple * static_cast<uint64_t>(n_exp - 2)) / static_cast<uint64_t>(n_exp + 8));
    }
    if (moe_bytes > 0) {
        meta.extra_details["moe_weight_bytes"] = static_cast<int64_t>(moe_bytes);
    }
    bool is_compact_quant = false;
    auto check_qobj = [&](const JsonValue& obj) {
        if (!obj.is_object()) return;
        for (const char* qk : {"quantization", "quantization_config"}) {
            const JsonValue& q = obj.at_or_null(qk);
            if (!q.is_object()) continue;
            const int64_t bits = q.at_or_null("bits").as_int(0);
            const std::string mode = ascii_lower(q.at_or_null("mode").as_string());
            const std::string meth = ascii_lower(q.at_or_null("quant_method").as_string());
            if ((bits > 0 && bits <= 4) ||
                meth == "mlx" || meth == "mxfp4" || meth == "nvfp4" ||
                meth == "fp4" || meth == "awq" || meth == "gptq") {
                is_compact_quant = true;
                if (mode == "affine" && bits == 4 && meta.quantization == "SafeTensors") {
                    meta.quantization = "MLX-4bit";
                }
            }
        }
    };
    check_qobj(src.config);
    check_qobj(src.text_config);
    if (!is_compact_quant) {
        size_t checked = 0;
        for (const auto& [_, b] : src.bundles) {
            if (b.quant_type == "nvfp4" || b.quant_type == "mxfp4_dsv4" || b.quant_type == "mlx_affine4") {
                is_compact_quant = true;
                if (b.quant_type == "mlx_affine4" && meta.quantization == "SafeTensors") {
                    meta.quantization = "MLX-4bit";
                }
                break;
            }
            if (++checked >= 64) break;
        }
    }
    meta.extra_details["is_compact_quant"] = is_compact_quant;
#if defined(PHOLLAMA_HAS_MTMD)
    meta.supports_vision = probe_embedded_safetensors_vision(path).has_vision;
#else
    meta.supports_vision = false;
#endif
    return meta;
}

ModelMetadata probe_ollama_manifest_metadata(const std::string& manifest_path, const std::string& alias) {
    OllamaManifestInfo mi;
    std::string err;
    if (!parse_ollama_manifest(manifest_path, mi, &err)) {
        throw std::runtime_error("Invalid Ollama manifest '" + manifest_path + "': " + err);
    }
    if (mi.is_gguf) {
        ModelMetadata meta = probe_model_metadata(mi.gguf_blob_path, alias.empty() ? mi.model_id : alias);
        meta.path = manifest_path;
        meta.extra_details["ollama_blob"] = mi.gguf_blob_path;
        if (!mi.params_blob_path.empty() && is_regular_file(mi.params_blob_path)) {
            try {
                JsonValue pj = JsonValue::parse(read_text_file(mi.params_blob_path, 1024 * 1024));
                apply_sampling_defaults_from_json(pj, meta.default_sampling);
            } catch (...) {
            }
        }
        return meta;
    }

    ModelMetadata meta = probe_safetensors_metadata(manifest_path, alias.empty() ? mi.model_id : alias);
    if (!mi.file_type.empty()) {
        meta.quantization = mi.file_type;
    } else if (mi.config_blob_path.size() > 0) {
        try {
            JsonValue cfg = JsonValue::parse(read_text_file(mi.config_blob_path, 4 * 1024 * 1024));
            std::string ft = cfg.at_or_null("file_type").as_string();
            if (!ft.empty()) meta.quantization = ft;
        } catch (...) {
        }
    }
    if (meta.quantization == "SafeTensors" && !mi.tensor_blobs.empty()) {
        try {
            std::map<std::string, StTensorEntry> raw;
            std::map<std::string, std::string> fmeta;
            // Inspect first non-tiny tensor blob or any quant_type hint
            for (size_t i = 0; i < std::min<size_t>(mi.tensor_blobs.size(), 8); ++i) {
                parse_safetensors_header(mi.tensor_blobs[i].second, raw, fmeta);
                if (fmeta.count("quant_type")) {
                    meta.quantization = ascii_lower(fmeta.at("quant_type"));
                    break;
                }
            }
        } catch (...) {
        }
    }
    return meta;
}

VirtualGgufHandle::~VirtualGgufHandle() {
    close();
}

VirtualGgufHandle::VirtualGgufHandle(VirtualGgufHandle&& other) noexcept
    : fp(other.fp),
      state(std::move(other.state)),
      chat_template_override(std::move(other.chat_template_override)),
      resolved_arch(std::move(other.resolved_arch)),
      resolved_name(std::move(other.resolved_name)),
      total_weight_bytes(other.total_weight_bytes) {
    other.fp = nullptr;
}

VirtualGgufHandle& VirtualGgufHandle::operator=(VirtualGgufHandle&& other) noexcept {
    if (this != &other) {
        close();
        fp = other.fp;
        state = std::move(other.state);
        chat_template_override = std::move(other.chat_template_override);
        resolved_arch = std::move(other.resolved_arch);
        resolved_name = std::move(other.resolved_name);
        total_weight_bytes = other.total_weight_bytes;
        other.fp = nullptr;
    }
    return *this;
}

void VirtualGgufHandle::rewind() {
    if (fp) {
        std::rewind(fp);
    }
    if (state) {
        state->pos = 0;
        state->cached_tensor_idx = -1;
        state->cached_shard_idx = -1;
        state->cached_bytes.clear();
    }
}

void VirtualGgufHandle::close() {
    if (fp) {
        std::fclose(fp);
        fp = nullptr;
    }
    state.reset();
}

namespace {

struct BuiltVirtualGguf {
    std::shared_ptr<VirtualGgufStreamState> state;
    std::string resolved_arch;
    std::string resolved_name;
    std::string chat_template_override;
    uint64_t total_weight_bytes = 0;
};

void push_plan_with_bytes(std::vector<VirtualTensorPlan>& plans, VirtualTensorPlan p) {
    size_t n_cols = static_cast<size_t>(p.gguf_dims.empty() ? 1 : p.gguf_dims[0]);
    size_t n_rows = 1;
    for (size_t i = 1; i < p.gguf_dims.size(); ++i) n_rows *= static_cast<size_t>(p.gguf_dims[i]);
    p.byte_size = static_cast<uint64_t>(n_rows) * ggml_row_bytes(p.ggml_type, n_cols);
    plans.push_back(std::move(p));
}

int extract_dspark_stage_index(const std::string& s, std::string& after_stage) {
    if (!starts_with(s, "mtp.")) return -1;
    size_t dot = s.find('.', 4);
    if (dot == std::string::npos || dot == 4) return -1;
    std::string num = s.substr(4, dot - 4);
    for (char c : num) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return -1;
    }
    after_stage = s.substr(dot + 1);
    return std::stoi(num);
}

std::vector<int32_t> get_hparam_i32_array(const LoadedSourceModel& src, const char* key) {
    std::vector<int32_t> out;
    const JsonValue& v = src.text_config.at_or_null(key).is_array()
        ? src.text_config.at_or_null(key)
        : src.config.at_or_null(key);
    if (v.is_array()) {
        for (const auto& e : v.as_array()) {
            out.push_back(static_cast<int32_t>(e.as_int(0)));
        }
    }
    return out;
}

void read_fp8_block_size(const LoadedSourceModel& src, size_t& block_r, size_t& block_c) {
    block_r = 32;
    block_c = 32;
    const JsonValue& qcfg = src.text_config.at_or_null("quantization_config").is_object()
        ? src.text_config.at_or_null("quantization_config")
        : src.config.at_or_null("quantization_config");
    if (qcfg.is_object() && qcfg.at_or_null("weight_block_size").is_array()) {
        const auto& wbs = qcfg.at_or_null("weight_block_size").as_array();
        if (wbs.size() >= 2) {
            block_r = static_cast<size_t>(std::max<int64_t>(1, wbs[0].as_int(32)));
            block_c = static_cast<size_t>(std::max<int64_t>(1, wbs[1].as_int(32)));
        }
    }
}

void append_single_mxfp4_expert_proj(
    std::vector<VirtualTensorPlan>& plans,
    size_t layer_idx,
    std::vector<std::pair<uint32_t, StQuantBundle>>& exps,
    std::string_view gguf_suffix,
    bool is_down_proj,
    size_t n_trunk_layers,
    bool native_mlx,
    const std::string& moe_quant) {
    if (exps.empty()) return;
    std::sort(exps.begin(), exps.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const std::vector<uint64_t> one_dims = gguf_dims_for_bundle(exps.front().second);
    if (one_dims.size() != 2) {
        throw std::runtime_error("Unexpected MXFP4 expert tensor rank");
    }
    VirtualTensorPlan ep;
    ep.gguf_name = "blk." + std::to_string(layer_idx) + "." + std::string(gguf_suffix);
    ep.gguf_dims = {one_dims[0], one_dims[1], static_cast<uint64_t>(exps.size())};
    ep.is_mtp = (layer_idx >= n_trunk_layers);
    uint32_t ext_qtype = kGgmlTypeMXFP4;
    size_t ext_blck = 32;
    if (native_mlx && moe_quant != "none" && moe_quant != "auto" &&
        resolve_moe_quant_type(moe_quant, is_down_proj, ext_qtype, ext_blck) &&
        (one_dims[0] % ext_blck == 0)) {
        ep.ggml_type = ext_qtype;
    } else {
        ep.ggml_type = kGgmlTypeMXFP4;
    }
    ep.xform = TensorTransform::ExternalMoeMxfp4;
    ep.experts.reserve(exps.size());
    for (auto& [eid, eb] : exps) {
        (void)eid;
        ep.experts.push_back(std::move(eb));
    }
    push_plan_with_bytes(plans, std::move(ep));
}

template <size_t NProj>
void append_mxfp4_expert_plans(
    std::vector<VirtualTensorPlan>& plans,
    std::vector<std::array<std::vector<std::pair<uint32_t, StQuantBundle>>, NProj>>& experts_by_layer,
    const std::array<const char*, NProj>& proj_names,
    size_t down_proj_idx,
    size_t n_trunk_layers,
    bool native_mlx,
    const std::string& moe_quant) {
    for (size_t il = 0; il < experts_by_layer.size(); ++il) {
        for (size_t proj = 0; proj < NProj; ++proj) {
            append_single_mxfp4_expert_proj(
                plans, il, experts_by_layer[il][proj], proj_names[proj],
                proj == down_proj_idx, n_trunk_layers, native_mlx, moe_quant);
        }
    }
}

void append_mxfp4_expert_plans_dynamic(
    std::vector<VirtualTensorPlan>& plans,
    std::vector<std::vector<std::vector<std::pair<uint32_t, StQuantBundle>>>>& experts_by_layer,
    const std::vector<ConvertStackedExpertProj>& proj_specs,
    size_t n_trunk_layers,
    bool native_mlx,
    const std::string& moe_quant) {
    for (size_t il = 0; il < experts_by_layer.size(); ++il) {
        for (size_t proj = 0; proj < proj_specs.size() && proj < experts_by_layer[il].size(); ++proj) {
            append_single_mxfp4_expert_proj(
                plans, il, experts_by_layer[il][proj], proj_specs[proj].gguf_suffix,
                proj_specs[proj].is_down_proj, n_trunk_layers, native_mlx, moe_quant);
        }
    }
}

template <typename EmitStdFn>
bool emit_custom_layer_tail(const ModelConvertProfile& profile,
                            const std::string& tail,
                            const std::string& pfx,
                            EmitStdFn&& emit_std) {
    ConvertLayerTailMapping sp;
    if (!profile.lookup_custom_layer_tail(tail, sp) || !sp.gguf_suffix) {
        return false;
    }
    emit_std(pfx + sp.gguf_suffix, TensorTransform::None, sp.is_norm, false, sp.is_gate, false);
    return true;
}

bool collect_dsv41_expert_bundle(
    const std::string& tail,
    int il,
    const StQuantBundle& b,
    std::vector<std::array<std::vector<std::pair<uint32_t, StQuantBundle>>, 3>>& experts_by_layer) {
    if (!starts_with(tail, "ffn.experts.") || !ends_with(tail, ".weight")) {
        return false;
    }
    const size_t pos_dot = tail.find('.', 12);
    if (pos_dot != std::string::npos) {
        const uint32_t eid = static_cast<uint32_t>(std::stoul(tail.substr(12, pos_dot - 12)));
        const std::string rem = tail.substr(pos_dot + 1);
        int proj = -1;
        if (rem == "w1.weight") proj = 0;
        else if (rem == "w2.weight") proj = 1;
        else if (rem == "w3.weight") proj = 2;
        if (proj >= 0 && il >= 0 && static_cast<size_t>(il) < experts_by_layer.size()) {
            experts_by_layer[static_cast<size_t>(il)][static_cast<size_t>(proj)].emplace_back(eid, b);
        }
    }
    return true;
}

std::vector<VirtualTensorPlan> populate_safetensors_kv_and_plans(
    KvWriter& gw,
    const LoadedSourceModel& src,
    const std::string& arch,
    bool native_mlx,
    bool include_mtp,
    const std::string& moe_quant = "none",
    const std::string& dense_quant = "none",
    const StageProgressFn& stage_cb = {}) {

    const ModelConvertProfile& profile = get_model_convert_profile(arch);

    uint32_t vocab_size = static_cast<uint32_t>(get_hparam_int(src, {"vocab_size"}, 0));
    uint32_t n_embd = static_cast<uint32_t>(get_hparam_int(src, {"hidden_size", "dim"}, 0));
    uint32_t n_layers = static_cast<uint32_t>(get_hparam_int(src, {"num_hidden_layers", "n_layers"}, 0));
    uint32_t n_heads = static_cast<uint32_t>(get_hparam_int(src, {"num_attention_heads", "n_heads"}, 0));
    uint32_t n_kv_heads = static_cast<uint32_t>(get_hparam_int(src, {"num_key_value_heads", "n_kv_heads"},
                                                               profile.default_kv_heads(n_heads)));
    uint32_t n_ff = static_cast<uint32_t>(get_hparam_int(src, {"intermediate_size", "hidden_dim"}, 0));
    if (n_ff == 0) {
        uint32_t fb_ff = profile.fallback_ff_length(src.config, src.text_config);
        if (fb_ff > 0) n_ff = fb_ff;
    }
    uint32_t ctx_len = static_cast<uint32_t>(get_hparam_int(src, {"max_position_embeddings", "n_ctx"}, 4096));
    float rms_eps = static_cast<float>(get_hparam_double(src, {"rms_norm_eps", "norm_eps"}, 1e-6));
    uint32_t head_dim = static_cast<uint32_t>(get_hparam_int(src, {"head_dim"}, n_heads > 0 ? (n_embd / n_heads) : 128));

    size_t fp8_block_r = 32;
    size_t fp8_block_c = 32;
    {
        const JsonValue& qcfg = src.text_config.at_or_null("quantization_config").is_object()
            ? src.text_config.at_or_null("quantization_config")
            : src.config.at_or_null("quantization_config");
        if (qcfg.is_object() && qcfg.at_or_null("weight_block_size").is_array()) {
            const auto& wbs = qcfg.at_or_null("weight_block_size").as_array();
            if (wbs.size() >= 2) {
                fp8_block_r = static_cast<size_t>(std::max<int64_t>(1, wbs[0].as_int(32)));
                fp8_block_c = static_cast<size_t>(std::max<int64_t>(1, wbs[1].as_int(32)));
            }
        }
    }

    double rope_theta = get_hparam_double(src, {"rope_theta"}, 10000.0);
    double partial_rot = get_hparam_double(src, {"partial_rotary_factor"}, 1.0);
    const JsonValue& rope_params = src.text_config.at_or_null("rope_parameters");
    if (rope_params.is_object()) {
        if (rope_params.contains("rope_theta")) rope_theta = rope_params.at_or_null("rope_theta").as_double(rope_theta);
        if (rope_params.contains("partial_rotary_factor")) {
            partial_rot = rope_params.at_or_null("partial_rotary_factor").as_double(partial_rot);
        }
    }

    uint32_t n_mtp_layers = 0;
    const std::string_view mtp_layer_pfx = profile.mtp_layer_prefix();
    if (include_mtp) {
        bool has_mtp_tensors = false;
        const std::string mtp0_pfx = std::string(mtp_layer_pfx) + "0.";
        for (const auto& [raw_name, _] : src.bundles) {
            bool skipped = false;
            std::string st = strip_model_prefixes(raw_name, skipped);
            if (!skipped && starts_with(st, mtp0_pfx)) {
                has_mtp_tensors = true;
                break;
            }
        }
        n_mtp_layers = profile.detect_mtp_layers(src.config, src.text_config, include_mtp, has_mtp_tensors);
    }

    const ConvertLayerLayout custom_layout = profile.build_layer_layout(src.config, src.text_config, n_mtp_layers);
    if (custom_layout.active && custom_layout.n_trunk_blocks > 0) {
        n_layers = custom_layout.n_trunk_blocks;
    }

    gw.add_kv_string("general.architecture", arch);
    gw.add_kv_string("general.name", src.display_name);
    gw.add_kv_u32(arch + ".context_length", ctx_len);
    gw.add_kv_u32(arch + ".embedding_length", n_embd);
    gw.add_kv_u32(arch + ".block_count", n_layers + n_mtp_layers);
    if (n_mtp_layers > 0) {
        gw.add_kv_u32(arch + ".nextn_predict_layers", n_mtp_layers);
    }
    gw.add_kv_u32(arch + ".attention.head_count", n_heads);
    gw.add_kv_f32(arch + ".attention.layer_norm_rms_epsilon", rms_eps);

    uint32_t lin_k_heads = static_cast<uint32_t>(get_hparam_int(src, {"linear_num_key_heads"}, 0));
    uint32_t lin_v_heads = static_cast<uint32_t>(get_hparam_int(src, {"linear_num_value_heads"}, 0));
    uint32_t lin_v_hdim = static_cast<uint32_t>(get_hparam_int(src, {"linear_value_head_dim"}, 128));

    ConvertMetadataInput meta_in;
    meta_in.arch = arch;
    meta_in.config = &src.config;
    meta_in.text_config = &src.text_config;
    meta_in.rope_params = &rope_params;
    meta_in.n_layers = n_layers;
    meta_in.n_mtp_layers = n_mtp_layers;
    meta_in.n_heads = n_heads;
    meta_in.n_kv_heads = n_kv_heads;
    meta_in.n_ff = n_ff;
    meta_in.head_dim = head_dim;
    meta_in.rope_theta = rope_theta;
    meta_in.partial_rot = partial_rot;
    meta_in.lin_k_heads = lin_k_heads;
    meta_in.lin_v_heads = lin_v_heads;
    meta_in.lin_v_hdim = lin_v_hdim;
    if (!src.ple_shards.empty() && src.ple_shards[0].weight.shape.size() == 2) {
        uint64_t cols = static_cast<uint64_t>(src.ple_shards[0].weight.shape[1]);
        if (src.ple_shards[0].quant_type == "nvfp4") cols *= 8;
        else if (src.ple_shards[0].quant_type == "mxfp8") cols *= 4;
        meta_in.ple_shard0_unpacked_cols = static_cast<uint32_t>(cols);
    }
    meta_in.ple_layer_multipliers = &src.ple_layer_multipliers;
    meta_in.ple_head_offsets = &src.ple_head_offsets;
    meta_in.ple_head_vocab_sizes = &src.ple_head_vocab_sizes;

    ConvertMetadataOutputs extra_meta;
    profile.write_attention_and_rope_kv(gw, meta_in);
    profile.write_arch_extra_kv(gw, meta_in, extra_meta);

    if (stage_cb) stage_cb(0.06, "building tokenizer");
    std::vector<int32_t> dsv41_token_map;
    write_tokenizer_kv(gw, src, profile, vocab_size,
                       !extra_meta.engram_layers.empty() ? &dsv41_token_map : nullptr);
    profile.write_post_tokenizer_kv(gw, meta_in, extra_meta, dsv41_token_map);

    if (stage_cb) stage_cb(0.08, "planning tensors");
    // Build tensor plans
    std::vector<VirtualTensorPlan> plans;
    auto push_plan = [&](VirtualTensorPlan p) {
        size_t n_cols = static_cast<size_t>(p.gguf_dims.empty() ? 1 : p.gguf_dims[0]);
        size_t n_rows = 1;
        for (size_t i = 1; i < p.gguf_dims.size(); ++i) n_rows *= static_cast<size_t>(p.gguf_dims[i]);
        p.byte_size = static_cast<uint64_t>(n_rows) * ggml_row_bytes(p.ggml_type, n_cols);
        plans.push_back(std::move(p));
    };

    auto detect_needs_norm_plus1 = [&]() -> bool {
        const NormPlusOnePolicy policy = profile.norm_plus_one_policy();
        if (policy == NormPlusOnePolicy::Always) return true;
        if (policy == NormPlusOnePolicy::Never) return false;
        for (const auto& [raw_name, b] : src.bundles) {
            bool skipped = false;
            std::string s = strip_model_prefixes(raw_name, skipped);
            if (skipped) continue;
            if (s == "layers.0.input_layernorm.weight" ||
                s == "layers.0.post_attention_layernorm.weight") {
                if (b.weight.shape.empty() || b.weight.shape[0] <= 0) continue;
                std::vector<float> vals = load_bundle_as_f32(b, 1, static_cast<size_t>(b.weight.shape[0]));
                if (vals.empty()) continue;
                double sum = 0.0;
                size_t neg = 0;
                for (float v : vals) {
                    sum += static_cast<double>(v);
                    if (v < 0.0f) ++neg;
                }
                double mean = sum / static_cast<double>(vals.size());
                double neg_frac = static_cast<double>(neg) / static_cast<double>(vals.size());
                if (mean > 0.6 && neg_frac < 0.05) {
                    return false;
                }
                return true;
            }
        }
        return true;
    };
    const bool qwen_norm_plus1 = detect_needs_norm_plus1();
    const bool need_vhead_reorder = (lin_k_heads > 0 && lin_v_heads > 0 && lin_k_heads != lin_v_heads);

    auto add_nvfp4_scale_if_needed = [&](const std::string& gguf_weight_name,
                                         const StQuantBundle& b,
                                         uint32_t weight_ggml_type,
                                         const std::vector<uint64_t>& weight_dims) {
        if (weight_ggml_type != kGgmlTypeNVFP4 && weight_ggml_type != kGgmlTypeMlxNvfp4) return;
        std::string scale_name = gguf_weight_name;
        if (ends_with(scale_name, ".weight")) {
            scale_name = scale_name.substr(0, scale_name.size() - 7) + ".scale";
        } else {
            scale_name += ".scale";
        }
        VirtualTensorPlan sp;
        sp.gguf_name = scale_name;
        uint64_t n_sc = (weight_dims.size() >= 3) ? weight_dims[2] : 1;
        sp.gguf_dims = {n_sc};
        sp.ggml_type = kGgmlTypeF32;
        sp.xform = TensorTransform::MlxScaleTensor;
        sp.bundle = b;
        push_plan(std::move(sp));
    };

    // Synthetic model-specific rope_freqs.weight (e.g. Gemma4)
    {
        std::vector<float> syn_rope = profile.build_synthetic_rope_freqs(meta_in);
        if (!syn_rope.empty()) {
            VirtualTensorPlan rp;
            rp.gguf_name = "rope_freqs.weight";
            rp.gguf_dims = {static_cast<uint64_t>(syn_rope.size())};
            rp.ggml_type = kGgmlTypeF32;
            rp.xform = TensorTransform::SyntheticF32;
            rp.synthetic_f32 = std::move(syn_rope);
            push_plan(std::move(rp));
        }
    }

    // Concatenated sharded lookup table (e.g. Qwen4 PLE / DeepSeek-V4.1 Engram)
    if (profile.supports_ple_sharded_table() && !src.ple_shards.empty()) {
        uint64_t total_rows = 0;
        uint64_t ncols = static_cast<uint64_t>(src.ple_shards[0].weight.shape[1]);
        if (src.ple_shards[0].quant_type == "nvfp4") ncols *= 8;
        else if (src.ple_shards[0].quant_type == "mxfp8") ncols *= 4;

        for (const auto& sh : src.ple_shards) {
            total_rows += static_cast<uint64_t>(sh.weight.shape[0]);
        }
        VirtualTensorPlan plep;
        plep.gguf_name = "per_layer_token_embd.weight";
        plep.gguf_dims = {ncols, total_rows};
        if (native_mlx) {
            const std::string& qt = src.ple_shards[0].quant_type;
            const std::string& dt = src.ple_shards[0].weight.dtype;
            if (qt == "nvfp4" && (ncols % 16 == 0)) plep.ggml_type = kGgmlTypeMlxNvfp4;
            else if ((qt == "mxfp8" || qt == "fp8_e8m0_row") && (ncols % 32 == 0)) plep.ggml_type = kGgmlTypeMlxMxfp8;
            else if (dt == "F16") plep.ggml_type = kGgmlTypeF16;
            else if (dt == "F32") plep.ggml_type = kGgmlTypeF32;
            else plep.ggml_type = kGgmlTypeBF16;
        } else {
            if (profile.non_native_ple_always_bf16()) {
                plep.ggml_type = kGgmlTypeBF16;
            } else {
                plep.ggml_type = (ncols % 32 == 0) ? kGgmlTypeQ4_0 : kGgmlTypeBF16;
            }
        }
        plep.xform = TensorTransform::ConcatShardsQ4_0;
        plep.shards = src.ple_shards;
        push_plan(std::move(plep));
    }

    // Index non-skipped bundles by stripped SafeTensors name for O(1) paired tensor merges.
    std::unordered_map<std::string, const StQuantBundle*> stripped_bundles;
    stripped_bundles.reserve(src.bundles.size());
    for (const auto& [raw_name, b_ent] : src.bundles) {
        bool sk = false;
        std::string s_ent = strip_model_prefixes(raw_name, sk);
        if (!sk) {
            stripped_bundles.emplace(std::move(s_ent), &b_ent);
        }
    }

    auto can_merge_hc_down_inject = [&](const StQuantBundle& b_down,
                                        const StQuantBundle& b_inj,
                                        bool& out_use_dense_quant,
                                        uint32_t& out_ggml_type) -> bool {
        out_use_dense_quant = false;
        out_ggml_type = kGgmlTypeF32;
        if (!native_mlx) return false;
        auto dims_a = gguf_dims_for_bundle(b_down);
        auto dims_b = gguf_dims_for_bundle(b_inj);
        if (dims_a.size() != 2 || dims_b.size() != 2 || dims_a[0] != dims_b[0]) {
            return false;
        }
        const uint64_t n_cols = dims_a[0];
        const uint64_t total_rows = dims_a[1] + dims_b[1];
        auto is_quantizable = [](const StQuantBundle& xb) {
            return (xb.quant_type == "mxfp8" || xb.quant_type == "nvfp4") ||
                   (xb.quant_type.empty() &&
                    (xb.weight.dtype == "BF16" || xb.weight.dtype == "F16" || xb.weight.dtype == "F32"));
        };
        uint32_t dense_qtype = 0;
        size_t dense_blck = 0;
        const bool is_4bit_dense = (dense_quant == "q4_0" || dense_quant == "q4_k");
        const bool both_already_compact =
            (b_down.quant_type == "mxfp8" || b_down.quant_type == "nvfp4") &&
            (b_inj.quant_type == "mxfp8" || b_inj.quant_type == "nvfp4");
        const std::string& effective_hc_dense =
            is_4bit_dense ? std::string("q8_0") : dense_quant;
        if (n_cols >= 256 && total_rows >= 64 &&
            !(is_4bit_dense && both_already_compact) &&
            resolve_dense_quant_type(effective_hc_dense, dense_qtype, dense_blck) &&
            (n_cols % dense_blck == 0) &&
            is_quantizable(b_down) && is_quantizable(b_inj)) {
            out_use_dense_quant = true;
            out_ggml_type = dense_qtype;
            return true;
        }
        if (b_down.quant_type == "mxfp8" && b_inj.quant_type == "mxfp8" && (n_cols % 32 == 0)) {
            out_ggml_type = kGgmlTypeMlxMxfp8;
            return true;
        }
        if (b_down.quant_type.empty() && b_inj.quant_type.empty() &&
            b_down.weight.dtype == b_inj.weight.dtype &&
            (b_down.weight.dtype == "BF16" || b_down.weight.dtype == "F16" || b_down.weight.dtype == "F32")) {
            out_ggml_type = choose_ggml_type(b_down, false, false, false, native_mlx, 1);
            return true;
        }
        return false;
    };

    const bool dsv41_layout = profile.uses_dsv41_layer_layout();
    std::vector<std::array<std::vector<std::pair<uint32_t, StQuantBundle>>, 3>> dsv41_experts;
    if (dsv41_layout) {
        dsv41_experts.resize(n_layers);
    }
    const std::vector<ConvertStackedExpertProj> stacked_exp_projs = profile.stacked_expert_projs();
    std::vector<std::vector<std::vector<std::pair<uint32_t, StQuantBundle>>>> custom_experts;
    if (!stacked_exp_projs.empty()) {
        custom_experts.assign(
            n_layers + n_mtp_layers,
            std::vector<std::vector<std::pair<uint32_t, StQuantBundle>>>(stacked_exp_projs.size()));
    }

    for (const auto& [raw_name, b] : src.bundles) {
        bool skipped = false;
        std::string s = strip_model_prefixes(raw_name, skipped);
        if (skipped) continue;

        const bool cur_mtp = starts_with(s, "mtp.") || starts_with(s, "mtp_");
        if (cur_mtp && n_mtp_layers == 0) continue;

        auto push_cur_plan = [&](VirtualTensorPlan p) {
            p.is_mtp = cur_mtp;
            push_plan(std::move(p));
        };

        auto add_cur_nvfp4_scale_if_needed = [&](const std::string& gguf_weight_name,
                                                 const StQuantBundle& sb,
                                                 uint32_t weight_ggml_type,
                                                 const std::vector<uint64_t>& weight_dims) {
            const size_t before = plans.size();
            add_nvfp4_scale_if_needed(gguf_weight_name, sb, weight_ggml_type, weight_dims);
            for (size_t k = before; k < plans.size(); ++k) {
                plans[k].is_mtp = cur_mtp;
            }
        };

        auto make_std = [&](const std::string& gname,
                            TensorTransform xf = TensorTransform::None,
                            bool is_norm = false,
                            bool is_embd = false,
                            bool is_gate = false,
                            bool squeeze1d = false,
                            uint32_t rope_unpermute_heads = 0) {
            VirtualTensorPlan p;
            p.gguf_name = gname;
            p.gguf_dims = gguf_dims_for_bundle(b, squeeze1d);
            uint32_t col_align_req = 1;
            if (xf == TensorTransform::VHeadColReorder) {
                col_align_req = lin_v_hdim;
            }
            if (xf == TensorTransform::None && b.quant_type == "fp8_block32") {
                xf = TensorTransform::DequantFP8Block32;
            }
            p.ggml_type = choose_ggml_type(b, is_norm || xf == TensorTransform::NormPlusOne ||
                                                  xf == TensorTransform::NegExp ||
                                                  xf == TensorTransform::SigmoidF32 ||
                                                  xf == TensorTransform::TwoSigmoidF32 ||
                                                  xf == TensorTransform::DiagRetentionMixF32 ||
                                                  xf == TensorTransform::SqueezeTo2D,
                                           is_embd, is_gate, native_mlx, col_align_req);
            p.xform = xf;
            p.bundle = b;
            p.fp8_block_r = fp8_block_r;
            p.fp8_block_c = fp8_block_c;
            p.reorder_n_heads = (xf == TensorTransform::UnpermuteRope)
                ? rope_unpermute_heads
                : custom_layout.reorder_n_heads;
            p.reorder_group_size = custom_layout.reorder_group_size;
            p.max_forget = custom_layout.mix_max_forget;
            if (xf == TensorTransform::VHeadRowReorderFull ||
                xf == TensorTransform::VHeadRowReorderTailV ||
                xf == TensorTransform::VHeadColReorder) {
                p.v_num_k_heads = lin_k_heads;
                p.v_num_v_heads = lin_v_heads;
                p.v_head_dim = lin_v_hdim;
                if (xf == TensorTransform::VHeadRowReorderTailV) {
                    uint32_t k_hdim = static_cast<uint32_t>(get_hparam_int(src, {"linear_key_head_dim"}, 128));
                    p.v_row_offset = static_cast<size_t>(lin_k_heads) * k_hdim * 2;
                }
            }
            uint32_t dense_qtype = 0;
            size_t dense_blck = 0;
            const bool xf_ok =
                (xf == TensorTransform::None ||
                 xf == TensorTransform::DequantFP8Block32 ||
                 xf == TensorTransform::VHeadRowReorderFull ||
                 xf == TensorTransform::VHeadRowReorderTailV ||
                 xf == TensorTransform::VHeadColReorder ||
                 xf == TensorTransform::InterleavedHeadReorder ||
                 xf == TensorTransform::UnpermuteRope);
            const bool src_quantizable =
                (b.quant_type == "mxfp8" || b.quant_type == "nvfp4" || b.quant_type == "fp8_block32") ||
                (b.quant_type.empty() &&
                 (b.weight.dtype == "BF16" || b.weight.dtype == "F16" || b.weight.dtype == "F32"));
            const bool sensitive =
                is_precision_sensitive_dense_tensor(gname, is_embd) ||
                profile.is_precision_sensitive_dense_tensor(gname);
            const bool is_4bit_dense = (dense_quant == "q4_0" || dense_quant == "q4_k");
            const bool already_compact_quant =
                (b.quant_type == "mxfp8" || b.quant_type == "nvfp4" ||
                 b.quant_type == "fp8_block32" || b.quant_type == "fp8_e8m0_row" ||
                 b.quant_type == "mlx_affine4" || b.quant_type == "mlx_affine8");
            const std::string& effective_dense_quant =
                (sensitive && is_4bit_dense) ? std::string("q8_0") : dense_quant;
            if (native_mlx && !is_norm && !is_gate && xf_ok && src_quantizable &&
                !(sensitive && is_4bit_dense && already_compact_quant) &&
                !(is_4bit_dense && b.quant_type == "mlx_affine4") &&
                p.gguf_dims.size() == 2 && p.gguf_dims[0] >= 256 && p.gguf_dims[1] >= 64 &&
                resolve_dense_quant_type(effective_dense_quant, dense_qtype, dense_blck) &&
                (p.gguf_dims[0] % dense_blck == 0)) {
                p.pre_xform = xf;
                p.xform = TensorTransform::QuantizeDense;
                p.ggml_type = dense_qtype;
            }
            std::vector<uint64_t> wdims = p.gguf_dims;
            uint32_t wtype = p.ggml_type;
            push_cur_plan(std::move(p));
            add_cur_nvfp4_scale_if_needed(gname, b, wtype, wdims);
        };

        auto to_tensor_transform = [&](ConvertTailTransform ct, bool is_recr_blk) {
            switch (ct) {
                case ConvertTailTransform::NormPlusOne: return TensorTransform::NormPlusOne;
                case ConvertTailTransform::NegExp: return TensorTransform::NegExp;
                case ConvertTailTransform::SigmoidF32: return TensorTransform::SigmoidF32;
                case ConvertTailTransform::TwoSigmoidF32: return TensorTransform::TwoSigmoidF32;
                case ConvertTailTransform::InterleavedHeadReorder: return TensorTransform::InterleavedHeadReorder;
                case ConvertTailTransform::InterleavedHeadReorderIfRecurrent:
                    return is_recr_blk ? TensorTransform::InterleavedHeadReorder : TensorTransform::None;
                case ConvertTailTransform::DiagRetentionMixF32:
                case ConvertTailTransform::None:
                default:
                    return TensorTransform::None;
            }
        };

        const std::string_view extra_emb = profile.extra_embed_tensor_name();
        if (s == "embed_tokens.weight" || (!extra_emb.empty() && s == extra_emb)) {
            make_std("token_embd.weight", TensorTransform::None, false, true);
            continue;
        }
        const std::string_view extra_head = profile.extra_lm_head_tensor_name();
        if (s == "lm_head.weight" || (!extra_head.empty() && s == extra_head)) {
            make_std("output.weight", TensorTransform::None, false, false);
            continue;
        }
        if (s == "norm.weight") {
            make_std("output_norm.weight",
                     qwen_norm_plus1 ? TensorTransform::NormPlusOne : TensorTransform::None, true);
            continue;
        }
        {
            const bool is_mtp_global =
                cur_mtp && !starts_with(s, mtp_layer_pfx);
            ConvertLayerTailMapping gm;
            if (profile.lookup_custom_global_tensor(s, is_mtp_global, gm) && gm.gguf_suffix) {
                const std::string gname = is_mtp_global
                    ? ("blk." + std::to_string(n_layers) + ".nextn." + gm.gguf_suffix)
                    : std::string(gm.gguf_suffix);
                make_std(gname, to_tensor_transform(gm.transform, false), gm.is_norm, false, gm.is_gate);
                continue;
            }
        }
        if (s == "hyper_connection_mixer.hc_norm.weight") {
            make_std("output_hc_norm.weight", TensorTransform::NormPlusOne, true);
            continue;
        }
        if (s == "hyper_connection_mixer.input_mix_weight_down.weight") {
            make_std("output_hc_down.weight");
            continue;
        }
        if (s == "hyper_connection_mixer.input_mix_weight_up.weight") {
            make_std("output_hc_up.weight");
            continue;
        }

        if (cur_mtp && !starts_with(s, mtp_layer_pfx)) {
            if (!profile.supports_mtp_global_tensors() || n_mtp_layers == 0) continue;
            const std::string nextn_pfx = "blk." + std::to_string(n_layers) + ".nextn.";
            if (s == "mtp.fc_embedding.weight") {
                const StQuantBundle* hidden_b = nullptr;
                for (const auto& [rn2, b2] : src.bundles) {
                    bool sk2 = false;
                    std::string s2 = strip_model_prefixes(rn2, sk2);
                    if (!sk2 && s2 == "mtp.fc_hidden.weight") {
                        hidden_b = &b2;
                        break;
                    }
                }
                if (hidden_b && b.weight.dtype == "BF16" && hidden_b->weight.dtype == "BF16" &&
                    b.weight.shape.size() == 2 && hidden_b->weight.shape.size() == 2) {
                    const uint64_t rows = static_cast<uint64_t>(b.weight.shape[0]);
                    const uint64_t cols_a = static_cast<uint64_t>(b.weight.shape[1]);
                    const uint64_t cols_b = static_cast<uint64_t>(hidden_b->weight.shape[1]);
                    VirtualTensorPlan eh;
                    eh.gguf_name = nextn_pfx + "eh_proj.weight";
                    eh.gguf_dims = {cols_a + cols_b, rows};
                    eh.ggml_type = kGgmlTypeBF16;
                    eh.xform = TensorTransform::ConcatColsBF16;
                    uint32_t eh_qtype = 0;
                    size_t eh_blck = 0;
                    if (native_mlx && resolve_dense_quant_type(dense_quant, eh_qtype, eh_blck) &&
                        ((cols_a + cols_b) % eh_blck == 0)) {
                        eh.pre_xform = TensorTransform::ConcatColsBF16;
                        eh.xform = TensorTransform::QuantizeDense;
                        eh.ggml_type = eh_qtype;
                    }
                    eh.bundle = b;
                    eh.bundle_b = *hidden_b;
                    eh.concat_cols_a = static_cast<size_t>(cols_a);
                    eh.concat_cols_b = static_cast<size_t>(cols_b);
                    push_cur_plan(std::move(eh));
                }
                continue;
            }
            if (s == "mtp.fc_hidden.weight") {
                continue;
            }
            if (s == "mtp.pre_fc_norm_embedding.weight") {
                make_std(nextn_pfx + "enorm.weight", TensorTransform::NormPlusOne, true);
                continue;
            }
            if (s == "mtp.pre_fc_norm_hidden.weight") {
                make_std(nextn_pfx + "hnorm.weight", TensorTransform::NormPlusOne, true);
                continue;
            }
            if (s == "mtp.hyper_connection_mixer.hc_norm.weight") {
                make_std(nextn_pfx + "hc_head_norm.weight", TensorTransform::NormPlusOne, true);
                continue;
            }
            if (s == "mtp.hyper_connection_mixer.input_mix_weight_down.weight") {
                make_std(nextn_pfx + "hc_head_down.weight");
                continue;
            }
            if (s == "mtp.hyper_connection_mixer.input_mix_weight_up.weight") {
                make_std(nextn_pfx + "hc_head_up.weight");
                continue;
            }
            continue;
        }

        std::string tail;
        int il = -1;
        bool is_mtp_layer = false;
        if (!mtp_layer_pfx.empty() && starts_with(s, mtp_layer_pfx)) {
            int mtp_idx = -1;
            if (mtp_layer_pfx == "mtp.layers.") {
                mtp_idx = extract_mtp_layer_index(s, tail);
            } else {
                const size_t dot = s.find('.', mtp_layer_pfx.size());
                if (dot != std::string::npos && dot > mtp_layer_pfx.size()) {
                    mtp_idx = std::stoi(s.substr(mtp_layer_pfx.size(), dot - mtp_layer_pfx.size()));
                    tail = s.substr(dot + 1);
                }
            }
            if (mtp_idx < 0 || static_cast<uint32_t>(mtp_idx) >= n_mtp_layers) continue;
            il = static_cast<int>(n_layers) + mtp_idx;
            is_mtp_layer = true;
        } else {
            il = extract_layer_index(s, tail);
            if (il < 0) continue;
            if (!custom_layout.raw_to_block_id.empty()) {
                if (static_cast<size_t>(il) >= custom_layout.raw_to_block_id.size()) continue;
                il = custom_layout.raw_to_block_id[static_cast<size_t>(il)];
            }
        }
        std::string pfx = "blk." + std::to_string(il) + ".";

        if (custom_layout.active) {
            if (!custom_experts.empty()) {
                uint32_t eid = 0;
                size_t proj = 0;
                if (profile.parse_stacked_expert_tail(tail, eid, proj)) {
                    if (il >= 0 && static_cast<size_t>(il) < custom_experts.size() &&
                        proj < custom_experts[static_cast<size_t>(il)].size()) {
                        custom_experts[static_cast<size_t>(il)][proj].emplace_back(eid, b);
                    }
                    continue;
                }
            }
            {
                std::string_view k_tail, v_tail, gguf_sfx;
                if (profile.lookup_conv1d_qkv_triplet(tail, k_tail, v_tail, gguf_sfx)) {
                    const std::string layer_pfx = s.substr(0, s.size() - tail.size());
                    auto kit = stripped_bundles.find(layer_pfx + std::string(k_tail));
                    auto vit = stripped_bundles.find(layer_pfx + std::string(v_tail));
                    if (kit == stripped_bundles.end() || vit == stripped_bundles.end()) {
                        throw std::runtime_error("Missing paired k/v conv1d tensor for " + s);
                    }
                    const auto dq = gguf_dims_for_bundle(b);
                    const auto dk = gguf_dims_for_bundle(*kit->second);
                    const auto dv = gguf_dims_for_bundle(*vit->second);
                    VirtualTensorPlan cp;
                    cp.gguf_name = pfx + std::string(gguf_sfx);
                    cp.gguf_dims = {dq[0], dq[1] + dk[1] + dv[1]};
                    cp.ggml_type = kGgmlTypeF32;
                    cp.xform = TensorTransform::ConcatConv1dQkv;
                    cp.bundle = b;
                    cp.bundle_b = *kit->second;
                    cp.bundle_c = *vit->second;
                    cp.reorder_n_heads = custom_layout.reorder_n_heads;
                    cp.reorder_group_size = custom_layout.reorder_group_size;
                    push_cur_plan(std::move(cp));
                    continue;
                }
            }
            if (profile.is_ignored_layer_tail(tail)) {
                continue;
            }
            const bool is_recr_blk =
                (static_cast<size_t>(il) < custom_layout.block_is_recurrent.size()) &&
                (custom_layout.block_is_recurrent[static_cast<size_t>(il)] != 0);
            ConvertLayerTailMapping sp;
            if (profile.lookup_custom_layer_tail(tail, sp) && sp.gguf_suffix) {
                if (sp.transform == ConvertTailTransform::DiagRetentionMixF32) {
                    const uint64_t ns = b.weight.shape.empty() ? 3ULL : static_cast<uint64_t>(b.weight.shape[0]);
                    VirtualTensorPlan mp;
                    mp.gguf_name = pfx + sp.gguf_suffix;
                    mp.gguf_dims = {ns, ns};
                    mp.ggml_type = kGgmlTypeF32;
                    mp.xform = TensorTransform::DiagRetentionMixF32;
                    mp.bundle = b;
                    mp.max_forget = custom_layout.mix_max_forget;
                    push_cur_plan(std::move(mp));
                } else {
                    make_std(pfx + sp.gguf_suffix,
                             to_tensor_transform(sp.transform, is_recr_blk),
                             sp.is_norm, false, sp.is_gate);
                }
            }
            continue;
        }

        if (dsv41_layout) {
            if (collect_dsv41_expert_bundle(tail, il, b, dsv41_experts)) {
                continue;
            }
            if (tail == "engram.k_weight" || tail == "ffn.gate.bias_vl") continue;
            if (tail == "engram.q_weight") {
                const std::string k_key = "layers." + std::to_string(il) + ".engram.k_weight";
                auto kit = stripped_bundles.find(k_key);
                if (kit != stripped_bundles.end()) {
                    VirtualTensorPlan gp;
                    gp.gguf_name = pfx + "engram_gate.weight";
                    gp.gguf_dims = gguf_dims_for_bundle(b);
                    gp.ggml_type = kGgmlTypeF32;
                    gp.xform = TensorTransform::FoldMulF32;
                    gp.bundle = b;
                    gp.bundle_b = *(kit->second);
                    gp.fp8_block_r = fp8_block_r;
                    gp.fp8_block_c = fp8_block_c;
                    push_cur_plan(std::move(gp));
                }
                continue;
            }
            emit_custom_layer_tail(profile, tail, pfx, make_std);
            continue;
        }

        if (arch == "nemotron_h" || arch == "nemotron_h_moe") {
            if (tail == "mixer.conv1d.weight") {
                make_std(pfx + "ssm_conv1d.weight", TensorTransform::SqueezeTo2D, true, false, false, true);
                continue;
            }
            if (tail == "mixer.A_log") {
                const uint64_t n_ssm_head = b.weight.shape.empty() ? 1ULL : static_cast<uint64_t>(b.weight.shape[0]);
                VirtualTensorPlan ap;
                ap.gguf_name = pfx + "ssm_a";
                ap.gguf_dims = {1ULL, n_ssm_head};
                ap.ggml_type = kGgmlTypeF32;
                ap.xform = TensorTransform::NegExp;
                ap.bundle = b;
                push_cur_plan(std::move(ap));
                continue;
            }
            if (tail == "mixer.D") {
                const uint64_t n_ssm_head = b.weight.shape.empty() ? 1ULL : static_cast<uint64_t>(b.weight.shape[0]);
                VirtualTensorPlan dp;
                dp.gguf_name = pfx + "ssm_d";
                dp.gguf_dims = {1ULL, n_ssm_head};
                dp.ggml_type = kGgmlTypeF32;
                dp.xform = TensorTransform::None;
                dp.bundle = b;
                push_cur_plan(std::move(dp));
                continue;
            }
            if (tail == "mixer.norm.weight") {
                const uint64_t total_n = b.weight.shape.empty() ? 1ULL : static_cast<uint64_t>(b.weight.shape[0]);
                const uint64_t n_groups = static_cast<uint64_t>(std::max<int64_t>(1, get_hparam_int(src, {"n_groups", "mamba_n_groups"}, 8)));
                VirtualTensorPlan np;
                np.gguf_name = pfx + "ssm_norm.weight";
                np.gguf_dims = {total_n / n_groups, n_groups};
                np.ggml_type = kGgmlTypeF32;
                np.xform = TensorTransform::None;
                np.bundle = b;
                push_cur_plan(std::move(np));
                continue;
            }
            if (tail == "mixer.switch_mlp.fc1.weight" || tail == "mixer.switch_mlp.fc2.weight") {
                const bool is_down_proj = (tail == "mixer.switch_mlp.fc2.weight");
                const std::string exps_name = pfx + (is_down_proj ? "ffn_down_exps.weight" : "ffn_up_exps.weight");
                const std::vector<uint64_t> exps_dims = gguf_dims_for_bundle(b);
                uint32_t moe_qtype = 0;
                size_t moe_blck = 0;
                const bool src_quantizable =
                    (b.quant_type == "nvfp4" || b.quant_type == "mxfp8") ||
                    (b.quant_type.empty() &&
                     (b.weight.dtype == "BF16" || b.weight.dtype == "F16" || b.weight.dtype == "F32"));
                if (native_mlx && !is_mtp_layer && src_quantizable &&
                    resolve_moe_quant_type(moe_quant, is_down_proj, moe_qtype, moe_blck) &&
                    !exps_dims.empty() && (exps_dims[0] % moe_blck == 0)) {
                    VirtualTensorPlan qp;
                    qp.gguf_name = exps_name;
                    qp.gguf_dims = exps_dims;
                    qp.ggml_type = moe_qtype;
                    qp.xform = TensorTransform::QuantizeMoeExperts;
                    qp.bundle = b;
                    push_cur_plan(std::move(qp));
                } else {
                    make_std(exps_name);
                }
                continue;
            }
        }

        {
            ConvertLayerTailMapping sp;
            if (profile.lookup_custom_layer_tail(tail, sp) && sp.gguf_suffix) {
                make_std(pfx + sp.gguf_suffix,
                         to_tensor_transform(sp.transform, false),
                         sp.is_norm, false, sp.is_gate);
                continue;
            }
        }

        // Norms
        if (tail == "input_layernorm.weight") {
            make_std(pfx + "attn_norm.weight", qwen_norm_plus1 ? TensorTransform::NormPlusOne : TensorTransform::None, true);
        } else if (tail == "post_attention_layernorm.weight") {
            const bool post_attn_norm_style = profile.uses_post_attention_norm_name();
            std::string gname = post_attn_norm_style ? (pfx + "post_attention_norm.weight") : (pfx + "ffn_norm.weight");
            make_std(gname, qwen_norm_plus1 ? TensorTransform::NormPlusOne : TensorTransform::None, true);
        } else if (tail == "pre_feedforward_layernorm.weight") {
            const TensorTransform ffw_xf = profile.uses_gemma_ffw_norm_plus_one() ? TensorTransform::NormPlusOne : TensorTransform::None;
            make_std(pfx + "ffn_norm.weight", ffw_xf, true);
        } else if (tail == "post_feedforward_layernorm.weight") {
            const TensorTransform ffw_xf = profile.uses_gemma_ffw_norm_plus_one() ? TensorTransform::NormPlusOne : TensorTransform::None;
            make_std(pfx + "post_ffw_norm.weight", ffw_xf, true);
        } else if (tail == "layer_scalar") {
            make_std(pfx + "layer_output_scale.weight", TensorTransform::None, true);
        } else if (tail == "self_attn.q_proj.weight") {
            uint32_t unperm_heads = 0;
            if (profile.unpermute_rope_for_tail(tail, n_heads, n_kv_heads, unperm_heads)) {
                make_std(pfx + "attn_q.weight", TensorTransform::UnpermuteRope, false, false, false, false, unperm_heads);
            } else {
                make_std(pfx + "attn_q.weight");
            }
            float q_norm_scale = 1.0f;
            float k_norm_scale = 1.0f;
            if (profile.synthesize_qk_norm_weights(src.config, src.text_config, q_norm_scale, k_norm_scale)) {
                VirtualTensorPlan qnp;
                qnp.gguf_name = pfx + "attn_q_norm.weight";
                qnp.gguf_dims = {head_dim};
                qnp.ggml_type = kGgmlTypeF32;
                qnp.xform = TensorTransform::SyntheticF32;
                qnp.synthetic_f32.assign(head_dim, q_norm_scale);
                push_cur_plan(std::move(qnp));

                VirtualTensorPlan knp;
                knp.gguf_name = pfx + "attn_k_norm.weight";
                knp.gguf_dims = {head_dim};
                knp.ggml_type = kGgmlTypeF32;
                knp.xform = TensorTransform::SyntheticF32;
                knp.synthetic_f32.assign(head_dim, k_norm_scale);
                push_cur_plan(std::move(knp));
            }
        } else if (tail == "self_attn.k_proj.weight") {
            uint32_t unperm_heads = 0;
            if (profile.unpermute_rope_for_tail(tail, n_heads, n_kv_heads, unperm_heads)) {
                make_std(pfx + "attn_k.weight", TensorTransform::UnpermuteRope, false, false, false, false, unperm_heads);
            } else {
                make_std(pfx + "attn_k.weight");
            }
        } else if (tail == "self_attn.v_proj.weight") {
            make_std(pfx + "attn_v.weight");
        } else if (tail == "self_attn.o_proj.weight") {
            make_std(pfx + "attn_output.weight");
        } else if (tail == "self_attn.q_proj.bias") {
            make_std(pfx + "attn_q.bias", TensorTransform::None, true);
        } else if (tail == "self_attn.k_proj.bias") {
            make_std(pfx + "attn_k.bias", TensorTransform::None, true);
        } else if (tail == "self_attn.v_proj.bias") {
            make_std(pfx + "attn_v.bias", TensorTransform::None, true);
        } else if (tail == "self_attn.o_proj.bias") {
            make_std(pfx + "attn_output.bias", TensorTransform::None, true);
        } else if (tail == "self_attn.q_norm.weight") {
            make_std(pfx + "attn_q_norm.weight", qwen_norm_plus1 ? TensorTransform::NormPlusOne : TensorTransform::None, true);
        } else if (tail == "self_attn.k_norm.weight") {
            make_std(pfx + "attn_k_norm.weight", qwen_norm_plus1 ? TensorTransform::NormPlusOne : TensorTransform::None, true);
        } else if (tail == "mlp.gate_proj.weight") {
            make_std(pfx + "ffn_gate.weight");
        } else if (tail == "mlp.up_proj.weight") {
            make_std(pfx + "ffn_up.weight");
        } else if (tail == "mlp.down_proj.weight") {
            make_std(pfx + "ffn_down.weight");
        }
        // Linear attention (Gated Delta Net)
        else if (tail == "linear_attn.in_proj_qkv.weight") {
            make_std(pfx + "attn_qkv.weight", need_vhead_reorder ? TensorTransform::VHeadRowReorderTailV : TensorTransform::None);
        } else if (tail == "linear_attn.in_proj_z.weight") {
            make_std(pfx + "attn_gate.weight", need_vhead_reorder ? TensorTransform::VHeadRowReorderFull : TensorTransform::None);
        } else if (tail == "linear_attn.in_proj_a.weight") {
            VirtualTensorPlan p;
            p.gguf_name = pfx + "ssm_alpha.weight";
            p.gguf_dims = gguf_dims_for_bundle(b);
            p.ggml_type = choose_ggml_type(b, false, false, false, native_mlx);
            p.xform = need_vhead_reorder ? TensorTransform::VHeadRowReorderFull : TensorTransform::None;
            p.bundle = b;
            p.v_num_k_heads = lin_k_heads;
            p.v_num_v_heads = lin_v_heads;
            p.v_head_dim = 1;
            auto wdims = p.gguf_dims;
            auto wtype = p.ggml_type;
            push_plan(std::move(p));
            add_nvfp4_scale_if_needed(pfx + "ssm_alpha.weight", b, wtype, wdims);
        } else if (tail == "linear_attn.in_proj_b.weight") {
            VirtualTensorPlan p;
            p.gguf_name = pfx + "ssm_beta.weight";
            p.gguf_dims = gguf_dims_for_bundle(b);
            p.ggml_type = choose_ggml_type(b, false, false, false, native_mlx);
            p.xform = need_vhead_reorder ? TensorTransform::VHeadRowReorderFull : TensorTransform::None;
            p.bundle = b;
            p.v_num_k_heads = lin_k_heads;
            p.v_num_v_heads = lin_v_heads;
            p.v_head_dim = 1;
            auto wdims = p.gguf_dims;
            auto wtype = p.ggml_type;
            push_plan(std::move(p));
            add_nvfp4_scale_if_needed(pfx + "ssm_beta.weight", b, wtype, wdims);
        } else if (tail == "linear_attn.conv1d.weight") {
            make_std(pfx + "ssm_conv1d.weight",
                     need_vhead_reorder ? TensorTransform::VHeadRowReorderTailV : TensorTransform::SqueezeTo2D,
                     true, false, false, true);
        } else if (tail == "linear_attn.A_log") {
            VirtualTensorPlan p;
            p.gguf_name = pfx + "ssm_a";
            p.gguf_dims = gguf_dims_for_bundle(b);
            p.ggml_type = kGgmlTypeF32;
            p.xform = TensorTransform::NegExp;
            p.bundle = b;
            // Note: A_log reorder if needed happens via VHeadRowReorderFull? Wait: NegExp + reorder!
            // Handle A_log reorder directly in synthetic F32 if lin_k_heads != lin_v_heads
            if (need_vhead_reorder) {
                size_t n = static_cast<size_t>(b.weight.shape[0]);
                std::vector<float> vals = load_bundle_as_f32(b, 1, n);
                for (float& v : vals) v = -std::exp(v);
                std::vector<size_t> perm;
                build_vhead_perm(lin_k_heads, lin_v_heads, 1, perm);
                p.synthetic_f32.resize(n);
                for (size_t i = 0; i < n; ++i) p.synthetic_f32[i] = vals[perm[i]];
                p.xform = TensorTransform::SyntheticF32;
            }
            push_plan(std::move(p));
        } else if (tail == "linear_attn.dt_bias") {
            VirtualTensorPlan p;
            p.gguf_name = pfx + "ssm_dt.bias";
            p.gguf_dims = gguf_dims_for_bundle(b);
            p.ggml_type = kGgmlTypeF32;
            p.xform = TensorTransform::None;
            p.bundle = b;
            if (need_vhead_reorder) {
                size_t n = static_cast<size_t>(b.weight.shape[0]);
                std::vector<float> vals = load_bundle_as_f32(b, 1, n);
                std::vector<size_t> perm;
                build_vhead_perm(lin_k_heads, lin_v_heads, 1, perm);
                p.synthetic_f32.resize(n);
                for (size_t i = 0; i < n; ++i) p.synthetic_f32[i] = vals[perm[i]];
                p.xform = TensorTransform::SyntheticF32;
            }
            push_plan(std::move(p));
        } else if (tail == "linear_attn.norm.weight") {
            make_std(pfx + "ssm_norm.weight", TensorTransform::None, true);
        } else if (tail == "linear_attn.out_proj.weight") {
            make_std(pfx + "ssm_out.weight", need_vhead_reorder ? TensorTransform::VHeadColReorder : TensorTransform::None);
        }
        // Qwen4Exp Hyper-Connections, Indexer, PLE, MoE
        else if (tail == "attn_hyper_connection.hc_norm.weight") {
            make_std(pfx + "hc_attn_norm.weight", TensorTransform::NormPlusOne, true);
        } else if (tail == "attn_hyper_connection.input_mix_weight_down.weight" ||
                   tail == "mlp_hyper_connection.input_mix_weight_down.weight") {
            const bool is_attn_hc = (tail[0] == 'a');
            const std::string hc_mod = is_attn_hc ? "attn_hyper_connection" : "mlp_hyper_connection";
            const std::string inj_key = s.substr(0, s.size() - tail.size()) + hc_mod + ".block_inject_weight.weight";
            const auto inj_it = stripped_bundles.find(inj_key);
            bool use_dq = false;
            uint32_t merged_type = kGgmlTypeF32;
            if (inj_it != stripped_bundles.end() &&
                can_merge_hc_down_inject(b, *inj_it->second, use_dq, merged_type)) {
                auto dims_a = gguf_dims_for_bundle(b);
                auto dims_b = gguf_dims_for_bundle(*inj_it->second);
                VirtualTensorPlan mp;
                mp.gguf_name = pfx + (is_attn_hc ? "hc_attn_down_inject.weight" : "hc_ffn_down_inject.weight");
                mp.gguf_dims = {dims_a[0], dims_a[1] + dims_b[1]};
                mp.ggml_type = merged_type;
                mp.bundle = b;
                mp.bundle_b = *inj_it->second;
                mp.concat_rows_a = static_cast<size_t>(dims_a[1]);
                mp.concat_rows_b = static_cast<size_t>(dims_b[1]);
                if (use_dq) {
                    mp.pre_xform = TensorTransform::ConcatRows;
                    mp.xform = TensorTransform::QuantizeDense;
                } else {
                    mp.xform = TensorTransform::ConcatRows;
                }
                push_cur_plan(std::move(mp));
            } else {
                make_std(pfx + (is_attn_hc ? "hc_attn_down.weight" : "hc_ffn_down.weight"));
            }
        } else if (tail == "attn_hyper_connection.input_mix_weight_up.weight") {
            make_std(pfx + "hc_attn_up.weight");
        } else if (tail == "attn_hyper_connection.block_inject_weight.weight" ||
                   tail == "mlp_hyper_connection.block_inject_weight.weight") {
            const bool is_attn_hc = (tail[0] == 'a');
            const std::string hc_mod = is_attn_hc ? "attn_hyper_connection" : "mlp_hyper_connection";
            const std::string down_key = s.substr(0, s.size() - tail.size()) + hc_mod + ".input_mix_weight_down.weight";
            const auto down_it = stripped_bundles.find(down_key);
            bool use_dq = false;
            uint32_t merged_type = kGgmlTypeF32;
            if (down_it == stripped_bundles.end() ||
                !can_merge_hc_down_inject(*down_it->second, b, use_dq, merged_type)) {
                make_std(pfx + (is_attn_hc ? "hc_attn_inject.weight" : "hc_ffn_inject.weight"));
            }
        } else if (tail == "mlp_hyper_connection.hc_norm.weight") {
            make_std(pfx + "hc_ffn_norm.weight", TensorTransform::NormPlusOne, true);
        } else if (tail == "mlp_hyper_connection.input_mix_weight_up.weight") {
            make_std(pfx + "hc_ffn_up.weight");
        } else if (tail == "self_attn.indexer.index_qk_proj.weight") {
            size_t n_q = static_cast<size_t>(extra_meta.indexer_n_head) * extra_meta.indexer_head_dim;
            auto base_dims = gguf_dims_for_bundle(b);
            size_t total_rows = static_cast<size_t>(base_dims[1]);
            if (n_q > 0 && n_q < total_rows) {
                VirtualTensorPlan pq;
                pq.gguf_name = pfx + "indexer.q_proj.weight";
                pq.gguf_dims = {base_dims[0], n_q};
                pq.ggml_type = choose_ggml_type(b, false, false, false, native_mlx);
                pq.xform = TensorTransform::SplitRowRange;
                pq.split_row_begin = 0;
                pq.split_row_count = n_q;
                pq.bundle = b;
                auto qdims = pq.gguf_dims;
                auto qtype = pq.ggml_type;
                push_cur_plan(std::move(pq));
                add_cur_nvfp4_scale_if_needed(pfx + "indexer.q_proj.weight", b, qtype, qdims);

                VirtualTensorPlan pk;
                pk.gguf_name = pfx + "indexer.k_proj.weight";
                pk.gguf_dims = {base_dims[0], total_rows - n_q};
                pk.ggml_type = choose_ggml_type(b, false, false, false, native_mlx);
                pk.xform = TensorTransform::SplitRowRange;
                pk.split_row_begin = n_q;
                pk.split_row_count = total_rows - n_q;
                pk.bundle = b;
                auto kdims = pk.gguf_dims;
                auto ktype = pk.ggml_type;
                push_cur_plan(std::move(pk));
                add_cur_nvfp4_scale_if_needed(pfx + "indexer.k_proj.weight", b, ktype, kdims);
            }
        } else if (tail == "self_attn.indexer.q_layernorm.weight") {
            make_std(pfx + "indexer.q_norm.weight", TensorTransform::NormPlusOne, true);
        } else if (tail == "self_attn.indexer.k_layernorm.weight") {
            make_std(pfx + "indexer.k_norm.weight", TensorTransform::NormPlusOne, true);
        } else if (tail == "ple.key_proj.weight") {
            make_std(pfx + "ple_key.weight");
        } else if (tail == "ple.value_proj.weight") {
            make_std(pfx + "ple_value.weight");
        } else if (tail == "ple.norm_key.weight") {
            make_std(pfx + "ple_norm_key.weight", TensorTransform::NormPlusOne, true);
        } else if (tail == "ple.norm_query.weight") {
            make_std(pfx + "ple_norm_query.weight", TensorTransform::NormPlusOne, true);
        } else if (tail == "ple.norm_conv.weight") {
            make_std(pfx + "ple_norm_conv.weight", TensorTransform::NormPlusOne, true);
        } else if (tail == "ple.conv1d.weight") {
            make_std(pfx + "ple_conv1d.weight", TensorTransform::SqueezeTo2D, true, false, false, true);
        } else if (tail == "mlp.gate.weight") {
            make_std(pfx + "ffn_gate_inp.weight", TensorTransform::None, false, false, true);
        } else if (tail == "mlp.experts.gate_up_proj.weight" || tail == "mlp.experts.gate_up_proj" ||
                   tail == "mlp.experts.down_proj.weight" || tail == "mlp.experts.down_proj") {
            const bool is_down_proj =
                (tail == "mlp.experts.down_proj.weight" || tail == "mlp.experts.down_proj");
            const std::string exps_name = pfx + (is_down_proj ? "ffn_down_exps.weight" : "ffn_gate_up_exps.weight");
            uint32_t moe_qtype = 0;
            size_t moe_blck = 0;
            const std::vector<uint64_t> exps_dims = gguf_dims_for_bundle(b);
            const bool src_quantizable =
                (b.quant_type == "nvfp4" || b.quant_type == "mxfp8") ||
                (b.quant_type.empty() &&
                 (b.weight.dtype == "BF16" || b.weight.dtype == "F16" || b.weight.dtype == "F32"));

            if (is_mtp_layer && b.quant_type.empty() && b.weight.dtype == "BF16" &&
                !b.weight.shape.empty() && (b.weight.shape.back() % 32 == 0)) {
                VirtualTensorPlan qp;
                qp.gguf_name = exps_name;
                qp.gguf_dims = exps_dims;
                qp.ggml_type = kGgmlTypeQ4_0;
                qp.xform = TensorTransform::QuantizeBF16ToQ4_0;
                qp.bundle = b;
                push_cur_plan(std::move(qp));
            } else if (native_mlx && !is_mtp_layer && src_quantizable &&
                       resolve_moe_quant_type(moe_quant, is_down_proj, moe_qtype, moe_blck) &&
                       !exps_dims.empty() && (exps_dims[0] % moe_blck == 0)) {
                VirtualTensorPlan qp;
                qp.gguf_name = exps_name;
                qp.gguf_dims = exps_dims;
                qp.ggml_type = moe_qtype;
                qp.xform = TensorTransform::QuantizeMoeExperts;
                qp.bundle = b;
                push_cur_plan(std::move(qp));
            } else {
                make_std(exps_name);
            }
        } else if (tail == "mlp.shared_expert.gate_proj.weight") {
            make_std(pfx + "ffn_gate_shexp.weight");
        } else if (tail == "mlp.shared_expert.up_proj.weight") {
            make_std(pfx + "ffn_up_shexp.weight");
        } else if (tail == "mlp.shared_expert.down_proj.weight") {
            make_std(pfx + "ffn_down_shexp.weight");
        } else if (tail == "mlp.shared_expert_gate.weight") {
            make_std(pfx + "ffn_gate_inp_shexp.weight", TensorTransform::None, true, false, true, true);
        }
    }

    if (dsv41_layout) {
        static constexpr std::array<const char*, 3> kDsv41Projs = {
            "ffn_gate_exps.weight",
            "ffn_down_exps.weight",
            "ffn_up_exps.weight",
        };
        append_mxfp4_expert_plans(plans, dsv41_experts, kDsv41Projs, 1, n_layers, native_mlx, moe_quant);
    }
    if (!stacked_exp_projs.empty()) {
        append_mxfp4_expert_plans_dynamic(plans, custom_experts, stacked_exp_projs, n_layers, native_mlx, moe_quant);
    }

    return plans;
}

std::vector<VirtualTensorPlan> populate_dspark_kv_and_plans(
    KvWriter& gw,
    const LoadedSourceModel& src,
    const std::string& dense_quant = "none",
    const std::string& moe_quant = "none") {
    const std::string arch = "dflash";
    const uint32_t n_stage = static_cast<uint32_t>(get_hparam_int(src, {"num_nextn_predict_layers"}, 0));
    const uint32_t vocab_size = static_cast<uint32_t>(get_hparam_int(src, {"vocab_size"}, 0));
    const uint32_t n_embd = static_cast<uint32_t>(get_hparam_int(src, {"hidden_size"}, 0));
    const uint32_t exp_ff = static_cast<uint32_t>(get_hparam_int(src, {"moe_intermediate_size"}, 2304));
    const uint32_t n_heads = static_cast<uint32_t>(get_hparam_int(src, {"num_attention_heads"}, 64));
    const uint32_t head_dim = static_cast<uint32_t>(get_hparam_int(src, {"head_dim"}, 512));
    const uint32_t qk_rope = static_cast<uint32_t>(get_hparam_int(src, {"qk_rope_head_dim"}, 64));
    const uint32_t q_lora_rank = static_cast<uint32_t>(get_hparam_int(src, {"q_lora_rank"}, 1280));
    const uint32_t ctx_len = static_cast<uint32_t>(get_hparam_int(src, {"max_position_embeddings", "n_ctx"}, 4096));
    double rope_theta = get_hparam_double(src, {"rope_theta"}, 10000.0);
    const JsonValue& rope_params = src.text_config.at_or_null("rope_parameters");
    if (rope_params.is_object() && rope_params.contains("rope_theta")) {
        rope_theta = rope_params.at_or_null("rope_theta").as_double(rope_theta);
    }
    const float rms_eps = static_cast<float>(get_hparam_double(src, {"rms_norm_eps"}, 1e-6));
    const uint32_t swa_win = static_cast<uint32_t>(get_hparam_int(src, {"sliding_window"}, 128));
    const uint32_t n_exp = static_cast<uint32_t>(get_hparam_int(src, {"dspark_n_routed_experts", "n_routed_experts", "num_experts"}, 128));
    const uint32_t n_exp_used = static_cast<uint32_t>(get_hparam_int(src, {"dspark_num_experts_per_tok", "num_experts_per_tok"}, 3));
    const uint32_t n_shexp = static_cast<uint32_t>(get_hparam_int(src, {"n_shared_experts"}, 1));
    const float routed_scale = static_cast<float>(get_hparam_double(src, {"routed_scaling_factor"}, 1.0));
    const bool norm_topk = get_hparam_bool(src, {"norm_topk_prob"}, true);
    const float swiglu_lim = static_cast<float>(get_hparam_double(src, {"swiglu_limit"}, 0.0));
    const uint32_t o_groups = static_cast<uint32_t>(get_hparam_int(src, {"o_groups"}, 1));
    const uint32_t o_lora_rank = static_cast<uint32_t>(get_hparam_int(src, {"o_lora_rank"}, 1024));
    const uint32_t hc_mult = static_cast<uint32_t>(get_hparam_int(src, {"hc_mult"}, 4));
    const uint32_t hc_sink = static_cast<uint32_t>(get_hparam_int(src, {"hc_sinkhorn_iters"}, 20));
    const float hc_eps = static_cast<float>(get_hparam_double(src, {"hc_eps"}, 1e-6));
    const uint32_t block_size = static_cast<uint32_t>(get_hparam_int(src, {"dspark_block_size"}, 5));
    const uint32_t mask_id = static_cast<uint32_t>(get_hparam_int(src, {"dspark_noise_token_id"}, 128799));
    const std::vector<int32_t> target_layers = get_hparam_i32_array(src, "dspark_target_layer_ids");

    if (n_stage == 0 || target_layers.empty()) {
        throw std::runtime_error("DeepSeek-V4.1 DSpark metadata incomplete in SafeTensors config");
    }

    size_t fp8_block_r = 32;
    size_t fp8_block_c = 32;
    read_fp8_block_size(src, fp8_block_r, fp8_block_c);

    gw.add_kv_string("general.architecture", arch);
    gw.add_kv_string("general.type", "model");
    gw.add_kv_string("general.name", src.display_name + "-dspark");

    gw.add_kv_u32(arch + ".vocab_size", vocab_size);
    gw.add_kv_u32(arch + ".block_count", n_stage);
    gw.add_kv_u32(arch + ".context_length", ctx_len);
    gw.add_kv_u32(arch + ".embedding_length", n_embd);
    gw.add_kv_u32(arch + ".feed_forward_length", exp_ff);
    gw.add_kv_u32(arch + ".attention.head_count", n_heads);
    gw.add_kv_u32(arch + ".attention.head_count_kv", 1u);
    gw.add_kv_u32(arch + ".attention.key_length", head_dim);
    gw.add_kv_u32(arch + ".attention.value_length", head_dim);
    gw.add_kv_u32(arch + ".rope.dimension_count", qk_rope);
    gw.add_kv_f32(arch + ".rope.freq_base", static_cast<float>(rope_theta));
    gw.add_kv_f32(arch + ".attention.layer_norm_rms_epsilon", rms_eps);
    gw.add_kv_u32(arch + ".attention.q_lora_rank", q_lora_rank);
    gw.add_kv_u32(arch + ".attention.sliding_window", swa_win);
    gw.add_kv_u32(arch + ".expert_count", n_exp);
    gw.add_kv_u32(arch + ".expert_used_count", n_exp_used);
    gw.add_kv_u32(arch + ".expert_feed_forward_length", exp_ff);
    gw.add_kv_u32(arch + ".expert_shared_count", n_shexp);
    gw.add_kv_f32(arch + ".expert_weights_scale", routed_scale);
    gw.add_kv_bool(arch + ".expert_weights_norm", norm_topk);
    gw.add_kv_u32(arch + ".expert_gating_func", 4u); // LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS
    gw.add_kv_array_f32(arch + ".swiglu_clamp_exp", std::vector<float>(n_stage, swiglu_lim));
    gw.add_kv_array_f32(arch + ".swiglu_clamp_shexp", std::vector<float>(n_stage, swiglu_lim));
    gw.add_kv_u32(arch + ".attention.output_group_count", o_groups);
    gw.add_kv_u32(arch + ".attention.output_lora_rank", o_lora_rank);
    gw.add_kv_array_u32(arch + ".attention.compress_ratios", std::vector<uint32_t>(n_stage, 0u));
    gw.add_kv_u32(arch + ".hyper_connection.count", hc_mult);
    gw.add_kv_u32(arch + ".hyper_connection.sinkhorn_iterations", hc_sink);
    gw.add_kv_f32(arch + ".hyper_connection.epsilon", hc_eps);
    gw.add_kv_bool(arch + ".hyper_connection.single_pass", true);
    gw.add_kv_u32(arch + ".block_size", block_size);
    gw.add_kv_array_i32(arch + ".target_layers", target_layers);
    gw.add_kv_bool(arch + ".sample_from_anchor", true);
    gw.add_kv_bool(arch + ".has_confidence_head", true);

    write_tokenizer_kv(gw, src, get_model_convert_profile(arch), vocab_size, nullptr);
    gw.add_kv_u32("tokenizer.ggml.mask_token_id", mask_id);

    std::vector<VirtualTensorPlan> plans;
    std::vector<std::array<std::vector<std::pair<uint32_t, StQuantBundle>>, 3>> dspark_experts(n_stage);

    for (const auto& [raw_name, b] : src.bundles) {
        bool skipped = false;
        std::string s = strip_model_prefixes(raw_name, skipped);
        if (skipped || !starts_with(s, "mtp.")) continue;

        std::string rest;
        int stage = extract_dspark_stage_index(s, rest);
        if (stage < 0 || static_cast<uint32_t>(stage) >= n_stage) continue;

        auto emit_std = [&](const std::string& gname,
                            TensorTransform xf,
                            bool is_norm,
                            bool is_embd,
                            bool is_gate,
                            bool squeeze1d) {
            VirtualTensorPlan p;
            p.gguf_name = gname;
            p.gguf_dims = gguf_dims_for_bundle(b, squeeze1d);
            if (xf == TensorTransform::None && b.quant_type == "fp8_block32") {
                xf = TensorTransform::DequantFP8Block32;
            }
            p.ggml_type = choose_ggml_type(b, is_norm, is_embd, is_gate, true, 1);
            p.xform = xf;
            p.bundle = b;
            p.fp8_block_r = fp8_block_r;
            p.fp8_block_c = fp8_block_c;

            uint32_t dense_qtype = 0;
            size_t dense_blck = 0;
            const bool xf_ok = (xf == TensorTransform::None || xf == TensorTransform::DequantFP8Block32);
            const bool src_quantizable =
                (b.quant_type == "mxfp8" || b.quant_type == "nvfp4" || b.quant_type == "fp8_block32") ||
                (b.quant_type.empty() &&
                 (b.weight.dtype == "BF16" || b.weight.dtype == "F16" || b.weight.dtype == "F32"));
            if (!is_norm && !is_embd && !is_gate && xf_ok && src_quantizable &&
                p.gguf_dims.size() == 2 && p.gguf_dims[0] >= 256 && p.gguf_dims[1] >= 64 &&
                resolve_dense_quant_type(dense_quant, dense_qtype, dense_blck) &&
                (p.gguf_dims[0] % dense_blck == 0)) {
                p.pre_xform = xf;
                p.xform = TensorTransform::QuantizeDense;
                p.ggml_type = dense_qtype;
            }
            push_plan_with_bytes(plans, std::move(p));
        };

        if (rest == "main_proj.weight") {
            emit_std("fc.weight", TensorTransform::None, false, false, false, false);
        } else if (rest == "main_norm.weight") {
            emit_std("enc.output_norm.weight", TensorTransform::None, true, false, false, false);
        } else if (rest == "norm.weight") {
            emit_std("output_norm.weight", TensorTransform::None, true, false, false, false);
        } else if (rest == "markov_head.embed.weight") {
            emit_std("markov_w1.weight", TensorTransform::None, false, true, false, false);
        } else if (rest == "markov_head.head.weight") {
            emit_std("markov_w2.weight", TensorTransform::None, false, false, false, false);
        } else if (rest == "confidence_head.proj.weight") {
            emit_std("conf_proj.weight", TensorTransform::None, true, false, false, false);
        } else if (collect_dsv41_expert_bundle(rest, stage, b, dspark_experts)) {
            continue;
        } else if (rest == "ffn.gate.bias_vl") {
            continue;
        } else {
            emit_custom_layer_tail(get_model_convert_profile("deepseek41"),
                                   rest,
                                   "blk." + std::to_string(stage) + ".",
                                   emit_std);
        }
    }

    static constexpr std::array<const char*, 3> kDsparkProjs = {
        "ffn_gate_exps.weight",
        "ffn_down_exps.weight",
        "ffn_up_exps.weight",
    };
    append_mxfp4_expert_plans(plans, dspark_experts, kDsparkProjs, 1, dspark_experts.size(), true, moe_quant);
    return plans;
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
void write_tokenizer_kv_from_target_llama_model(KvWriter& gw, const llama_model* target_model) {
    const llama_vocab* tv = llama_model_get_vocab(target_model);
    if (!tv) {
        throw std::runtime_error("Target llama_model has no vocab for DFlash draft tokenizer");
    }
    const int32_t n_tok = llama_vocab_n_tokens(tv);
    if (n_tok <= 0) {
        throw std::runtime_error("Target llama_model vocab is empty");
    }

    char meta_buf[128] = {};
    std::string tok_model;
    if (llama_model_meta_val_str(target_model, "tokenizer.ggml.model", meta_buf, sizeof(meta_buf)) >= 0) {
        tok_model = meta_buf;
    } else {
        switch (llama_vocab_type(tv)) {
            case LLAMA_VOCAB_TYPE_BPE:    tok_model = "gpt2"; break;
            case LLAMA_VOCAB_TYPE_WPM:    tok_model = "bert"; break;
            case LLAMA_VOCAB_TYPE_UGM:    tok_model = "t5"; break;
            case LLAMA_VOCAB_TYPE_RWKV:   tok_model = "rwkv"; break;
            case LLAMA_VOCAB_TYPE_PLAMO2: tok_model = "plamo2"; break;
            default:                      tok_model = "llama"; break;
        }
    }
    gw.add_kv_string("tokenizer.ggml.model", tok_model);
    if (llama_model_meta_val_str(target_model, "tokenizer.ggml.pre", meta_buf, sizeof(meta_buf)) >= 0 &&
        meta_buf[0] != '\0') {
        gw.add_kv_string("tokenizer.ggml.pre", meta_buf);
    }

    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> token_types;
    tokens.reserve(static_cast<size_t>(n_tok));
    scores.reserve(static_cast<size_t>(n_tok));
    token_types.reserve(static_cast<size_t>(n_tok));
    for (int32_t id = 0; id < n_tok; ++id) {
        const char* txt = llama_vocab_get_text(tv, id);
        tokens.emplace_back(txt ? txt : "");
        scores.push_back(llama_vocab_get_score(tv, id));
        const enum llama_token_attr attr = llama_vocab_get_attr(tv, id);
        int32_t tt = 1; // NORMAL
        if (attr & LLAMA_TOKEN_ATTR_CONTROL) tt = 3;
        else if (attr & LLAMA_TOKEN_ATTR_USER_DEFINED) tt = 4;
        else if (attr & LLAMA_TOKEN_ATTR_UNUSED) tt = 5;
        else if (attr & LLAMA_TOKEN_ATTR_BYTE) tt = 6;
        else if (attr & LLAMA_TOKEN_ATTR_UNKNOWN) tt = 2;
        token_types.push_back(tt);
    }
    gw.add_kv_array_str("tokenizer.ggml.tokens", tokens);
    gw.add_kv_array_f32("tokenizer.ggml.scores", scores);
    gw.add_kv_array_i32("tokenizer.ggml.token_type", token_types);
    if (tok_model == "gpt2" || tok_model == "gemma4" || tok_model == "hybriddna" || tok_model == "whitespace") {
        gw.add_kv_array_str("tokenizer.ggml.merges", {});
    }

    if (llama_vocab_bos(tv) != LLAMA_TOKEN_NULL) {
        gw.add_kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(llama_vocab_bos(tv)));
    }
    if (llama_vocab_eos(tv) != LLAMA_TOKEN_NULL) {
        gw.add_kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(llama_vocab_eos(tv)));
    }
    if (llama_vocab_eot(tv) != LLAMA_TOKEN_NULL) {
        gw.add_kv_u32("tokenizer.ggml.eot_token_id", static_cast<uint32_t>(llama_vocab_eot(tv)));
    }
    if (llama_vocab_pad(tv) != LLAMA_TOKEN_NULL) {
        gw.add_kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(llama_vocab_pad(tv)));
    }
    gw.add_kv_bool("tokenizer.ggml.add_bos_token", llama_vocab_get_add_bos(tv));
    gw.add_kv_bool("tokenizer.ggml.add_eos_token", llama_vocab_get_add_eos(tv));
}

std::vector<VirtualTensorPlan> populate_dflash_kv_and_plans(
    KvWriter& gw,
    const LoadedSourceModel& src,
    const std::string& target_path_or_manifest,
    const llama_model* target_model,
    const std::string& dense_quant = "none") {
    const std::string arch = "dflash";
    const JsonValue& dcfg = src.text_config.contains("dflash_config")
        ? src.text_config.at_or_null("dflash_config")
        : src.config.at_or_null("dflash_config");

    auto get_dflash_int = [&](std::initializer_list<const char*> keys, int64_t def) -> int64_t {
        if (dcfg.is_object()) {
            for (const char* k : keys) {
                if (dcfg.contains(k) && !dcfg.at_or_null(k).is_null()) {
                    return dcfg.at_or_null(k).as_int(def);
                }
            }
        }
        return get_hparam_int(src, keys, def);
    };
    auto has_dflash_key = [&](const char* key) -> bool {
        if (dcfg.is_object() && dcfg.contains(key) && !dcfg.at_or_null(key).is_null()) return true;
        if (src.text_config.is_object() && src.text_config.contains(key) && !src.text_config.at_or_null(key).is_null()) return true;
        if (src.config.is_object() && src.config.contains(key) && !src.config.at_or_null(key).is_null()) return true;
        return false;
    };
    auto get_dflash_double = [&](std::initializer_list<const char*> keys, double def) -> double {
        if (dcfg.is_object()) {
            for (const char* k : keys) {
                if (dcfg.contains(k) && !dcfg.at_or_null(k).is_null()) {
                    return dcfg.at_or_null(k).as_double(def);
                }
            }
        }
        return get_hparam_double(src, keys, def);
    };
    auto get_dflash_bool = [&](std::initializer_list<const char*> keys, bool def) -> bool {
        if (dcfg.is_object()) {
            for (const char* k : keys) {
                if (dcfg.contains(k) && !dcfg.at_or_null(k).is_null()) {
                    return dcfg.at_or_null(k).as_bool(def);
                }
            }
        }
        return get_hparam_bool(src, keys, def);
    };
    auto get_dflash_string = [&](std::initializer_list<const char*> keys, const std::string& def) -> std::string {
        if (dcfg.is_object()) {
            for (const char* k : keys) {
                if (dcfg.contains(k) && dcfg.at_or_null(k).is_string()) {
                    return dcfg.at_or_null(k).as_string();
                }
            }
        }
        for (const char* k : keys) {
            if (src.text_config.is_object() && src.text_config.contains(k) && src.text_config.at_or_null(k).is_string()) {
                return src.text_config.at_or_null(k).as_string();
            }
            if (src.config.is_object() && src.config.contains(k) && src.config.at_or_null(k).is_string()) {
                return src.config.at_or_null(k).as_string();
            }
        }
        return def;
    };

    const llama_vocab* target_vocab = target_model ? llama_model_get_vocab(target_model) : nullptr;
    uint32_t vocab_size = static_cast<uint32_t>(get_hparam_int(src, {"vocab_size"}, 0));
    if (vocab_size == 0 && target_vocab) {
        vocab_size = static_cast<uint32_t>(std::max<int32_t>(0, llama_vocab_n_tokens(target_vocab)));
    }
    const uint32_t n_layers = static_cast<uint32_t>(get_hparam_int(src, {"num_hidden_layers", "n_layer"}, 0));
    uint32_t n_embd = static_cast<uint32_t>(get_hparam_int(src, {"hidden_size", "n_embd"}, 0));
    if (n_embd == 0 && target_model) {
        n_embd = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_embd(target_model)));
    }
    const uint32_t n_ff = static_cast<uint32_t>(get_hparam_int(src, {"intermediate_size", "n_ff"}, 0));
    const uint32_t n_heads = static_cast<uint32_t>(get_hparam_int(src, {"num_attention_heads", "n_head"}, 0));
    const uint32_t n_kv_heads = static_cast<uint32_t>(get_hparam_int(src, {"num_key_value_heads", "n_head_kv"}, n_heads));
    const uint32_t head_dim = static_cast<uint32_t>(
        get_hparam_int(src, {"head_dim"}, (n_heads > 0 && n_embd > 0) ? (n_embd / n_heads) : 128));
    uint32_t ctx_len = static_cast<uint32_t>(get_hparam_int(src, {"max_position_embeddings", "n_ctx"}, 0));
    if (ctx_len == 0) {
        ctx_len = (target_model && llama_model_n_ctx_train(target_model) > 0)
            ? static_cast<uint32_t>(llama_model_n_ctx_train(target_model))
            : 131072u;
    }

    double rope_theta = get_hparam_double(src, {"rope_theta"}, 10000.0);
    const JsonValue& rope_params = src.text_config.contains("rope_parameters")
        ? src.text_config.at_or_null("rope_parameters")
        : src.config.at_or_null("rope_parameters");
    if (rope_params.is_object() && rope_params.contains("rope_theta")) {
        rope_theta = rope_params.at_or_null("rope_theta").as_double(rope_theta);
    }
    const float rms_eps = static_cast<float>(get_hparam_double(src, {"rms_norm_eps"}, 1e-6));
    const uint32_t block_size = static_cast<uint32_t>(std::max<int64_t>(2, get_dflash_int({"block_size"}, 16)));

    std::vector<int32_t> raw_target_layers;
    if (dcfg.is_object() && dcfg.at_or_null("target_layer_ids").is_array()) {
        for (const auto& v : dcfg.at_or_null("target_layer_ids").as_array()) {
            raw_target_layers.push_back(static_cast<int32_t>(v.as_int(0)));
        }
    } else {
        raw_target_layers = get_hparam_i32_array(src, "target_layer_ids");
    }
    if (n_layers == 0 || n_embd == 0 || n_heads == 0 || raw_target_layers.empty()) {
        throw std::runtime_error("DFlash SafeTensors config is missing required hyperparameters (layers/hidden_size/heads/target_layer_ids)");
    }

    // HF config target_layer_ids refer to recorded layer outputs; llama.cpp extracts the input of layer (id + 1).
    std::vector<int32_t> extract_layers;
    extract_layers.reserve(raw_target_layers.size());
    for (int32_t id : raw_target_layers) {
        extract_layers.push_back(id + 1);
    }

    size_t fp8_block_r = 32;
    size_t fp8_block_c = 32;
    read_fp8_block_size(src, fp8_block_r, fp8_block_c);

    gw.add_kv_string("general.architecture", arch);
    gw.add_kv_string("general.type", "model");
    gw.add_kv_string("general.name", src.display_name);

    gw.add_kv_u32(arch + ".vocab_size", vocab_size);
    gw.add_kv_u32(arch + ".block_count", n_layers);
    gw.add_kv_u32(arch + ".context_length", ctx_len);
    gw.add_kv_u32(arch + ".embedding_length", n_embd);
    gw.add_kv_u32(arch + ".feed_forward_length", n_ff);
    gw.add_kv_u32(arch + ".attention.head_count", n_heads);
    gw.add_kv_u32(arch + ".attention.head_count_kv", n_kv_heads);
    gw.add_kv_u32(arch + ".attention.key_length", head_dim);
    gw.add_kv_u32(arch + ".attention.value_length", head_dim);
    gw.add_kv_f32(arch + ".rope.freq_base", static_cast<float>(rope_theta));
    gw.add_kv_f32(arch + ".attention.layer_norm_rms_epsilon", rms_eps);
    gw.add_kv_u32(arch + ".block_size", block_size);
    gw.add_kv_array_i32(arch + ".target_layers", extract_layers);

    double partial_rot = -1.0;
    if (rope_params.is_object() && rope_params.contains("partial_rotary_factor")) {
        partial_rot = rope_params.at_or_null("partial_rotary_factor").as_double(-1.0);
    } else if (has_dflash_key("partial_rotary_factor")) {
        partial_rot = get_dflash_double({"partial_rotary_factor"}, -1.0);
    }
    if (partial_rot > 0.0) {
        gw.add_kv_u32(arch + ".rope.dimension_count",
                      static_cast<uint32_t>(std::round(static_cast<double>(head_dim) * partial_rot)));
    }

    const std::string hidden_act = ascii_lower(get_dflash_string({"hidden_act", "hidden_activation"}, "silu"));
    if (!hidden_act.empty() && hidden_act != "silu") {
        gw.add_kv_string(arch + ".hidden_act", hidden_act);
    }

    if (has_dflash_key("attention_value_scale")) {
        gw.add_kv_f32(arch + ".attention.value_scale",
                      static_cast<float>(get_dflash_double({"attention_value_scale"}, 1.0)));
    }
    if (has_dflash_key("output_multiplier")) {
        gw.add_kv_f32(arch + ".logit_scale",
                      static_cast<float>(get_dflash_double({"output_multiplier"}, 1.0)));
    }
    if (has_dflash_key("final_logit_softcapping")) {
        const float softcap = static_cast<float>(get_dflash_double({"final_logit_softcapping"}, 0.0));
        if (softcap > 0.0f) {
            gw.add_kv_f32(arch + ".final_logit_softcapping", softcap);
        }
    }
    if (has_dflash_key("input_embedding_scale")) {
        gw.add_kv_f32(arch + ".embedding_scale",
                      static_cast<float>(get_dflash_double({"input_embedding_scale"}, 1.0)));
    } else if (target_model) {
        char tarch[64] = {};
        if (llama_model_meta_val_str(target_model, "general.architecture", tarch, sizeof(tarch)) >= 0) {
            const std::string ta = ascii_lower(tarch);
            if (starts_with(ta, "gemma")) {
                gw.add_kv_f32(arch + ".embedding_scale", std::sqrt(static_cast<float>(n_embd)));
            }
        }
    }

    if (has_dflash_key("conv_kernel_size")) {
        gw.add_kv_u32(arch + ".conv_kernel_size", static_cast<uint32_t>(get_dflash_int({"conv_kernel_size"}, 0)));
        gw.add_kv_u32(arch + ".conv_group_size", static_cast<uint32_t>(get_dflash_int({"conv_group_size"}, 0)));
        gw.add_kv_u32(arch + ".selector_rank", static_cast<uint32_t>(get_dflash_int({"selector_rank"}, 0)));
        gw.add_kv_u32(arch + ".selector_top_k", static_cast<uint32_t>(get_dflash_int({"selector_top_k"}, 0)));
        const std::string softcap_mode = get_dflash_string({"selector_softcap_mode"}, "before_correction");
        if (softcap_mode == "after_correction" || get_dflash_bool({"selector_softcap_after_correction"}, false)) {
            gw.add_kv_bool(arch + ".selector_softcap_after_correction", true);
        }
    }

    const int64_t swa_window = get_dflash_int({"swa_window_size", "sliding_window"}, 0);
    const bool has_use_swa = has_dflash_key("use_swa") || has_dflash_key("use_sliding_window");
    const bool use_swa_flag = get_dflash_bool({"use_swa", "use_sliding_window"}, false);
    const JsonValue& layer_types = src.text_config.contains("layer_types")
        ? src.text_config.at_or_null("layer_types")
        : src.config.at_or_null("layer_types");
    bool has_sliding_layer = false;
    if (layer_types.is_array()) {
        for (const auto& t : layer_types.as_array()) {
            if (t.as_string() == "sliding_attention") {
                has_sliding_layer = true;
                break;
            }
        }
    }
    if (swa_window > 0 && (use_swa_flag || (!has_use_swa && has_sliding_layer))) {
        gw.add_kv_u32(arch + ".attention.sliding_window", static_cast<uint32_t>(swa_window));
        std::vector<uint8_t> swa_pattern;
        if (dcfg.is_object() && dcfg.at_or_null("use_swa").as_bool(false)) {
            swa_pattern.assign(n_layers, 1u);
        } else if (layer_types.is_array() && !layer_types.as_array().empty()) {
            swa_pattern.reserve(layer_types.as_array().size());
            for (const auto& t : layer_types.as_array()) {
                swa_pattern.push_back(t.as_string() == "sliding_attention" ? 1u : 0u);
            }
        } else {
            swa_pattern.assign(n_layers, 1u);
        }
        gw.add_kv_array_bool(arch + ".attention.sliding_window_pattern", swa_pattern);
    }

    if (has_dflash_key("is_causal") || has_dflash_key("causal")) {
        gw.add_kv_bool(arch + ".attention.causal", get_dflash_bool({"is_causal", "causal"}, false));
    }

    if (target_model) {
        char mrope_buf[64] = {};
        if (llama_model_meta_val_str(target_model, "qwen35.rope.dimension_sections", mrope_buf, sizeof(mrope_buf)) >= 0 ||
            llama_model_meta_val_str(target_model, "qwen35moe.rope.dimension_sections", mrope_buf, sizeof(mrope_buf)) >= 0 ||
            llama_model_meta_val_str(target_model, "qwen2vl.rope.dimension_sections", mrope_buf, sizeof(mrope_buf)) >= 0) {
            gw.add_kv_array_i32(arch + ".rope.dimension_sections",
                                {static_cast<int32_t>(head_dim / 2), 0, 0, 0});
        }
    }

    if (src.has_tokenizer_json || src.has_tekken_json) {
        write_tokenizer_kv(gw, src, get_model_convert_profile(arch), vocab_size, nullptr);
    } else if (target_model) {
        write_tokenizer_kv_from_target_llama_model(gw, target_model);
    } else if (!target_path_or_manifest.empty()) {
        LoadedSourceModel tsrc = load_source_model(target_path_or_manifest, true);
        const std::string tarch = resolve_convert_arch_name(tsrc.config, tsrc.text_config);
        write_tokenizer_kv(gw, tsrc, get_model_convert_profile(tarch), vocab_size, nullptr);
    } else {
        throw std::runtime_error("DFlash SafeTensors draft has no tokenizer and no target model was provided");
    }

    const int64_t mask_id = get_dflash_int({"mask_token_id"}, -1);
    if (mask_id >= 0) {
        gw.add_kv_u32("tokenizer.ggml.mask_token_id", static_cast<uint32_t>(mask_id));
    }

    const bool rope_is_neox = get_dflash_bool({"rope_is_neox_style"}, true);
    const bool has_embed_tokens_flag = get_dflash_bool({"has_embed_tokens"}, true);

    bool has_pre_ffn_norm = false;
    for (const auto& [raw_name, _] : src.bundles) {
        if (raw_name.find("pre_feedforward_layernorm.weight") != std::string::npos) {
            has_pre_ffn_norm = true;
            break;
        }
    }

    std::vector<VirtualTensorPlan> plans;
    for (const auto& [raw_name, orig_bundle] : src.bundles) {
        bool skipped = false;
        std::string s = strip_model_prefixes(raw_name, skipped);
        if (skipped) continue;

        StQuantBundle b = orig_bundle;

        auto emit_plan = [&](const std::string& gname,
                             TensorTransform xf,
                             bool is_norm,
                             bool is_embd,
                             bool force_i64,
                             uint32_t rope_heads) {
            VirtualTensorPlan p;
            p.gguf_name = gname;
            p.gguf_dims = gguf_dims_for_bundle(b, false);
            if (xf == TensorTransform::None && b.quant_type == "fp8_block32") {
                xf = TensorTransform::DequantFP8Block32;
            }
            if (force_i64) {
                p.ggml_type = kGgmlTypeI64;
            } else {
                p.ggml_type = choose_ggml_type(b, is_norm, is_embd, false, true, 1);
            }
            p.xform = xf;
            p.bundle = b;
            p.fp8_block_r = fp8_block_r;
            p.fp8_block_c = fp8_block_c;
            p.reorder_n_heads = rope_heads;

            uint32_t dense_qtype = 0;
            size_t dense_blck = 0;
            const bool xf_ok =
                (xf == TensorTransform::None ||
                 xf == TensorTransform::DequantFP8Block32 ||
                 xf == TensorTransform::PermuteRope);
            const bool src_quantizable =
                (b.quant_type == "mxfp8" || b.quant_type == "nvfp4" || b.quant_type == "fp8_block32") ||
                (b.quant_type.empty() &&
                 (b.weight.dtype == "BF16" || b.weight.dtype == "F16" || b.weight.dtype == "F32"));
            const bool keep_native_dflash2_precision =
                (gname == "selector_hidden.weight" ||
                 gname == "selector_predecessor.weight" ||
                 gname == "selector_successor.weight" ||
                 ends_with(gname, ".attn_conv_proj.weight") ||
                 ends_with(gname, ".ffn_conv_proj.weight"));
            const bool sensitive = is_precision_sensitive_dense_tensor(gname, is_embd);
            const bool is_4bit_dense = (dense_quant == "q4_0" || dense_quant == "q4_k");
            const std::string& eff_dq = (sensitive && is_4bit_dense) ? std::string("q8_0") : dense_quant;
            if (!keep_native_dflash2_precision && !force_i64 && !is_norm && xf_ok && src_quantizable &&
                p.gguf_dims.size() == 2 && p.gguf_dims[0] >= 256 && p.gguf_dims[1] >= 64 &&
                resolve_dense_quant_type(eff_dq, dense_qtype, dense_blck) &&
                (p.gguf_dims[0] % dense_blck == 0)) {
                p.pre_xform = xf;
                p.xform = TensorTransform::QuantizeDense;
                p.ggml_type = dense_qtype;
            }
            push_plan_with_bytes(plans, std::move(p));
        };

        auto slice_vocab_rows_if_padded = [&]() {
            if (vocab_size > 0 && b.quant_type.empty() &&
                b.weight.shape.size() == 2 &&
                static_cast<uint64_t>(b.weight.shape[0]) > static_cast<uint64_t>(vocab_size)) {
                size_t elem_bytes = 2;
                if (b.weight.dtype == "F32" || b.weight.dtype == "I32") elem_bytes = 4;
                else if (b.weight.dtype == "I64") elem_bytes = 8;
                const uint64_t keep_bytes =
                    static_cast<uint64_t>(vocab_size) * static_cast<uint64_t>(b.weight.shape[1]) * elem_bytes;
                b.weight.shape[0] = static_cast<int64_t>(vocab_size);
                b.weight.offset_end = b.weight.offset_begin + keep_bytes;
            }
        };

        // Global DFlash / DFlash2 tensors
        if (s == "fc.weight" || s == "encoder.fc.weight") {
            emit_plan("fc.weight", TensorTransform::None, false, false, false, 0);
            continue;
        }
        if (s == "fc_norm.weight" || s == "encoder.fc_norm.weight") {
            emit_plan("fc_norm.weight", TensorTransform::None, true, false, false, 0);
            continue;
        }
        if (s == "hidden_norm.weight" || s == "encoder.output_norm_enc.weight" || s == "output_norm_enc.weight") {
            emit_plan("enc.output_norm.weight", TensorTransform::None, true, false, false, 0);
            continue;
        }
        if (s == "norm.weight" || s == "decoder.norm.weight") {
            emit_plan("output_norm.weight", TensorTransform::None, true, false, false, 0);
            continue;
        }
        if (s == "embed_norm.weight") {
            emit_plan("token_embd_norm.weight", TensorTransform::None, true, false, false, 0);
            continue;
        }
        if (s == "embed_tokens.weight") {
            if (has_embed_tokens_flag) {
                emit_plan("token_embd.weight", TensorTransform::None, false, true, false, 0);
            }
            continue;
        }
        if (s == "lm_head.weight") {
            emit_plan("output.weight", TensorTransform::None, false, false, false, 0);
            continue;
        }
        if (s == "d2t") {
            emit_plan("d2t", TensorTransform::None, false, false, true, 0);
            continue;
        }
        if (s == "candidate_selector.predecessor_codebook" || s == "candidate_selector.predecessor_codebook.weight") {
            slice_vocab_rows_if_padded();
            emit_plan("selector_predecessor.weight", TensorTransform::None, false, true, false, 0);
            continue;
        }
        if (s == "candidate_selector.successor_codebook" || s == "candidate_selector.successor_codebook.weight") {
            slice_vocab_rows_if_padded();
            emit_plan("selector_successor.weight", TensorTransform::None, false, true, false, 0);
            continue;
        }
        if (s == "candidate_selector.hidden_projection.weight") {
            emit_plan("selector_hidden.weight", TensorTransform::None, false, false, false, 0);
            continue;
        }

        // Per-layer tensors (`layers.{i}.*` or `decoder.layers.{i}.*`)
        std::string ls = starts_with(s, "decoder.") ? s.substr(8) : s;
        std::string tail;
        const int lid = extract_layer_index(ls, tail);
        if (lid < 0 || static_cast<uint32_t>(lid) >= n_layers) {
            continue;
        }
        const std::string pfx = "blk." + std::to_string(lid) + ".";
        const TensorTransform rope_xf_q = rope_is_neox ? TensorTransform::None : TensorTransform::PermuteRope;
        const TensorTransform rope_xf_k = rope_is_neox ? TensorTransform::None : TensorTransform::PermuteRope;

        if (tail == "input_layernorm.weight") {
            emit_plan(pfx + "attn_norm.weight", TensorTransform::None, true, false, false, 0);
        } else if (tail == "post_attention_layernorm.weight") {
            emit_plan(pfx + (has_pre_ffn_norm ? "post_attention_norm.weight" : "ffn_norm.weight"),
                      TensorTransform::None, true, false, false, 0);
        } else if (tail == "pre_feedforward_layernorm.weight") {
            emit_plan(pfx + "ffn_norm.weight", TensorTransform::None, true, false, false, 0);
        } else if (tail == "post_feedforward_layernorm.weight") {
            emit_plan(pfx + "post_ffw_norm.weight", TensorTransform::None, true, false, false, 0);
        } else if (tail == "layer_scalar" || tail == "layer_output_scale.weight") {
            emit_plan(pfx + "layer_output_scale.weight", TensorTransform::None, true, false, false, 0);
        } else if (tail == "self_attn.q_proj.weight") {
            emit_plan(pfx + "attn_q.weight", rope_xf_q, false, false, false, n_heads);
        } else if (tail == "self_attn.q_proj.bias") {
            emit_plan(pfx + "attn_q.bias", rope_xf_q, true, false, false, n_heads);
        } else if (tail == "self_attn.k_proj.weight") {
            emit_plan(pfx + "attn_k.weight", rope_xf_k, false, false, false, n_kv_heads);
        } else if (tail == "self_attn.k_proj.bias") {
            emit_plan(pfx + "attn_k.bias", rope_xf_k, true, false, false, n_kv_heads);
        } else if (tail == "self_attn.v_proj.weight") {
            emit_plan(pfx + "attn_v.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "self_attn.v_proj.bias") {
            emit_plan(pfx + "attn_v.bias", TensorTransform::None, true, false, false, 0);
        } else if (tail == "self_attn.o_proj.weight") {
            emit_plan(pfx + "attn_output.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "self_attn.o_proj.bias") {
            emit_plan(pfx + "attn_output.bias", TensorTransform::None, true, false, false, 0);
        } else if (tail == "self_attn.q_norm.weight") {
            emit_plan(pfx + "attn_q_norm.weight", rope_xf_q, true, false, false, 1);
        } else if (tail == "self_attn.k_norm.weight") {
            emit_plan(pfx + "attn_k_norm.weight", rope_xf_k, true, false, false, 1);
        } else if (tail == "self_attn.gate_proj.weight") {
            emit_plan(pfx + "attn_gate.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "self_attn.sinks" || tail == "self_attn.sinks.weight" ||
                   tail == "self_attn.attention_sink_bias") {
            emit_plan(pfx + "attn_sinks.weight", TensorTransform::None, true, false, false, 0);
        } else if (tail == "mlp.gate_proj.weight") {
            emit_plan(pfx + "ffn_gate.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "mlp.up_proj.weight") {
            emit_plan(pfx + "ffn_up.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "mlp.down_proj.weight") {
            emit_plan(pfx + "ffn_down.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "attention_conv.base_kernel" || tail == "attention_conv.base_kernel.weight") {
            emit_plan(pfx + "attn_conv_base", TensorTransform::None, true, false, false, 0);
        } else if (tail == "attention_conv.kernel_projection.weight") {
            emit_plan(pfx + "attn_conv_proj.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "mlp_conv.base_kernel" || tail == "mlp_conv.base_kernel.weight") {
            emit_plan(pfx + "ffn_conv_base", TensorTransform::None, true, false, false, 0);
        } else if (tail == "mlp_conv.kernel_projection.weight") {
            emit_plan(pfx + "ffn_conv_proj.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "ctx_mix.weight") {
            emit_plan(pfx + "ctx_mix.weight", TensorTransform::None, true, false, false, 0);
        } else if (tail == "ctx_norm.weight") {
            emit_plan(pfx + "ctx_norm.weight", TensorTransform::None, true, false, false, 0);
        } else if (tail == "self_attn.k_ctx_proj.weight") {
            emit_plan(pfx + "attn_k_ctx.weight", rope_xf_k, false, false, false, n_kv_heads);
        } else if (tail == "self_attn.v_ctx_proj.weight") {
            emit_plan(pfx + "attn_v_ctx.weight", TensorTransform::None, false, false, false, 0);
        } else if (tail == "self_attn.k_ctx_norm.weight") {
            emit_plan(pfx + "attn_k_ctx_norm.weight", rope_xf_k, true, false, false, 1);
        }
    }

    return plans;
}
#endif

BuiltVirtualGguf build_virtual_gguf(const std::string& path_or_manifest) {
    LoadPhaseProgress pre_prog(base_name(path_or_manifest));
    pre_prog.update(0.0, "preparing", true);
    const StageProgressFn stage_cb = [&](double ratio, std::string_view detail) {
        pre_prog.update(ratio, detail);
    };

    LoadedSourceModel src = load_source_model(path_or_manifest, true, stage_cb);
    std::string arch = resolve_convert_arch_name(src.config, src.text_config);

    GgufHeaderWriter gw;
    gw.reserve_header_placeholder();
    std::vector<VirtualTensorPlan> plans = populate_safetensors_kv_and_plans(gw, src, arch, false, false);

    // Assign 32-byte aligned offsets and serialize GGUF tensor descriptors
    uint64_t cur_rel = 0;
    for (auto& p : plans) {
        cur_rel = (cur_rel + kGgufAlignment - 1) & ~(static_cast<uint64_t>(kGgufAlignment) - 1);
        p.rel_offset = cur_rel;
        gw.add_tensor_info(p.gguf_name, p.gguf_dims, p.ggml_type, p.rel_offset);
        cur_rel += p.byte_size;
    }
    cur_rel = (cur_rel + kGgufAlignment - 1) & ~(static_cast<uint64_t>(kGgufAlignment) - 1);
    gw.finalize();

    auto st = std::make_shared<VirtualGgufStreamState>();
    st->header_bytes = std::move(gw.bytes());
    st->data_start_offset = st->header_bytes.size();
    st->total_size = st->data_start_offset + cur_rel;
    st->plans = std::move(plans);

    BuiltVirtualGguf built;
    built.state = std::move(st);
    built.resolved_arch = arch;
    built.resolved_name = src.display_name;
    built.chat_template_override = src.chat_template;
    built.total_weight_bytes = src.total_weight_bytes;
    return built;
}

} // namespace

VirtualGgufHandle open_safetensors_as_virtual_gguf(const std::string& path_or_manifest, bool verbose) {
    (void)verbose;
    BuiltVirtualGguf built = build_virtual_gguf(path_or_manifest);

    VirtualGgufHandle handle;
    handle.state = std::move(built.state);
    handle.fp = make_virtual_file(handle.state.get());
    if (!handle.fp) {
        throw std::runtime_error("Virtual GGUF FILE* (funopen/fopencookie) is unsupported on this platform");
    }
    std::setvbuf(handle.fp, nullptr, _IONBF, 0);
    handle.resolved_arch = std::move(built.resolved_arch);
    handle.resolved_name = std::move(built.resolved_name);
    handle.chat_template_override = std::move(built.chat_template_override);
    handle.total_weight_bytes = built.total_weight_bytes;
    return handle;
}

CachedGgufInfo materialize_safetensors_gguf_cache(
    const std::string& path_or_manifest,
    const std::string& cache_dir_override,
    bool verbose) {
    CacheKeyHasher hasher;
    hasher.feed_str("phollama-st-gguf-v3");

    ModelMetadata probed;
    std::string source_cache_anchor;

    if (is_regular_file(path_or_manifest) && !ends_with(path_or_manifest, ".safetensors")) {
        OllamaManifestInfo mi;
        std::string err;
        if (!parse_ollama_manifest(path_or_manifest, mi, &err)) {
            throw std::runtime_error("Invalid Ollama manifest '" + path_or_manifest + "': " + err);
        }
        if (mi.is_gguf) {
            throw std::runtime_error("Manifest points to a GGUF blob, not SafeTensors: " + path_or_manifest);
        }
        probed = probe_ollama_manifest_metadata(path_or_manifest);
        source_cache_anchor = mi.store_root;

        hasher.feed_str("ollama");
        hasher.feed_str(mi.model_id);
        hasher.feed_str(mi.file_type);
        hasher.feed_str(base_name(mi.config_blob_path));
        hasher.feed_str(base_name(mi.template_blob_path));
        for (const auto& [name, bpath] : mi.json_blobs) {
            hasher.feed_str(name);
            hasher.feed_str(base_name(bpath));
        }
        for (const auto& [name, bpath] : mi.tensor_blobs) {
            hasher.feed_str(name);
            hasher.feed_str(base_name(bpath));
        }
    } else {
        std::string dir = is_dir(path_or_manifest) ? path_or_manifest : parent_path(path_or_manifest);
        probed = probe_safetensors_metadata(path_or_manifest);
        source_cache_anchor = dir;

        hasher.feed_str("hf");
        std::string cfg_fp = join_path(dir, "config.json");
        if (!is_regular_file(cfg_fp)) cfg_fp = join_path(dir, "params.json");
        if (is_regular_file(cfg_fp)) {
            hasher.feed_str(read_text_file(cfg_fp, 8 * 1024 * 1024));
        }
        std::string tcfg = join_path(dir, "tokenizer_config.json");
        if (is_regular_file(tcfg)) {
            hasher.feed_str(read_text_file(tcfg, 8 * 1024 * 1024));
        }
        std::string tok = join_path(dir, "tokenizer.json");
        if (!is_regular_file(tok)) {
            std::string compat = join_path(dir, "tokenizer-compat/tokenizer.json");
            if (is_regular_file(compat)) tok = compat;
        }
        if (!is_regular_file(tok)) {
            std::string tek = join_path(dir, "tekken.json");
            if (is_regular_file(tek)) tok = tek;
        }
        PhollamaStat st {};
        if (is_regular_file(tok) && phollama_stat(tok.c_str(), &st) == 0) {
            hasher.feed_str("tokenizer");
            hasher.feed_u64(static_cast<uint64_t>(st.st_size));
            hasher.feed_u64(static_cast<uint64_t>(st.st_mtime));
        }
        std::vector<std::string> st_files;
        {
            std::error_code ec;
            for (const auto& ent : std::filesystem::directory_iterator(std::filesystem::path(dir), ec)) {
                if (ec) break;
                std::string nm = ent.path().filename().string();
                if (!nm.empty() && nm[0] != '.' && ends_with(nm, ".safetensors") &&
                    is_regular_file(join_path(dir, nm))) {
                    st_files.push_back(std::move(nm));
                }
            }
        }
        std::sort(st_files.begin(), st_files.end());
        for (const auto& nm : st_files) {
            std::string fp = join_path(dir, nm);
            if (phollama_stat(fp.c_str(), &st) == 0) {
                hasher.feed_str(nm);
                hasher.feed_u64(static_cast<uint64_t>(st.st_size));
                hasher.feed_u64(static_cast<uint64_t>(st.st_mtime));
            }
        }
    }

    hasher.feed_str("gguf_conv_v2_ieee_f16");
    const std::string fname = sanitize_cache_name(probed.model_name) + "-" + hasher.hex() + ".gguf";
    const std::vector<std::string> candidates = build_cache_dir_candidates(cache_dir_override, source_cache_anchor);

    for (const auto& dir : candidates) {
        std::string cand = join_path(dir, fname);
        if (is_valid_gguf_cache_file(cand)) {
            CachedGgufInfo hit;
            hit.gguf_path = std::move(cand);
            hit.resolved_arch = probed.architecture;
            hit.resolved_name = probed.model_name;
            hit.total_weight_bytes = probed.weight_bytes;
            hit.cache_hit = true;
            return hit;
        }
    }

    BuiltVirtualGguf built = build_virtual_gguf(path_or_manifest);
    const uint64_t total_size = built.state->total_size;
    const DiskCachePolicy policy = effective_disk_cache_policy();
    const bool source_on_system = !source_cache_anchor.empty() && is_system_volume_path(source_cache_anchor);

    std::vector<std::string> writable_dirs;
    for (const auto& dir : candidates) {
        if (!mkdir_p(dir)) continue;
#ifdef _WIN32
        if (::_access(dir.c_str(), 2) != 0) continue;
#else
        if (::access(dir.c_str(), W_OK | X_OK) != 0) continue;
#endif
        writable_dirs.push_back(dir);
    }

    std::string chosen_dir;
    std::string last_guard_msg;
    uint64_t best_avail = 0;

    // Pass 1: pick the first writable directory that satisfies its safety floor without needing a risky override.
    for (const auto& dir : writable_dirs) {
        const uint64_t avail = dir_free_bytes(dir);
        best_avail = std::max(best_avail, avail);
        const uint64_t reserve = reserve_bytes_for_path(dir, policy);
        if (avail >= total_size + reserve) {
            CacheWriteRequest req;
            req.cache_kind = "SafeTensors mmap GGUF cache (.gguf)";
            req.target_dir = dir;
            req.target_filename = fname;
            req.estimated_bytes = total_size;
            req.is_auto_tier_or_fallback = (!source_on_system && is_system_volume_path(dir));
            req.skip_hint = "Abort model load (re-run with --gguf-cache-dir <external_dir> or --no-gguf-cache).";
            const CacheWriteDecision dec = evaluate_disk_cache_write(req, &policy);
            if (dec.verdict == CacheWriteVerdict::Allow) {
                chosen_dir = dir;
                break;
            }
            last_guard_msg = dec.message;
        }
    }

    // Pass 2: if no directory satisfied its safety floor, evaluate the roomiest candidate
    // (which will offer pruning old caches or ask [y/N] before crossing the reserve floor).
    if (chosen_dir.empty() && !writable_dirs.empty() && last_guard_msg.empty()) {
        std::string best_dir;
        uint64_t max_free = 0;
        for (const auto& dir : writable_dirs) {
            const uint64_t avail = dir_free_bytes(dir);
            if (avail >= max_free) {
                max_free = avail;
                best_dir = dir;
            }
        }
        if (!best_dir.empty()) {
            CacheWriteRequest req;
            req.cache_kind = "SafeTensors mmap GGUF cache (.gguf)";
            req.target_dir = best_dir;
            req.target_filename = fname;
            req.estimated_bytes = total_size;
            req.is_auto_tier_or_fallback = (!source_on_system && is_system_volume_path(best_dir));
            req.skip_hint = "Abort model load (re-run with --gguf-cache-dir <external_dir> or --no-gguf-cache).";
            const CacheWriteDecision dec = evaluate_disk_cache_write(req, &policy);
            if (dec.verdict == CacheWriteVerdict::Allow) {
                chosen_dir = best_dir;
            } else {
                last_guard_msg = dec.message;
            }
        }
    }

    if (chosen_dir.empty()) {
        std::string detail = last_guard_msg.empty()
            ? ("Insufficient writable disk space for SafeTensors mmap GGUF cache '" + fname +
               "' (size ~" + format_gib_human(total_size) + ", max available " +
               format_gib_human(best_avail) + ")")
            : last_guard_msg;
        throw std::runtime_error(
            detail + " Specify --gguf-cache-dir <dir>, adjust limits with `Phollama cache config`, or disable caching with --no-gguf-cache.");
    }

    const std::string cache_path = join_path(chosen_dir, fname);
    const std::string part_path = cache_path + ".part." + std::to_string(static_cast<long>(phollama_getpid()));

    struct PartFileGuard {
        FILE* fp = nullptr;
        std::string part;
        bool committed = false;
        ~PartFileGuard() {
            if (fp) {
                std::fclose(fp);
                fp = nullptr;
            }
            if (!committed && !part.empty()) {
                ::unlink(part.c_str());
            }
        }
    } guard;
    guard.part = part_path;

    guard.fp = std::fopen(part_path.c_str(), "wb");
    if (!guard.fp) {
        throw std::runtime_error("Cannot open GGUF cache staging file '" + part_path + "': " + std::strerror(errno));
    }
    std::vector<char> io_buf(4ULL << 20);
    std::setvbuf(guard.fp, io_buf.data(), _IOFBF, io_buf.size());

    write_bytes_checked(guard.fp, built.state->header_bytes.data(), built.state->header_bytes.size(), part_path);
    if (built.state->data_start_offset > built.state->header_bytes.size()) {
        write_zero_padding(guard.fp, built.state->data_start_offset - built.state->header_bytes.size(), part_path);
    }

    const bool log_progress = verbose || (total_size >= (256ULL << 20));
    int last_pct = -5;
    uint64_t written_rel = 0;
    auto maybe_log_progress = [&](uint64_t cur_rel) {
        if (!log_progress || total_size == 0) return;
        uint64_t done_bytes = built.state->data_start_offset + cur_rel;
        int pct = static_cast<int>((done_bytes * 100ULL) / total_size);
        if (pct >= last_pct + 5 || pct == 100) {
            last_pct = pct;
            std::cerr << "[Phollama] Preparing mmap GGUF cache for " << built.resolved_name
                      << " (" << cache_path << "): " << pct << "% ("
                      << (done_bytes / (1024ULL * 1024ULL)) << " / "
                      << (total_size / (1024ULL * 1024ULL)) << " MiB)...\n";
        }
    };

    if (log_progress) maybe_log_progress(0);

    for (const auto& plan : built.state->plans) {
        if (plan.rel_offset > written_rel) {
            write_zero_padding(guard.fp, plan.rel_offset - written_rel, part_path);
            written_rel = plan.rel_offset;
        }
        if (plan.xform == TensorTransform::ConcatShardsQ4_0) {
            size_t n_cols = static_cast<size_t>(plan.gguf_dims[0]);
            size_t rbytes = ggml_row_bytes(plan.ggml_type, n_cols);
            for (const auto& shard : plan.shards) {
                write_ple_shard_streaming(guard.fp, part_path, shard, n_cols, plan.ggml_type);
                written_rel += static_cast<uint64_t>(shard.weight.shape[0]) * rbytes;
                maybe_log_progress(written_rel);
            }
        } else {
            std::vector<uint8_t> bytes = materialize_tensor_bytes(plan);
            write_bytes_checked(guard.fp, bytes.data(), bytes.size(), part_path);
            written_rel += bytes.size();
            maybe_log_progress(written_rel);
        }
    }

    const uint64_t expected_rel = total_size - built.state->data_start_offset;
    if (expected_rel > written_rel) {
        write_zero_padding(guard.fp, expected_rel - written_rel, part_path);
        written_rel = expected_rel;
    }

    if (std::fflush(guard.fp) != 0) {
        throw std::runtime_error("Failed flushing GGUF cache file '" + part_path + "': " + std::strerror(errno));
    }
#ifdef _WIN32
    ::_commit(phollama_fileno(guard.fp));
#else
    ::fsync(phollama_fileno(guard.fp));
#endif
    std::fclose(guard.fp);
    guard.fp = nullptr;

    if (::rename(part_path.c_str(), cache_path.c_str()) != 0) {
        throw std::runtime_error("Failed renaming GGUF cache file '" + part_path + "' -> '" + cache_path + "': " + std::strerror(errno));
    }
    guard.committed = true;

    if (log_progress) {
        std::cerr << "[Phollama] mmap GGUF cache ready: " << cache_path
                  << " (" << (total_size / (1024ULL * 1024ULL)) << " MiB)\n";
    }

    CachedGgufInfo info;
    info.gguf_path = cache_path;
    info.resolved_arch = std::move(built.resolved_arch);
    info.resolved_name = std::move(built.resolved_name);
    info.chat_template_override = std::move(built.chat_template_override);
    info.total_weight_bytes = built.total_weight_bytes;
    info.cache_hit = false;
    return info;
}

void repack_mlx_affine4_to_q4_1(const uint8_t* packed_u32,
                                const uint8_t* scales_raw,
                                const uint8_t* biases_raw,
                                uint8_t* out_q4_1,
                                size_t n_rows,
                                size_t n_cols,
                                size_t group_size,
                                bool is_bf16) {
    if (group_size != 32 && group_size != 64 && group_size != 128) {
        throw std::runtime_error("MLX affine4 repack requires group_size in {32, 64, 128}");
    }
    if (n_cols % group_size != 0 || n_cols % 32 != 0) {
        throw std::runtime_error("MLX affine4 repack requires n_cols divisible by group_size and 32");
    }
    auto read_sb = [is_bf16](const uint8_t* p, size_t idx) -> uint16_t {
        uint16_t raw = 0;
        std::memcpy(&raw, p + idx * 2, 2);
        if (!is_bf16) {
            return raw;
        }
        return f32_to_f16(bf16_to_f32(raw));
    };
    const size_t n_blocks = n_cols / 32;
    const size_t blocks_per_group = group_size / 32;
    const size_t src_pk_row = (n_cols / 8) * 4;
    const size_t src_sc_row = (n_cols / group_size) * 2;
    const size_t dst_row = n_blocks * 20;

    auto repack_range = [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* pr = packed_u32 + r * src_pk_row;
            const uint8_t* sr = scales_raw + r * src_sc_row;
            const uint8_t* br = biases_raw + r * src_sc_row;
            uint8_t* dr = out_q4_1 + r * dst_row;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t g = b / blocks_per_group;
                const uint16_t d = read_sb(sr, g);
                const uint16_t m = read_sb(br, g);
                uint8_t* blk = dr + b * 20;
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &m, 2);
#if defined(__ARM_NEON)
                const uint8x16_t raw = vld1q_u8(pr + b * 16);
                const uint8x16_t lo_n = vandq_u8(raw, vdupq_n_u8(0x0Fu));
                const uint8x16_t hi_n = vshrq_n_u8(raw, 4);
                const uint8x16_t exp_lo = vzip1q_u8(lo_n, hi_n);
                const uint8x16_t exp_hi = vzip2q_u8(lo_n, hi_n);
                const uint8x16_t qs_vec = vsliq_n_u8(exp_lo, exp_hi, 4);
                vst1q_u8(blk + 4, qs_vec);
#else
                uint32_t w[4];
                std::memcpy(w, pr + b * 16, 16);
                uint8_t* qs = blk + 4;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>((w[0] >> (j * 4)) & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>((w[2] >> (j * 4)) & 0xFu);
                    qs[j] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>((w[1] >> (j * 4)) & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>((w[3] >> (j * 4)) & 0xFu);
                    qs[8 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
#endif
            }
        }
    };

    if (n_rows >= 4096) {
        parallel_for_rows(n_rows, 512, repack_range);
    } else {
        repack_range(0, n_rows);
    }
}

void repack_mlx_nvfp4_to_ggml(const uint8_t* packed_u8,
                              const uint8_t* scales_u8,
                              uint8_t* out_blocks,
                              size_t n_rows,
                              size_t n_cols) {
    if (n_cols % 64 != 0) {
        throw std::runtime_error("NVFP4 repack requires n_cols divisible by 64");
    }
    const size_t n_super = n_cols / 64;
    const size_t pk_row_bytes = n_cols / 2;
    const size_t sc_row_bytes = n_cols / 16;
    const size_t out_row_bytes = n_super * 36;

    auto repack_range = [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* pk = packed_u8 + r * pk_row_bytes;
            const uint8_t* sc = scales_u8 + r * sc_row_bytes;
            uint8_t* dst = out_blocks + r * out_row_bytes;

            for (size_t s = 0; s < n_super; ++s) {
                uint8_t* blk = dst + s * 36;
                std::memcpy(blk, sc + s * 4, 4);
                for (size_t sub = 0; sub < 4; ++sub) {
                    const uint8_t* p = pk + (s * 4 + sub) * 8;
                    uint8_t nib[16];
                    for (size_t k = 0; k < 8; ++k) {
                        nib[2 * k] = p[k] & 0x0Fu;
                        nib[2 * k + 1] = p[k] >> 4;
                    }
                    for (size_t j = 0; j < 8; ++j) {
                        blk[4 + sub * 8 + j] = static_cast<uint8_t>(nib[j] | (nib[j + 8] << 4));
                    }
                }
            }
        }
    };

    if (n_rows >= 4096) {
        parallel_for_rows(n_rows, 512, repack_range);
    } else {
        repack_range(0, n_rows);
    }
}

void dequant_mlx_nvfp4_row(const uint8_t* packed_u8,
                           const uint8_t* scales_u8,
                           float global_scale,
                           float* out_f32,
                           size_t n_cols) {
    if (n_cols % 16 != 0) {
        throw std::runtime_error("NVFP4 dequant requires n_cols divisible by 16");
    }
    const size_t n_blocks = n_cols / 16;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = ue4m3_to_f32(scales_u8[b]) * global_scale;
        const uint8_t* p = packed_u8 + b * 8;
        float* y = out_f32 + b * 16;
        for (size_t k = 0; k < 8; ++k) {
            y[2 * k]     = kE2M1Lut[p[k] & 0x0Fu] * d;
            y[2 * k + 1] = kE2M1Lut[p[k] >> 4] * d;
        }
    }
}

void dequant_mlx_mxfp8_row(const uint8_t* packed_u8,
                           const uint8_t* scales_u8,
                           float* out_f32,
                           size_t n_cols) {
    if (n_cols % 32 != 0) {
        throw std::runtime_error("MXFP8 dequant requires n_cols divisible by 32");
    }
    const size_t n_blocks = n_cols / 32;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = ue8m0_to_f32(scales_u8[b]);
        const uint8_t* p = packed_u8 + b * 32;
        float* y = out_f32 + b * 32;
        for (size_t j = 0; j < 32; ++j) {
            y[j] = f8_e4m3_to_f32(p[j]) * d;
        }
    }
}

void dequant_fp8_block32_e8m0(const uint8_t* fp8_u8,
                              const uint8_t* scales_u8,
                              float* out_f32,
                              size_t n_rows,
                              size_t n_cols,
                              size_t block_r,
                              size_t block_c) {
    if (block_r == 0) block_r = 32;
    if (block_c == 0) block_c = 32;
    const size_t sc_cols = (n_cols + block_c - 1) / block_c;
    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* w_row = fp8_u8 + r * n_cols;
        const uint8_t* s_row = scales_u8 + (r / block_r) * sc_cols;
        float* y = out_f32 + r * n_cols;
        for (size_t c0 = 0; c0 < n_cols; c0 += block_c) {
            const uint8_t e = s_row[c0 / block_c];
            const float d = std::ldexp(1.0f, static_cast<int>(e) - 127);
            const size_t c1 = std::min(c0 + block_c, n_cols);
            for (size_t c = c0; c < c1; ++c) {
                y[c] = f8_e4m3_to_f32(w_row[c]) * d;
            }
        }
    }
}

void repack_dsv4_mxfp4_to_ggml(const uint8_t* packed_u8,
                               const uint8_t* scales_u8,
                               uint8_t* out_blocks,
                               size_t n_rows,
                               size_t n_cols) {
    if (n_cols % 32 != 0) {
        throw std::runtime_error("DeepSeek-V4 MXFP4 repack requires n_cols divisible by 32");
    }
    const size_t n_blocks = n_cols / 32;
    const size_t pk_row = n_cols / 2;
    const size_t out_row = n_blocks * 17;
    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* pk = packed_u8 + r * pk_row;
        const uint8_t* sc = scales_u8 + r * n_blocks;
        uint8_t* dst = out_blocks + r * out_row;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* bp = pk + b * 16;
            uint8_t* bd = dst + b * 17;
            bd[0] = sc[b];
            for (size_t j = 0; j < 8; ++j) {
                const uint8_t lo0 = bp[j] & 0x0Fu;
                const uint8_t hi0 = (bp[j] >> 4) & 0x0Fu;
                const uint8_t lo1 = bp[j + 8] & 0x0Fu;
                const uint8_t hi1 = (bp[j + 8] >> 4) & 0x0Fu;
                bd[1 + 2 * j]     = static_cast<uint8_t>(lo0 | (lo1 << 4));
                bd[1 + 2 * j + 1] = static_cast<uint8_t>(hi0 | (hi1 << 4));
            }
        }
    }
}

std::vector<uint64_t> compute_dsv41_engram_primes(size_t n_layers,
                                                  size_t max_ngram_size,
                                                  size_t n_heads,
                                                  uint64_t engram_vocab_size) {
    auto is_prime = [](uint64_t n) -> bool {
        if (n < 2 || (n % 2 == 0)) return n == 2;
        for (uint64_t d = 3; d * d <= n; d += 2) {
            if (n % d == 0) return false;
        }
        return true;
    };
    std::set<uint64_t> seen;
    std::vector<uint64_t> out;
    if (max_ngram_size < 2 || n_layers == 0 || n_heads == 0) return out;
    out.reserve(n_layers * (max_ngram_size - 1) * n_heads);
    for (size_t l = 0; l < n_layers; ++l) {
        for (size_t ng = 2; ng <= max_ngram_size; ++ng) {
            uint64_t cur = (engram_vocab_size > 0) ? (engram_vocab_size - 1) : 1;
            for (size_t h = 0; h < n_heads; ++h) {
                uint64_t cand = cur + 1;
                while (!is_prime(cand) || seen.count(cand)) {
                    ++cand;
                }
                cur = cand;
                seen.insert(cur);
                out.push_back(cur);
            }
        }
    }
    return out;
}

std::vector<uint64_t> compute_dsv41_engram_multipliers(const std::vector<uint32_t>& layer_ids,
                                                       size_t max_ngram_size,
                                                       uint64_t compressed_vocab_size) {
    const uint64_t cv = std::max<uint64_t>(1, compressed_vocab_size);
    const uint64_t bound = std::max<uint64_t>(1, (static_cast<uint64_t>(INT64_MAX) / cv) / 2ULL);
    std::vector<uint64_t> out;
    out.reserve(layer_ids.size() * max_ngram_size);

    for (uint32_t layer_id : layer_ids) {
        uint64_t entropy = 10007ULL * static_cast<uint64_t>(layer_id);
        std::vector<uint32_t> words;
        if (entropy == 0) {
            words.push_back(0);
        } else {
            while (entropy > 0) {
                words.push_back(static_cast<uint32_t>(entropy & 0xFFFFFFFFULL));
                entropy >>= 32;
            }
        }
        constexpr uint32_t kInitA = 0x43b0d7e5u;
        constexpr uint32_t kMultA = 0x931e8875u;
        constexpr uint32_t kInitB = 0x8b51f9ddu;
        constexpr uint32_t kMultB = 0x58f38dedu;
        constexpr uint32_t kMixL  = 0xca01f9ddu;
        constexpr uint32_t kMixR  = 0x4973f715u;

        uint32_t hc = kInitA;
        auto hashmix = [&](uint32_t val) -> uint32_t {
            val ^= hc;
            hc *= kMultA;
            val *= hc;
            val ^= (val >> 16);
            return val;
        };
        auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
            uint32_t res = (kMixL * x) - (kMixR * y);
            res ^= (res >> 16);
            return res;
        };
        std::array<uint32_t, 4> pool{};
        for (size_t i = 0; i < 4; ++i) {
            pool[i] = hashmix(i < words.size() ? words[i] : 0u);
        }
        for (size_t i_src = 0; i_src < 4; ++i_src) {
            for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
                if (i_src != i_dst) {
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
                }
            }
        }
        for (size_t i_src = 4; i_src < words.size(); ++i_src) {
            for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
                pool[i_dst] = mix(pool[i_dst], hashmix(words[i_src]));
            }
        }

        uint32_t hc_b = kInitB;
        std::array<uint64_t, 4> gs{};
        for (size_t i = 0; i < 4; ++i) {
            auto next_u32 = [&](size_t k) -> uint32_t {
                uint32_t dv = pool[k % 4];
                dv ^= hc_b;
                hc_b *= kMultB;
                dv *= hc_b;
                dv ^= (dv >> 16);
                return dv;
            };
            uint32_t lo = next_u32(2 * i);
            uint32_t hi = next_u32(2 * i + 1);
            gs[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        }

        struct U128 {
            uint64_t hi = 0;
            uint64_t lo = 0;

            static U128 mul64(uint64_t a, uint64_t b) {
                const uint64_t a0 = a & 0xFFFFFFFFULL;
                const uint64_t a1 = a >> 32;
                const uint64_t b0 = b & 0xFFFFFFFFULL;
                const uint64_t b1 = b >> 32;
                const uint64_t p00 = a0 * b0;
                const uint64_t p01 = a0 * b1;
                const uint64_t p10 = a1 * b0;
                const uint64_t p11 = a1 * b1;
                const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
                return { p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (p00 & 0xFFFFFFFFULL) | (mid << 32) };
            }

            static U128 add(U128 a, U128 b) {
                uint64_t lo = a.lo + b.lo;
                uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
                return { a.hi + b.hi + carry, lo };
            }

            static U128 mul(U128 a, U128 b) {
                U128 r = mul64(a.lo, b.lo);
                r.hi += a.lo * b.hi + a.hi * b.lo;
                return r;
            }
        };

        constexpr U128 kPcgMult{ 0x2360ed051fc65da4ULL, 0x4385df649fccf645ULL };
        U128 init_state{ gs[0], gs[1] };
        U128 init_seq{ gs[2], gs[3] };
        U128 inc{ (init_seq.hi << 1) | (init_seq.lo >> 63), (init_seq.lo << 1) | 1ULL };
        U128 state{ 0ULL, 0ULL };
        state = U128::add(U128::mul(state, kPcgMult), inc);
        state = U128::add(state, init_state);
        state = U128::add(U128::mul(state, kPcgMult), inc);

        auto next64 = [&]() -> uint64_t {
            state = U128::add(U128::mul(state, kPcgMult), inc);
            uint64_t x = state.hi ^ state.lo;
            unsigned rot = static_cast<unsigned>(state.hi >> 58);
            return rot == 0 ? x : ((x >> rot) | (x << (64u - rot)));
        };

        auto bounded_u64 = [&](uint64_t s) -> uint64_t {
            if (s <= 1) return 0;
            U128 m = U128::mul64(next64(), s);
            if (m.lo < s) {
                uint64_t t = (0ULL - s) % s;
                while (m.lo < t) {
                    m = U128::mul64(next64(), s);
                }
            }
            return m.hi;
        };

        for (size_t i = 0; i < max_ngram_size; ++i) {
            out.push_back(bounded_u64(bound) * 2ULL + 1ULL);
        }
    }
    return out;
}

std::vector<int32_t> compute_dsv41_engram_token_map(const std::vector<std::string>& raw_tokens,
                                                    const std::vector<uint8_t>& is_added_token,
                                                    bool is_byte_level,
                                                    uint32_t* out_compressed_vocab_size) {
    static const std::unordered_map<uint32_t, uint8_t>& u_to_b = []() -> const std::unordered_map<uint32_t, uint8_t>& {
        static std::unordered_map<uint32_t, uint8_t> m;
        std::array<bool, 256> direct{};
        for (int c = '!'; c <= '~'; ++c) direct[c] = true;
        for (int c = 0xA1; c <= 0xAC; ++c) direct[c] = true;
        for (int c = 0xAE; c <= 0xFF; ++c) direct[c] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) {
                m[static_cast<uint32_t>(b)] = static_cast<uint8_t>(b);
            } else {
                m[extra++] = static_cast<uint8_t>(b);
            }
        }
        return m;
    }();

    auto append_utf8_cp = [](uint32_t cp, std::string& dst) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    };

    auto decode_token_utf8 = [&](const std::string& raw, bool added, bool& has_fffd) -> std::string {
        has_fffd = false;
        std::string raw_bytes;
        if (!added && is_byte_level) {
            raw_bytes.reserve(raw.size());
            size_t i = 0;
            while (i < raw.size()) {
                uint8_t c0 = static_cast<uint8_t>(raw[i]);
                uint32_t cp = 0;
                size_t len = 1;
                if (c0 < 0x80u) { cp = c0; len = 1; }
                else if ((c0 & 0xE0u) == 0xC0u && i + 1 < raw.size()) {
                    cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(raw[i + 1]) & 0x3Fu);
                    len = 2;
                } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < raw.size()) {
                    cp = ((c0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(raw[i + 1]) & 0x3Fu) << 6) |
                         (static_cast<uint8_t>(raw[i + 2]) & 0x3Fu);
                    len = 3;
                } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < raw.size()) {
                    cp = ((c0 & 0x07u) << 18) | ((static_cast<uint8_t>(raw[i + 1]) & 0x3Fu) << 12) |
                         ((static_cast<uint8_t>(raw[i + 2]) & 0x3Fu) << 6) |
                         (static_cast<uint8_t>(raw[i + 3]) & 0x3Fu);
                    len = 4;
                } else {
                    has_fffd = true;
                    return raw;
                }
                i += len;
                auto it = u_to_b.find(cp);
                if (it != u_to_b.end()) {
                    raw_bytes.push_back(static_cast<char>(it->second));
                } else {
                    append_utf8_cp(cp, raw_bytes);
                }
            }
        } else {
            raw_bytes = raw;
        }
        // Validate strict UTF-8 & reject literal U+FFFD
        size_t i = 0;
        while (i < raw_bytes.size()) {
            uint8_t b0 = static_cast<uint8_t>(raw_bytes[i]);
            if (b0 < 0x80u) {
                ++i;
            } else if ((b0 & 0xE0u) == 0xC0u) {
                if (i + 1 >= raw_bytes.size() || b0 < 0xC2u ||
                    (static_cast<uint8_t>(raw_bytes[i + 1]) & 0xC0u) != 0x80u) {
                    has_fffd = true;
                    return raw_bytes;
                }
                i += 2;
            } else if ((b0 & 0xF0u) == 0xE0u) {
                if (i + 2 >= raw_bytes.size() ||
                    (static_cast<uint8_t>(raw_bytes[i + 1]) & 0xC0u) != 0x80u ||
                    (static_cast<uint8_t>(raw_bytes[i + 2]) & 0xC0u) != 0x80u) {
                    has_fffd = true;
                    return raw_bytes;
                }
                uint32_t cp = ((b0 & 0x0Fu) << 12) |
                              ((static_cast<uint8_t>(raw_bytes[i + 1]) & 0x3Fu) << 6) |
                              (static_cast<uint8_t>(raw_bytes[i + 2]) & 0x3Fu);
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu) || cp == 0xFFFDu) {
                    has_fffd = true;
                    return raw_bytes;
                }
                i += 3;
            } else if ((b0 & 0xF8u) == 0xF0u) {
                if (i + 3 >= raw_bytes.size() ||
                    (static_cast<uint8_t>(raw_bytes[i + 1]) & 0xC0u) != 0x80u ||
                    (static_cast<uint8_t>(raw_bytes[i + 2]) & 0xC0u) != 0x80u ||
                    (static_cast<uint8_t>(raw_bytes[i + 3]) & 0xC0u) != 0x80u) {
                    has_fffd = true;
                    return raw_bytes;
                }
                uint32_t cp = ((b0 & 0x07u) << 18) |
                              ((static_cast<uint8_t>(raw_bytes[i + 1]) & 0x3Fu) << 12) |
                              ((static_cast<uint8_t>(raw_bytes[i + 2]) & 0x3Fu) << 6) |
                              (static_cast<uint8_t>(raw_bytes[i + 3]) & 0x3Fu);
                if (cp < 0x10000u || cp > 0x10FFFFu) {
                    has_fffd = true;
                    return raw_bytes;
                }
                i += 4;
            } else {
                has_fffd = true;
                return raw_bytes;
            }
        }
        return raw_bytes;
    };

#if defined(__APPLE__) || defined(PHOLLAMA_HAS_ICU)
    auto decode_utf8_to_u16 = [](const std::string& s) -> std::vector<uint16_t> {
        // Decode UTF-8 to UTF-16 explicitly so leading U+FEFF BOM is preserved.
        std::vector<uint16_t> u16;
        u16.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            uint8_t b0 = static_cast<uint8_t>(s[i]);
            uint32_t cp = 0;
            if (b0 < 0x80u) {
                cp = b0;
                i += 1;
            } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
                cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
                cp = ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
                cp = ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
                i += 4;
            } else {
                cp = 0xFFFDu;
                i += 1;
            }
            if (cp <= 0xFFFFu) {
                u16.push_back(static_cast<uint16_t>(cp));
            } else {
                uint32_t v = cp - 0x10000u;
                u16.push_back(static_cast<uint16_t>(0xD800u + (v >> 10)));
                u16.push_back(static_cast<uint16_t>(0xDC00u + (v & 0x3FFu)));
            }
        }
        return u16;
    };
    auto collapse_and_strip_ws = [](const std::string& tmp) -> std::string {
        std::string collapsed;
        collapsed.reserve(tmp.size());
        bool in_ws = false;
        for (char c : tmp) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                if (!in_ws) {
                    collapsed.push_back(' ');
                    in_ws = true;
                }
            } else {
                in_ws = false;
                collapsed.push_back(c);
            }
        }
        if (collapsed == " ") return " ";
        auto is_strip_ws = [](uint8_t ch) {
            return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
        };
        size_t b = 0;
        while (b < collapsed.size() && is_strip_ws(static_cast<uint8_t>(collapsed[b]))) ++b;
        size_t e = collapsed.size();
        while (e > b && is_strip_ws(static_cast<uint8_t>(collapsed[e - 1]))) --e;
        return collapsed.substr(b, e - b);
    };
#endif

#if defined(__APPLE__)
    CFCharacterSetRef non_base_set = CFCharacterSetGetPredefined(kCFCharacterSetNonBase);
    auto normalize_str = [&](const std::string& s) -> std::string {
        if (s.empty()) return {};
        std::vector<uint16_t> u16 = decode_utf8_to_u16(s);
        CFStringRef in_cf = CFStringCreateWithCharacters(
            kCFAllocatorDefault,
            reinterpret_cast<const UniChar*>(u16.data()),
            static_cast<CFIndex>(u16.size()));
        if (!in_cf) return s;
        CFMutableStringRef mut = CFStringCreateMutableCopy(kCFAllocatorDefault, 0, in_cf);
        CFRelease(in_cf);
        if (!mut) return s;

        CFStringNormalize(mut, kCFStringNormalizationFormKC);
        CFStringNormalize(mut, kCFStringNormalizationFormD);
        for (CFIndex i = CFStringGetLength(mut) - 1; i >= 0; --i) {
            UniChar c = CFStringGetCharacterAtIndex(mut, i);
            if (c >= 0xDC00u && c <= 0xDFFFu && i > 0) {
                UniChar hi = CFStringGetCharacterAtIndex(mut, i - 1);
                if (hi >= 0xD800u && hi <= 0xDBFFu) {
                    UTF32Char cp32 = 0x10000u + ((static_cast<UTF32Char>(hi - 0xD800u) << 10) |
                                                static_cast<UTF32Char>(c - 0xDC00u));
                    if (CFCharacterSetIsLongCharacterMember(non_base_set, cp32)) {
                        CFStringDelete(mut, CFRangeMake(i - 1, 2));
                    }
                    --i;
                    continue;
                }
            }
            if (CFCharacterSetIsCharacterMember(non_base_set, c)) {
                CFStringDelete(mut, CFRangeMake(i, 1));
            }
        }
        CFStringLowercase(mut, nullptr);

        CFIndex max_bytes = CFStringGetMaximumSizeForEncoding(CFStringGetLength(mut), kCFStringEncodingUTF8) + 1;
        std::string tmp(static_cast<size_t>(max_bytes), '\0');
        CFIndex used = 0;
        CFStringGetBytes(mut, CFRangeMake(0, CFStringGetLength(mut)), kCFStringEncodingUTF8, 0, false,
                         reinterpret_cast<UInt8*>(tmp.data()), max_bytes, &used);
        tmp.resize(static_cast<size_t>(used));
        CFRelease(mut);
        return collapse_and_strip_ws(tmp);
    };
#elif defined(PHOLLAMA_HAS_ICU)
    UErrorCode icu_init_err = U_ZERO_ERROR;
    const UNormalizer2* icu_nfkc = unorm2_getNFKCInstance(&icu_init_err);
    const UNormalizer2* icu_nfd = unorm2_getNFDInstance(&icu_init_err);
    auto normalize_str = [&](const std::string& s) -> std::string {
        if (s.empty() || !icu_nfkc || !icu_nfd || U_FAILURE(icu_init_err)) return s;
        std::vector<uint16_t> raw_u16 = decode_utf8_to_u16(s);
        auto run_norm = [](const UNormalizer2* norm, const std::vector<UChar>& src) -> std::vector<UChar> {
            UErrorCode err = U_ZERO_ERROR;
            int32_t cap = std::max<int32_t>(static_cast<int32_t>(src.size()) * 2 + 16, 32);
            std::vector<UChar> dst(static_cast<size_t>(cap));
            int32_t need = unorm2_normalize(norm, src.data(), static_cast<int32_t>(src.size()), dst.data(), cap, &err);
            if (err == U_BUFFER_OVERFLOW_ERROR) {
                err = U_ZERO_ERROR;
                dst.resize(static_cast<size_t>(need) + 1);
                need = unorm2_normalize(norm, src.data(), static_cast<int32_t>(src.size()), dst.data(), need + 1, &err);
            }
            if (U_FAILURE(err)) return src;
            dst.resize(static_cast<size_t>(need));
            return dst;
        };
        std::vector<UChar> src_u16(raw_u16.begin(), raw_u16.end());
        std::vector<UChar> nfd_u16 = run_norm(icu_nfd, run_norm(icu_nfkc, src_u16));
        std::vector<UChar> stripped;
        stripped.reserve(nfd_u16.size());
        for (int32_t i = 0, n = static_cast<int32_t>(nfd_u16.size()); i < n;) {
            UChar32 cp = 0;
            U16_NEXT(nfd_u16.data(), i, n, cp);
            const int8_t gc = u_charType(cp);
            if (gc == U_NON_SPACING_MARK || gc == U_COMBINING_SPACING_MARK || gc == U_ENCLOSING_MARK) {
                continue;
            }
            if (U_IS_BMP(cp)) {
                stripped.push_back(static_cast<UChar>(cp));
            } else {
                stripped.push_back(U16_LEAD(cp));
                stripped.push_back(U16_TRAIL(cp));
            }
        }
        UErrorCode lerr = U_ZERO_ERROR;
        int32_t lcap = std::max<int32_t>(static_cast<int32_t>(stripped.size()) * 2 + 8, 32);
        std::vector<UChar> lower_u16(static_cast<size_t>(lcap));
        int32_t lneed = u_strToLower(lower_u16.data(), lcap, stripped.data(), static_cast<int32_t>(stripped.size()), "", &lerr);
        if (lerr == U_BUFFER_OVERFLOW_ERROR) {
            lerr = U_ZERO_ERROR;
            lower_u16.resize(static_cast<size_t>(lneed) + 1);
            lneed = u_strToLower(lower_u16.data(), lneed + 1, stripped.data(), static_cast<int32_t>(stripped.size()), "", &lerr);
        }
        if (U_FAILURE(lerr)) return s;
        lower_u16.resize(static_cast<size_t>(lneed));

        UErrorCode uerr = U_ZERO_ERROR;
        int32_t ucap = std::max<int32_t>(lneed * 4 + 8, 32);
        std::string utf8(static_cast<size_t>(ucap), '\0');
        int32_t uneed = 0;
        u_strToUTF8(utf8.data(), ucap, &uneed, lower_u16.data(), lneed, &uerr);
        if (uerr == U_BUFFER_OVERFLOW_ERROR) {
            uerr = U_ZERO_ERROR;
            utf8.resize(static_cast<size_t>(uneed) + 1);
            u_strToUTF8(utf8.data(), uneed + 1, &uneed, lower_u16.data(), lneed, &uerr);
        }
        if (U_FAILURE(uerr)) return s;
        utf8.resize(static_cast<size_t>(uneed));
        return collapse_and_strip_ws(utf8);
    };
#else
    auto normalize_str = [&](const std::string& s) -> std::string {
        std::string collapsed;
        collapsed.reserve(s.size());
        bool in_ws = false;
        for (unsigned char c : s) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                if (!in_ws) {
                    collapsed.push_back(' ');
                    in_ws = true;
                }
            } else {
                in_ws = false;
                collapsed.push_back(static_cast<char>(std::tolower(c)));
            }
        }
        if (collapsed == " ") return " ";
        size_t b = 0;
        while (b < collapsed.size() && collapsed[b] == ' ') ++b;
        size_t e = collapsed.size();
        while (e > b && collapsed[e - 1] == ' ') --e;
        return collapsed.substr(b, e - b);
    };
#endif

    std::unordered_map<std::string, int32_t> key_to_new;
    key_to_new.reserve(raw_tokens.size());
    std::vector<int32_t> lookup(raw_tokens.size(), 0);
    for (size_t tid = 0; tid < raw_tokens.size(); ++tid) {
        const bool added = (tid < is_added_token.size()) && (is_added_token[tid] != 0);
        bool has_fffd = false;
        std::string decoded = decode_token_utf8(raw_tokens[tid], added, has_fffd);
        std::string key;
        if (has_fffd) {
            key = raw_tokens[tid];
        } else {
            std::string norm = normalize_str(decoded);
            key = norm.empty() ? decoded : norm;
        }
        auto [it, inserted] = key_to_new.emplace(key, static_cast<int32_t>(key_to_new.size()));
        lookup[tid] = it->second;
    }
    if (out_compressed_vocab_size) {
        *out_compressed_vocab_size = static_cast<uint32_t>(key_to_new.size());
    }
    return lookup;
}

void concat_cols_bf16(const uint8_t* a_bf16,
                      size_t cols_a,
                      const uint8_t* b_bf16,
                      size_t cols_b,
                      uint8_t* out_bf16,
                      size_t n_rows) {
    const size_t a_row_bytes = cols_a * 2;
    const size_t b_row_bytes = cols_b * 2;
    const size_t out_row_bytes = a_row_bytes + b_row_bytes;
    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* dst = out_bf16 + r * out_row_bytes;
        std::memcpy(dst, a_bf16 + r * a_row_bytes, a_row_bytes);
        std::memcpy(dst + a_row_bytes, b_bf16 + r * b_row_bytes, b_row_bytes);
    }
}

void quantize_bf16_rows_to_q4_0(const uint8_t* src_bf16,
                                 uint8_t* dst_q4_0,
                                 size_t n_rows,
                                 size_t n_cols) {
    if (n_cols % 32 != 0) {
        throw std::runtime_error("Q4_0 quantization requires n_cols divisible by 32");
    }
    if (n_rows == 0 || n_cols == 0) return;
    std::vector<float> f32(n_rows * n_cols);
    const auto* p16 = reinterpret_cast<const uint16_t*>(src_bf16);
    parallel_for_rows(n_rows, 512, [&](size_t r0, size_t r1) {
        const size_t beg = r0 * n_cols;
        const size_t end = r1 * n_cols;
        for (size_t i = beg; i < end; ++i) {
            f32[i] = bf16_to_f32(p16[i]);
        }
    });
    quantize_f32_rows(kGgmlTypeQ4_0, f32.data(), dst_q4_0, n_rows, n_cols);
}

void quantize_rows_q2_K_fast(const float* src,
                             uint8_t* dst,
                             size_t n_rows,
                             size_t n_cols) {
    if (n_cols % 256 != 0) {
        throw std::runtime_error("Q2_K quantization requires n_cols divisible by 256");
    }
    if (n_rows == 0 || n_cols == 0) return;

    const size_t nb = n_cols / 256;
    constexpr size_t kBlockBytes = 84; // 16 scales + 64 qs + 2 d + 2 dmin

    for (size_t r = 0; r < n_rows; ++r) {
        const float* x_row = src + r * n_cols;
        uint8_t* y_row = dst + r * nb * kBlockBytes;
        for (size_t i = 0; i < nb; ++i) {
            const float* x = x_row + i * 256;
            uint8_t* blk = y_row + i * kBlockBytes;

            float scales[16];
            float mins[16];
            float max_scale = 0.0f;
            float max_min = 0.0f;

            for (int j = 0; j < 16; ++j) {
                const float* xb = x + j * 16;
                float min_v = xb[0];
                float max_v = xb[0];
                for (int l = 1; l < 16; ++l) {
                    if (xb[l] < min_v) min_v = xb[l];
                    if (xb[l] > max_v) max_v = xb[l];
                }
                if (min_v > 0.0f) min_v = 0.0f;
                if (max_v <= min_v) {
                    scales[j] = 0.0f;
                    mins[j] = -min_v;
                } else {
                    const float span = max_v - min_v;
                    const float iscale = 3.0f / span;
                    float sum_w = 0.0f;
                    float sum_wx = 0.0f;
                    float sum_wl = 0.0f;
                    float sum_wl2 = 0.0f;
                    float sum_wxl = 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        const float v = xb[l];
                        const float w = std::fabs(v);
                        int q = static_cast<int>(std::lrintf((v - min_v) * iscale));
                        q = std::clamp(q, 0, 3);
                        const float fq = static_cast<float>(q);
                        sum_w += w;
                        sum_wx += w * v;
                        sum_wl += w * fq;
                        sum_wl2 += w * fq * fq;
                        sum_wxl += w * v * fq;
                    }
                    float sc = span / 3.0f;
                    float mn_neg = -min_v;
                    const float denom = sum_w * sum_wl2 - sum_wl * sum_wl;
                    if (denom > 1e-12f && sum_wl2 > 0.0f) {
                        float sc_ls = (sum_w * sum_wxl - sum_wx * sum_wl) / denom;
                        float min_ls = (sum_wl2 * sum_wx - sum_wl * sum_wxl) / denom;
                        if (min_ls > 0.0f) {
                            min_ls = 0.0f;
                            sc_ls = sum_wxl / sum_wl2;
                        }
                        if (std::isfinite(sc_ls) && std::isfinite(min_ls) && sc_ls > 0.0f) {
                            sc = sc_ls;
                            mn_neg = -min_ls;
                        }
                    }
                    scales[j] = sc;
                    mins[j] = mn_neg;
                }
                if (scales[j] > max_scale) max_scale = scales[j];
                if (mins[j] > max_min) max_min = mins[j];
            }

            uint8_t* blk_scales = blk;
            uint8_t* blk_qs = blk + 16;

            uint16_t d16 = 0;
            if (max_scale > 0.0f) {
                const float iscale = 15.0f / max_scale;
                for (int j = 0; j < 16; ++j) {
                    int ls = static_cast<int>(std::lrintf(iscale * scales[j]));
                    blk_scales[j] = static_cast<uint8_t>(std::clamp(ls, 0, 15));
                }
                d16 = f32_to_f16(max_scale / 15.0f);
            } else {
                std::memset(blk_scales, 0, 16);
                d16 = f32_to_f16(0.0f);
            }

            uint16_t dm16 = 0;
            if (max_min > 0.0f) {
                const float iscale = 15.0f / max_min;
                for (int j = 0; j < 16; ++j) {
                    int lm = static_cast<int>(std::lrintf(iscale * mins[j]));
                    blk_scales[j] |= static_cast<uint8_t>(std::clamp(lm, 0, 15) << 4);
                }
                dm16 = f32_to_f16(max_min / 15.0f);
            } else {
                dm16 = f32_to_f16(0.0f);
            }

            std::memcpy(blk + 80, &d16, 2);
            std::memcpy(blk + 82, &dm16, 2);
            const float d_base = f16_to_f32(d16);
            const float dm_base = f16_to_f32(dm16);

            uint8_t L[256];
            for (int j = 0; j < 16; ++j) {
                const float dj = d_base * static_cast<float>(blk_scales[j] & 0x0Fu);
                const float dmj = dm_base * static_cast<float>(blk_scales[j] >> 4);
                const float* xb = x + j * 16;
                uint8_t* lb = L + j * 16;
                if (dj <= 0.0f) {
                    std::memset(lb, 0, 16);
                } else {
                    const float inv_dj = 1.0f / dj;
                    for (int ii = 0; ii < 16; ++ii) {
                        int q = static_cast<int>(std::lrintf((xb[ii] + dmj) * inv_dj));
                        lb[ii] = static_cast<uint8_t>(std::clamp(q, 0, 3));
                    }
                }
            }

            for (int l = 0; l < 32; ++l) {
                blk_qs[l]      = static_cast<uint8_t>(L[l]       | (L[l + 32]  << 2) | (L[l + 64]  << 4) | (L[l + 96]  << 6));
                blk_qs[32 + l] = static_cast<uint8_t>(L[128 + l] | (L[160 + l] << 2) | (L[192 + l] << 4) | (L[224 + l] << 6));
            }
        }
    }
}

void quantize_rows_q3_K_fast(const float* src,
                             uint8_t* dst,
                             size_t n_rows,
                             size_t n_cols) {
    if (n_cols % 256 != 0) {
        throw std::runtime_error("Q3_K quantization requires n_cols divisible by 256");
    }
    if (n_rows == 0 || n_cols == 0) return;

    const size_t nb = n_cols / 256;
    constexpr size_t kBlockBytes = 110; // 32 hmask + 64 qs + 12 scales + 2 d

    for (size_t r = 0; r < n_rows; ++r) {
        const float* x_row = src + r * n_cols;
        uint8_t* y_row = dst + r * nb * kBlockBytes;
        for (size_t i = 0; i < nb; ++i) {
            const float* x = x_row + i * 256;
            uint8_t* blk = y_row + i * kBlockBytes;
            uint8_t* blk_hmask = blk;
            uint8_t* blk_qs = blk + 32;
            uint8_t* blk_scales = blk + 96;

            float scales[16];
            float max_scale = 0.0f;
            float amax = 0.0f;

            for (int j = 0; j < 16; ++j) {
                const float* xb = x + j * 16;
                float a_max = 0.0f;
                float s_max = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const float av = std::fabs(xb[l]);
                    if (av > a_max) {
                        a_max = av;
                        s_max = xb[l];
                    }
                }
                if (a_max == 0.0f) {
                    scales[j] = 0.0f;
                } else {
                    const float iscale = -4.0f / s_max;
                    float sum_xl = 0.0f;
                    float sum_l2 = 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        int q = static_cast<int>(std::lrintf(xb[l] * iscale));
                        q = std::clamp(q, -4, 3);
                        const float fq = static_cast<float>(q);
                        sum_xl += xb[l] * fq;
                        sum_l2 += fq * fq;
                    }
                    scales[j] = (sum_l2 > 0.0f) ? (sum_xl / sum_l2) : (-s_max * 0.25f);
                    const float asc = std::fabs(scales[j]);
                    if (asc > amax) {
                        amax = asc;
                        max_scale = scales[j];
                    }
                }
            }

            std::memset(blk_scales, 0, 12);
            uint16_t d16 = 0;
            if (max_scale != 0.0f) {
                const float iscale = -32.0f / max_scale;
                for (int j = 0; j < 16; ++j) {
                    int8_t l = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(iscale * scales[j])), -32, 31) + 32);
                    if (j < 8) {
                        blk_scales[j] = static_cast<uint8_t>(l & 0x0F);
                    } else {
                        blk_scales[j - 8] |= static_cast<uint8_t>((l & 0x0F) << 4);
                    }
                    const int top2 = (l >> 4) & 0x03;
                    blk_scales[(j % 4) + 8] |= static_cast<uint8_t>(top2 << (2 * (j / 4)));
                }
                d16 = f32_to_f16(1.0f / iscale);
            } else {
                d16 = f32_to_f16(0.0f);
            }
            std::memcpy(blk + 108, &d16, 2);
            const float d_base = f16_to_f32(d16);

            uint8_t L[256];
            for (int j = 0; j < 16; ++j) {
                int sc = (j < 8) ? (blk_scales[j] & 0x0F) : (blk_scales[j - 8] >> 4);
                sc = (sc | (((blk_scales[8 + (j % 4)] >> (2 * (j / 4))) & 0x03) << 4)) - 32;
                const float dj = d_base * static_cast<float>(sc);
                const float* xb = x + j * 16;
                uint8_t* lb = L + j * 16;
                if (dj == 0.0f) {
                    std::memset(lb, 4, 16);
                } else {
                    const float inv_dj = 1.0f / dj;
                    for (int ii = 0; ii < 16; ++ii) {
                        int q = static_cast<int>(std::lrintf(xb[ii] * inv_dj));
                        lb[ii] = static_cast<uint8_t>(std::clamp(q, -4, 3) + 4);
                    }
                }
            }

            std::memset(blk_hmask, 0, 32);
            int m = 0;
            uint8_t hm = 1;
            for (int j = 0; j < 256; ++j) {
                if (L[j] > 3) {
                    blk_hmask[m] |= hm;
                    L[j] -= 4;
                }
                if (++m == 32) {
                    m = 0;
                    hm = static_cast<uint8_t>(hm << 1);
                }
            }

            for (int l = 0; l < 32; ++l) {
                blk_qs[l]      = static_cast<uint8_t>(L[l]       | (L[l + 32]  << 2) | (L[l + 64]  << 4) | (L[l + 96]  << 6));
                blk_qs[32 + l] = static_cast<uint8_t>(L[128 + l] | (L[160 + l] << 2) | (L[192 + l] << 4) | (L[224 + l] << 6));
            }
        }
    }
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
namespace {

struct PhdcHeader {
    char     magic[8];
    uint64_t key_hi;
    uint64_t key_lo;
    uint64_t tensor_count;
    uint64_t index_offset;
    uint64_t total_data_bytes;
    uint8_t  reserved[16];
};
static_assert(sizeof(PhdcHeader) == 64, "PhdcHeader must be 64 bytes");

struct PhdcIndexRec {
    uint64_t name_hash;
    uint32_t ggml_type;
    uint32_t name_len;
    uint64_t byte_size;
    uint64_t data_offset;
};
static_assert(sizeof(PhdcIndexRec) == 32, "PhdcIndexRec must be 32 bytes");

constexpr uint64_t kPhdcDataStart = 4096ULL;

uint64_t phdc_name_hash(std::string_view s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char c : s) {
        h = (h ^ c) * 0x100000001b3ULL;
    }
    return h;
}

struct DenseDiskCache {
    struct WriteEntry {
        std::string name;
        uint32_t    ggml_type = 0;
        uint64_t    byte_size = 0;
        uint64_t    data_offset = 0;
    };

    bool hit = false;
    bool writable = false;
    std::string final_path;
    std::string tmp_path;
    uint64_t key_hi = 0;
    uint64_t key_lo = 0;
    std::unordered_map<std::string, uint64_t> read_offsets;
#if !defined(_WIN32)
    std::unique_ptr<ScopedNoCacheFd> read_fd;
    int write_fd = -1;
#endif
    uint64_t write_cur_off = kPhdcDataStart;
    uint64_t write_total_data = 0;
    uint64_t current_tensor_expected = 0;
    uint64_t current_tensor_written = 0;
    bool current_tensor_skip = false;
    std::vector<WriteEntry> write_entries;
    std::unordered_set<std::string> written_names;
    std::mutex io_mtx;

    ~DenseDiskCache() {
        cleanup_writer();
    }

    void cleanup_writer() {
#if !defined(_WIN32)
        if (write_fd >= 0) {
            ::close(write_fd);
            write_fd = -1;
        }
#endif
        if (!tmp_path.empty()) {
            phollama_unlink(tmp_path.c_str());
            tmp_path.clear();
        }
        writable = false;
    }

#if !defined(_WIN32)
    static bool write_all_fd(int fd, const void* buf, size_t nbytes) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t w = ::write(fd, p + done, nbytes - done);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            done += static_cast<size_t>(w);
        }
        return true;
    }
#endif

    void init(const std::string& path_or_manifest,
              const std::string& arch,
              const std::string& norm_dense_quant,
              const std::vector<VirtualTensorPlan>& plans,
              const std::unordered_map<std::string, const VirtualTensorPlan*>& plan_by_name,
              size_t dense_quant_tensor_total,
              uint64_t dense_quant_dst_total,
              uint64_t imatrix_fingerprint = 0) {
#if defined(_WIN32)
        (void) path_or_manifest;
        (void) arch;
        (void) norm_dense_quant;
        (void) plans;
        (void) plan_by_name;
        (void) dense_quant_tensor_total;
        (void) dense_quant_dst_total;
        (void) imatrix_fingerprint;
        return;
#else
        if (dense_quant_tensor_total == 0 || dense_quant_dst_total == 0) {
            return;
        }
        if (const char* env_dc = std::getenv("PHOLLAMA_DENSE_CACHE")) {
            if (env_dc[0] != '\0' && std::atoi(env_dc) == 0) {
                return;
            }
        }

        std::string source_cache_anchor;
        if (is_regular_file(path_or_manifest) && !ends_with(path_or_manifest, ".safetensors")) {
            OllamaManifestInfo mi;
            if (parse_ollama_manifest(path_or_manifest, mi, nullptr)) {
                source_cache_anchor = mi.store_root;
            }
        } else {
            source_cache_anchor = is_dir(path_or_manifest) ? path_or_manifest : parent_path(path_or_manifest);
        }

        CacheKeyHasher hasher;
        hasher.feed_str("PHDC_V1");
        hasher.feed_str(norm_dense_quant);
        hasher.feed_str(arch);
        if (imatrix_fingerprint != 0) {
            hasher.feed_str("IMAT");
            hasher.feed_u64(imatrix_fingerprint);
        }

        std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> file_meta_cache;
        auto feed_file_ref = [&](const std::string& fpath) {
            hasher.feed_str(base_name(fpath));
            auto it = file_meta_cache.find(fpath);
            if (it == file_meta_cache.end()) {
                PhollamaStat st{};
                std::pair<uint64_t, uint64_t> meta{0, 0};
                if (phollama_stat(fpath.c_str(), &st) == 0) {
                    meta.first = static_cast<uint64_t>(st.st_size);
                    meta.second = static_cast<uint64_t>(st.st_mtime);
                }
                it = file_meta_cache.emplace(fpath, meta).first;
            }
            hasher.feed_u64(it->second.first);
            hasher.feed_u64(it->second.second);
        };
        auto feed_bundle_ref = [&](const StQuantBundle& b) {
            hasher.feed_str(b.quant_type);
            hasher.feed_str(b.weight.dtype);
            feed_file_ref(b.weight.file_path);
            hasher.feed_u64(b.weight.data_start);
            hasher.feed_u64(b.weight.offset_begin);
            hasher.feed_u64(b.weight.offset_end);
            hasher.feed_u64(b.has_scale ? 1ULL : 0ULL);
            if (b.has_scale) {
                feed_file_ref(b.scale.file_path);
                hasher.feed_u64(b.scale.data_start);
                hasher.feed_u64(b.scale.offset_begin);
                hasher.feed_u64(b.scale.offset_end);
            }
            hasher.feed_u64(b.has_global_scale ? 1ULL : 0ULL);
            if (b.has_global_scale) {
                hasher.feed_u64(b.global_scale.offset_begin);
                hasher.feed_u64(b.global_scale.offset_end);
            }
        };

        for (const auto& p : plans) {
            if (p.xform != TensorTransform::QuantizeDense) continue;
            hasher.feed_str(p.gguf_name);
            hasher.feed_u64(p.ggml_type);
            hasher.feed_u64(p.byte_size);
            hasher.feed_u64(static_cast<uint64_t>(p.pre_xform));
            hasher.feed_u64(p.gguf_dims.size());
            for (uint64_t d : p.gguf_dims) hasher.feed_u64(d);
            feed_bundle_ref(p.bundle);
            if (p.pre_xform == TensorTransform::ConcatColsBF16 ||
                p.pre_xform == TensorTransform::ConcatRows) {
                feed_bundle_ref(p.bundle_b);
            }
        }

        key_hi = hasher.h1();
        key_lo = hasher.h2();
        const std::string fname = "dense-" + sanitize_cache_name(norm_dense_quant) + "-" + hasher.hex() + ".phdc";

        std::vector<std::string> dir_candidates;
        if (const char* env_dir = std::getenv("PHOLLAMA_DENSE_CACHE_DIR")) {
            if (env_dir[0] != '\0') {
                dir_candidates.emplace_back(env_dir);
            }
        }
        if (dir_candidates.empty()) {
            if (!source_cache_anchor.empty()) {
                dir_candidates.push_back(join_path(source_cache_anchor, ".phollama-cache/dense"));
            }
            if (const char* home = std::getenv("HOME")) {
                if (home[0] != '\0') {
                    dir_candidates.push_back(join_path(home, ".cache/phollama/dense"));
                }
            }
        }

        // First check if a valid cache file already exists in any candidate directory.
        for (const auto& dir : dir_candidates) {
            const std::string cand = join_path(dir, fname);
            uint64_t fsz = 0;
            if (!is_regular_file(cand, &fsz) || fsz < kPhdcDataStart + sizeof(PhdcIndexRec)) {
                continue;
            }
            if (try_open_hit(cand, fsz, plan_by_name, dense_quant_tensor_total, dense_quant_dst_total)) {
                final_path = cand;
                hit = true;
                return;
            }
        }

        // Otherwise open a temporary cache writer in the first writable directory approved by the disk cache guard.
        const DiskCachePolicy policy = effective_disk_cache_policy();
        const bool source_on_system = !source_cache_anchor.empty() && is_system_volume_path(source_cache_anchor);
        const uint64_t est_bytes = kPhdcDataStart + dense_quant_dst_total +
                                   dense_quant_tensor_total * (sizeof(PhdcIndexRec) + 64ULL);
        for (size_t di = 0; di < dir_candidates.size(); ++di) {
            const std::string& dir = dir_candidates[di];
            if (!mkdir_p(dir)) continue;
            CacheWriteRequest req;
            req.cache_kind = "Dense quantized weight cache (.phdc)";
            req.target_dir = dir;
            req.target_filename = fname;
            req.estimated_bytes = est_bytes;
            req.is_auto_tier_or_fallback = (di > 0 && !source_on_system && is_system_volume_path(dir));
            req.skip_hint = "Skip disk cache and quantize dense weights in memory (no disk space used).";
            const CacheWriteDecision dec = evaluate_disk_cache_write(req, &policy);
            if (dec.verdict != CacheWriteVerdict::Allow) {
                if (dec.verdict == CacheWriteVerdict::Declined && req.is_auto_tier_or_fallback) {
                    break;
                }
                continue;
            }
            const std::string cand = join_path(dir, fname);
            const std::string tmp = cand + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
            int fd = ::open(tmp.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            if (fd < 0) continue;
#ifdef F_NOCACHE
            (void)::fcntl(fd, F_NOCACHE, 1);
#endif
            std::vector<uint8_t> zeros(kPhdcDataStart, 0);
            if (!write_all_fd(fd, zeros.data(), zeros.size())) {
                ::close(fd);
                ::unlink(tmp.c_str());
                continue;
            }
            final_path = cand;
            tmp_path = tmp;
            write_fd = fd;
            write_cur_off = kPhdcDataStart;
            write_total_data = 0;
            write_entries.reserve(dense_quant_tensor_total);
            writable = true;
            return;
        }
#endif
    }

    bool try_open_hit(const std::string& path,
                      uint64_t file_size,
                      const std::unordered_map<std::string, const VirtualTensorPlan*>& plan_by_name,
                      size_t dense_quant_tensor_total,
                      uint64_t dense_quant_dst_total) {
#if defined(_WIN32)
        (void) path; (void) file_size; (void) plan_by_name;
        (void) dense_quant_tensor_total; (void) dense_quant_dst_total;
        return false;
#else
        try {
            auto fd = std::make_unique<ScopedNoCacheFd>(path);
            PhdcHeader hdr{};
            fd->pread_exact(0, &hdr, sizeof(hdr));
            if (std::memcmp(hdr.magic, "PHDC0001", 8) != 0) return false;
            if (hdr.key_hi != key_hi || hdr.key_lo != key_lo) return false;
            if (hdr.tensor_count == 0 || hdr.tensor_count > dense_quant_tensor_total) return false;
            if (hdr.total_data_bytes == 0 || hdr.total_data_bytes > dense_quant_dst_total) return false;
            if (hdr.index_offset != kPhdcDataStart + hdr.total_data_bytes) return false;
            if (hdr.index_offset >= file_size) return false;

            const size_t idx_bytes = static_cast<size_t>(file_size - hdr.index_offset);
            const size_t min_idx_bytes = hdr.tensor_count * sizeof(PhdcIndexRec);
            if (idx_bytes < min_idx_bytes) return false;

            std::vector<uint8_t> idx_buf(idx_bytes);
            fd->pread_exact(hdr.index_offset, idx_buf.data(), idx_bytes);

            std::unordered_map<std::string, uint64_t> offsets;
            offsets.reserve(hdr.tensor_count);
            size_t pos = 0;
            for (size_t i = 0; i < hdr.tensor_count; ++i) {
                if (pos + sizeof(PhdcIndexRec) > idx_bytes) return false;
                PhdcIndexRec rec{};
                std::memcpy(&rec, idx_buf.data() + pos, sizeof(rec));
                pos += sizeof(rec);
                if (rec.name_len == 0 || pos + rec.name_len > idx_bytes) return false;
                std::string name(reinterpret_cast<const char*>(idx_buf.data() + pos), rec.name_len);
                pos += rec.name_len;

                if (phdc_name_hash(name) != rec.name_hash) return false;
                if (rec.data_offset < kPhdcDataStart ||
                    rec.data_offset + rec.byte_size > hdr.index_offset) {
                    return false;
                }
                auto pit = plan_by_name.find(name);
                if (pit == plan_by_name.end()) return false;
                const VirtualTensorPlan* plan = pit->second;
                if (plan->xform != TensorTransform::QuantizeDense ||
                    plan->ggml_type != rec.ggml_type ||
                    plan->byte_size != rec.byte_size) {
                    return false;
                }
                if (!offsets.emplace(std::move(name), rec.data_offset).second) return false;
            }
            if (offsets.size() != hdr.tensor_count) return false;
            read_offsets = std::move(offsets);
            read_fd = std::move(fd);
            return true;
        } catch (...) {
            return false;
        }
#endif
    }

    bool has_tensor(const std::string& name) const {
        return hit && read_offsets.find(name) != read_offsets.end();
    }

    void stream_hit(const std::string& name, struct ggml_tensor* t, size_t nbytes) {
#if defined(_WIN32)
        (void) name; (void) t; (void) nbytes;
#else
        if (!hit || !read_fd) {
            throw std::runtime_error("Dense cache stream_hit called without active hit fd");
        }
        auto it = read_offsets.find(name);
        if (it == read_offsets.end()) {
            throw std::runtime_error("Dense cache missing entry for: " + name);
        }
        if (ggml_nbytes(t) != nbytes) {
            throw std::runtime_error("Dense cache tensor size mismatch for: " + name);
        }
        const uint64_t base_off = it->second;
        constexpr size_t kChunk = 4ULL * 1024ULL * 1024ULL;
        std::vector<uint8_t> buf(std::min<size_t>(kChunk, std::max<size_t>(1, nbytes)));
        size_t done = 0;
        while (done < nbytes) {
            const size_t cur = std::min<size_t>(kChunk, nbytes - done);
            read_fd->pread_exact(base_off + static_cast<uint64_t>(done), buf.data(), cur);
            ggml_backend_tensor_set(t, buf.data(), done, cur);
            done += cur;
        }
#endif
    }

    void begin_tensor(const std::string& name, uint32_t ggml_type, uint64_t byte_size) {
#if !defined(_WIN32)
        if (!writable || write_fd < 0) return;
        std::lock_guard<std::mutex> lk(io_mtx);
        if (written_names.find(name) != written_names.end()) {
            current_tensor_skip = true;
            return;
        }
        current_tensor_skip = false;
        written_names.insert(name);
        write_entries.push_back({ name, ggml_type, byte_size, write_cur_off });
        current_tensor_expected = byte_size;
        current_tensor_written = 0;
#else
        (void) name; (void) ggml_type; (void) byte_size;
#endif
    }

    void write_bytes(const void* data, size_t nbytes) {
#if !defined(_WIN32)
        if (!writable || write_fd < 0 || nbytes == 0 || current_tensor_skip) return;
        std::lock_guard<std::mutex> lk(io_mtx);
        if (!write_all_fd(write_fd, data, nbytes)) {
            std::fprintf(stderr, "[phollama] Dense cache: write failed, disabling cache save\n");
            cleanup_writer();
            return;
        }
        write_cur_off += static_cast<uint64_t>(nbytes);
        write_total_data += static_cast<uint64_t>(nbytes);
        current_tensor_written += static_cast<uint64_t>(nbytes);
#else
        (void) data; (void) nbytes;
#endif
    }

    void end_tensor() {
#if !defined(_WIN32)
        if (!writable || write_fd < 0) return;
        std::lock_guard<std::mutex> lk(io_mtx);
        if (current_tensor_skip) {
            current_tensor_skip = false;
            return;
        }
        if (current_tensor_written != current_tensor_expected) {
            std::fprintf(stderr,
                         "[phollama] Dense cache: tensor size mismatch (%llu vs %llu), disabling cache save\n",
                         static_cast<unsigned long long>(current_tensor_written),
                         static_cast<unsigned long long>(current_tensor_expected));
            cleanup_writer();
        }
#endif
    }

    bool commit(size_t dense_done, size_t dense_total, uint64_t expected_data_bytes) {
#if defined(_WIN32)
        (void) dense_done; (void) dense_total; (void) expected_data_bytes;
        return false;
#else
        if (!writable || write_fd < 0) return false;
        (void) dense_total;
        if (dense_done == 0 || write_entries.empty() || dense_done != write_entries.size() ||
            write_total_data == 0 || write_total_data > expected_data_bytes) {
            std::fprintf(stderr,
                         "[phollama] Dense cache: commit skipped (done=%zu entries=%zu bytes=%llu expected=%llu)\n",
                         dense_done, write_entries.size(),
                         static_cast<unsigned long long>(write_total_data),
                         static_cast<unsigned long long>(expected_data_bytes));
            cleanup_writer();
            return false;
        }
        const uint64_t index_offset = write_cur_off;
        for (const auto& e : write_entries) {
            PhdcIndexRec rec{};
            rec.name_hash = phdc_name_hash(e.name);
            rec.ggml_type = e.ggml_type;
            rec.name_len = static_cast<uint32_t>(e.name.size());
            rec.byte_size = e.byte_size;
            rec.data_offset = e.data_offset;
            if (!write_all_fd(write_fd, &rec, sizeof(rec)) ||
                !write_all_fd(write_fd, e.name.data(), e.name.size())) {
                cleanup_writer();
                return false;
            }
        }
        PhdcHeader hdr{};
        std::memcpy(hdr.magic, "PHDC0001", 8);
        hdr.key_hi = key_hi;
        hdr.key_lo = key_lo;
        hdr.tensor_count = write_entries.size();
        hdr.index_offset = index_offset;
        hdr.total_data_bytes = write_total_data;
        if (::lseek(write_fd, 0, SEEK_SET) != 0 ||
            !write_all_fd(write_fd, &hdr, sizeof(hdr))) {
            cleanup_writer();
            return false;
        }
        ::close(write_fd);
        write_fd = -1;
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            tmp_path.clear();
            writable = false;
            return false;
        }
        tmp_path.clear();
        writable = false;
        return true;
#endif
    }
};

int32_t parse_blk_layer_idx(std::string_view gguf_name) {
    if (!starts_with(gguf_name, "blk.")) return -1;
    const size_t dot = gguf_name.find('.', 4);
    if (dot == std::string_view::npos || dot == 4) return -1;
    int32_t val = 0;
    for (size_t i = 4; i < dot; ++i) {
        const char c = gguf_name[i];
        if (c < '0' || c > '9') return -1;
        val = val * 10 + (c - '0');
    }
    return val;
}

std::vector<uint8_t> detect_full_attn_layers(const LoadedSourceModel& src, size_t n_layers) {
    std::vector<uint8_t> flags(n_layers, 0);
    if (n_layers == 0) return flags;

    const JsonValue& lt = src.text_config.at_or_null("layer_types").is_array()
        ? src.text_config.at_or_null("layer_types")
        : src.config.at_or_null("layer_types");
    if (lt.is_array() && !lt.as_array().empty()) {
        const auto& arr = lt.as_array();
        for (size_t i = 0; i < std::min(n_layers, arr.size()); ++i) {
            const std::string t = ascii_lower(arr[i].as_string());
            if (t == "full_attention" || t == "attention" || t == "global_attention") {
                flags[i] = 1;
            }
        }
        return flags;
    }

    const std::string pat = src.config.at_or_null("hybrid_layer_pattern").as_string();
    if (!pat.empty()) {
        size_t bid = 0;
        size_t i = 0;
        while (i < pat.size() && bid < n_layers) {
            const char c = pat[i++];
            if (i < pat.size() && (pat[i] == '-' || pat[i] == 'E')) {
                ++i;
            }
            if (c == '*') flags[bid] = 1;
            ++bid;
        }
        return flags;
    }

    const int64_t fai = get_hparam_int(src, {"full_attention_interval"}, 0);
    if (fai > 0) {
        for (size_t i = 0; i < n_layers; ++i) {
            if (((i + 1) % static_cast<size_t>(fai)) == 0) flags[i] = 1;
        }
    }
    return flags;
}

double apply_sensitivity_mixed_moe_allocation(
    std::vector<VirtualTensorPlan>& plans,
    const LoadedSourceModel& src,
    const ImatrixBundle& imatrix,
    float moe_target_bpw,
    bool verbose) {
    std::vector<size_t> plan_indices;
    std::vector<MoeTensorAllocSpec> specs;
    int32_t max_layer = -1;

    for (size_t i = 0; i < plans.size(); ++i) {
        const auto& p = plans[i];
        if (p.is_mtp) continue;
        if (p.xform != TensorTransform::QuantizeMoeExperts &&
            p.xform != TensorTransform::ExternalMoeMxfp4) {
            continue;
        }
        if (p.gguf_dims.size() < 2 || p.gguf_dims[0] == 0) continue;

        MoeProjRole role = MoeProjRole::Gate;
        if (ends_with(p.gguf_name, "ffn_down_exps.weight")) {
            role = MoeProjRole::Down;
        } else if (ends_with(p.gguf_name, "ffn_gate_up_exps.weight")) {
            role = MoeProjRole::GateUp;
        } else if (ends_with(p.gguf_name, "ffn_up_exps.weight")) {
            role = MoeProjRole::Up;
        } else if (ends_with(p.gguf_name, "ffn_gate_exps.weight")) {
            role = MoeProjRole::Gate;
        }

        const int32_t il = parse_blk_layer_idx(p.gguf_name);
        if (il > max_layer) max_layer = il;

        uint64_t n_elems = 1;
        for (uint64_t d : p.gguf_dims) n_elems *= d;
        const size_t n_cols = static_cast<size_t>(p.gguf_dims[0]);
        const size_t n_rows_total = static_cast<size_t>(n_elems / n_cols);

        MoeTensorAllocSpec sp;
        sp.gguf_name = p.gguf_name;
        sp.layer_idx = (il >= 0) ? il : 0;
        sp.n_layers = 1;
        sp.role = role;
        sp.n_elements = n_elems;
        sp.n_cols = n_cols;
        sp.n_rows_total = n_rows_total;

        plan_indices.push_back(i);
        specs.push_back(std::move(sp));
    }

    if (specs.empty()) return 0.0;

    const int32_t n_layers = std::max<int32_t>(1, max_layer + 1);
    const std::vector<uint8_t> full_attn = detect_full_attn_layers(src, static_cast<size_t>(n_layers));
    for (auto& sp : specs) {
        sp.n_layers = n_layers;
        if (sp.layer_idx >= 0 && static_cast<size_t>(sp.layer_idx) < full_attn.size()) {
            sp.is_full_attn_layer = (full_attn[static_cast<size_t>(sp.layer_idx)] != 0);
        }
    }

    const bool has_cal = (imatrix.source_kind == ImatrixSourceKind::ExternalGguf ||
                          imatrix.source_kind == ImatrixSourceKind::ExternalDat) &&
                         !imatrix.entries.empty();
    const double target_bpw = (moe_target_bpw > 0.0f)
        ? static_cast<double>(moe_target_bpw)
        : (has_cal ? 3.0625 : 3.25);

    const MoeMixedAllocResult alloc = allocate_sensitivity_mixed_moe_types(specs, imatrix, target_bpw);
    for (size_t k = 0; k < plan_indices.size(); ++k) {
        VirtualTensorPlan& p = plans[plan_indices[k]];
        p.ggml_type = alloc.assigned_ggml_types[k];
        const size_t n_cols = static_cast<size_t>(p.gguf_dims[0]);
        size_t n_rows_total = 1;
        for (size_t d = 1; d < p.gguf_dims.size(); ++d) {
            n_rows_total *= static_cast<size_t>(p.gguf_dims[d]);
        }
        p.byte_size = static_cast<uint64_t>(n_rows_total) * ggml_row_bytes(p.ggml_type, n_cols);
    }

    std::string dist;
    for (const auto& [qt, cnt] : alloc.type_counts) {
        if (!dist.empty()) dist += ", ";
        const char* tname = ggml_type_name(static_cast<enum ggml_type>(qt));
        dist += std::string(tname ? tname : "?") + "=" + std::to_string(cnt);
    }
    std::fprintf(stderr,
                 "[phollama] MoE mixed allocation (%s, target %.2f -> actual %.2f bpw, %zu tensors): %s\n",
                 imatrix.has_profile ? imatrix.profile.profile_id.c_str() : "generic-moe",
                 target_bpw,
                 alloc.effective_bpw,
                 specs.size(),
                 dist.c_str());
    if (verbose) {
        for (size_t k = 0; k < std::min<size_t>(plan_indices.size(), 12); ++k) {
            const auto& p = plans[plan_indices[k]];
            std::fprintf(stderr, "  [mixed] %-38s score=%.3f type=%s\n",
                         p.gguf_name.c_str(),
                         alloc.sensitivity_scores[k],
                         ggml_type_name(static_cast<enum ggml_type>(p.ggml_type)));
        }
    }
    std::fflush(stderr);
    return alloc.effective_bpw;
}

NativeSafeTensorsLoadResult load_native_plans_with_llama(
    const std::string& path_or_manifest,
    const LoadedSourceModel& src,
    std::string arch,
    struct gguf_context* gctx,
    const std::vector<VirtualTensorPlan>& plans,
    const llama_model_params& mparams,
    bool verbose,
    const std::string& norm_moe_quant,
    const std::string& norm_dense_quant,
    LoadPhaseProgress* pre_prog = nullptr,
    const ImatrixBundle* imatrix = nullptr,
    double moe_effective_bpw = 0.0) {
    std::unordered_map<std::string, const VirtualTensorPlan*> plan_by_name;
    plan_by_name.reserve(plans.size());
    size_t moe_quant_tensor_total = 0;
    uint64_t moe_quant_src_total = 0;
    uint64_t moe_quant_dst_total = 0;
    size_t dense_quant_tensor_total = 0;
    uint64_t dense_quant_src_total = 0;
    uint64_t dense_quant_dst_total = 0;
    uint64_t load_dst_total = 0;
    for (const auto& p : plans) {
        plan_by_name[p.gguf_name] = &p;
        if (p.xform != TensorTransform::ConcatShardsQ4_0 &&
            p.xform != TensorTransform::ExternalMoeMxfp4) {
            load_dst_total += p.byte_size;
        }
        if (p.xform == TensorTransform::QuantizeMoeExperts) {
            ++moe_quant_tensor_total;
            moe_quant_src_total += (p.bundle.weight.offset_end - p.bundle.weight.offset_begin);
            if (p.bundle.has_scale) {
                moe_quant_src_total += (p.bundle.scale.offset_end - p.bundle.scale.offset_begin);
            }
            moe_quant_dst_total += p.byte_size;
        } else if (p.xform == TensorTransform::QuantizeDense) {
            ++dense_quant_tensor_total;
            dense_quant_src_total += (p.bundle.weight.offset_end - p.bundle.weight.offset_begin);
            if (p.bundle.has_scale) {
                dense_quant_src_total += (p.bundle.scale.offset_end - p.bundle.scale.offset_begin);
            }
            if (p.pre_xform == TensorTransform::ConcatColsBF16 ||
                p.pre_xform == TensorTransform::ConcatRows) {
                dense_quant_src_total += (p.bundle_b.weight.offset_end - p.bundle_b.weight.offset_begin);
                if (p.bundle_b.has_scale) {
                    dense_quant_src_total += (p.bundle_b.scale.offset_end - p.bundle_b.scale.offset_begin);
                }
            }
            dense_quant_dst_total += p.byte_size;
        }
    }

    std::vector<llama_external_tensor_source> sources;
    sources.reserve(plans.size());
    std::vector<std::vector<llama_external_shard_source>> shard_storage;
    shard_storage.reserve(plans.size());
    std::vector<std::vector<llama_external_expert_source>> expert_storage;
    expert_storage.reserve(plans.size());
    std::vector<std::vector<float>> imatrix_storage;
    imatrix_storage.reserve(plans.size());
    size_t ext_imatrix_matched = 0;
    size_t ext_imatrix_per_exp = 0;
    size_t ext_imatrix_shared = 0;
    struct PendingGScale {
        std::string file_path;
        uint64_t    offset = 0;
        size_t      source_idx = 0;
        size_t      shard_group_idx = SIZE_MAX;
        size_t      shard_idx = 0;
    };
    std::vector<PendingGScale> pending_gscales;
    std::vector<float> scalar_one_storage;
    uint64_t trunk_n_elements = 0;
    uint64_t trunk_n_bytes = 0;

    for (const auto& p : plans) {
        llama_external_tensor_source es{};
        es.name = p.gguf_name.c_str();
        es.type = static_cast<ggml_type>(p.ggml_type);
        es.n_dims = static_cast<int32_t>(std::min<size_t>(4, p.gguf_dims.size()));
        for (int i = 0; i < 4; ++i) {
            es.ne[i] = (i < es.n_dims) ? static_cast<int64_t>(p.gguf_dims[static_cast<size_t>(i)]) : 1;
        }

        if (p.xform == TensorTransform::ExternalMoeMxfp4) {
            std::vector<llama_external_expert_source> ext_exps;
            ext_exps.reserve(p.experts.size());
            for (const auto& eb : p.experts) {
                llama_external_expert_source e{};
                e.weight_file = eb.weight.file_path.c_str();
                e.weight_offset = eb.weight.data_start + eb.weight.offset_begin;
                e.weight_nbytes = eb.weight.offset_end - eb.weight.offset_begin;
                if (eb.has_scale) {
                    e.scale_file = eb.scale.file_path.c_str();
                    e.scale_offset = eb.scale.data_start + eb.scale.offset_begin;
                    e.scale_nbytes = eb.scale.offset_end - eb.scale.offset_begin;
                }
                if (eb.has_bias) {
                    e.bias_file = eb.bias.file_path.c_str();
                    e.bias_offset = eb.bias.data_start + eb.bias.offset_begin;
                    e.bias_nbytes = eb.bias.offset_end - eb.bias.offset_begin;
                    e.mlx_scale_dtype = (eb.scale.dtype == "F16") ? 2u : ((eb.scale.dtype == "F32") ? 3u : 1u);
                    e.mlx_group_size = (eb.group_size > 0) ? eb.group_size : 64u;
                }
                ext_exps.push_back(e);
            }
            if (!p.is_mtp) {
                trunk_n_elements += static_cast<uint64_t>(es.ne[0]) * static_cast<uint64_t>(es.ne[1]) *
                                    static_cast<uint64_t>(es.ne[2]) * static_cast<uint64_t>(es.ne[3]);
                trunk_n_bytes += p.byte_size;
            }
            expert_storage.push_back(std::move(ext_exps));
            es.n_experts = expert_storage.back().size();
            es.experts = expert_storage.back().data();
            if (imatrix && !imatrix->entries.empty() && !p.gguf_dims.empty()) {
                const size_t n_cols = static_cast<size_t>(p.gguf_dims[0]);
                const size_t n_exp = expert_storage.back().size();
                std::vector<float> tmp_scratch;
                bool is_pe = false;
                if (const float* p0 = lookup_imatrix_tensor(*imatrix, p.gguf_name, n_cols, n_exp, 0, tmp_scratch, &is_pe)) {
                    (void)p0;
                    std::vector<float> packed;
                    if (is_pe) {
                        packed.resize(n_exp * n_cols);
                        for (size_t e = 0; e < n_exp; ++e) {
                            const float* pe_ptr = lookup_imatrix_tensor(*imatrix, p.gguf_name, n_cols, n_exp, e, tmp_scratch, nullptr);
                            if (pe_ptr) {
                                std::memcpy(packed.data() + e * n_cols, pe_ptr, n_cols * sizeof(float));
                            } else {
                                std::fill_n(packed.data() + e * n_cols, n_cols, 1.0f);
                            }
                        }
                        ++ext_imatrix_per_exp;
                    } else {
                        packed.assign(p0, p0 + n_cols);
                        ++ext_imatrix_shared;
                    }
                    ++ext_imatrix_matched;
                    imatrix_storage.push_back(std::move(packed));
                    es.imatrix = imatrix_storage.back().data();
                    es.imatrix_nfloats = imatrix_storage.back().size();
                    es.imatrix_hash = imatrix->fingerprint_u64;
                }
            }
            sources.push_back(es);
            continue;
        }

        if (p.xform == TensorTransform::ConcatShardsQ4_0) {
            std::vector<llama_external_shard_source> ext_shards;
            ext_shards.reserve(p.shards.size());
            const size_t sg_idx = shard_storage.size();
            int64_t cur_row = 0;
            for (const auto& sh : p.shards) {
                llama_external_shard_source s{};
                s.row_start = cur_row;
                s.row_count = sh.weight.shape.empty() ? 0 : sh.weight.shape[0];
                if (sh.quant_type == "nvfp4") s.type = GGML_TYPE_MLX_NVFP4;
                else if (sh.quant_type == "mxfp8" || sh.quant_type == "fp8_e8m0_row") s.type = GGML_TYPE_MLX_MXFP8;
                else if (sh.weight.dtype == "F16") s.type = GGML_TYPE_F16;
                else if (sh.weight.dtype == "F32") s.type = GGML_TYPE_F32;
                else s.type = GGML_TYPE_BF16;

                s.weight_file = sh.weight.file_path.c_str();
                s.weight_offset = sh.weight.data_start + sh.weight.offset_begin;
                if (sh.has_scale &&
                    (sh.quant_type == "nvfp4" || sh.quant_type == "mxfp8" || sh.quant_type == "fp8_e8m0_row")) {
                    s.scale_file = sh.scale.file_path.c_str();
                    s.scale_offset = sh.scale.data_start + sh.scale.offset_begin;
                }
                s.global_scale = 1.0f;
                if (sh.has_global_scale && (sh.global_scale.offset_end - sh.global_scale.offset_begin) >= 4) {
                    pending_gscales.push_back({
                        sh.global_scale.file_path,
                        sh.global_scale.data_start + sh.global_scale.offset_begin,
                        0, sg_idx, ext_shards.size()
                    });
                }
                if (!p.is_mtp) {
                    const size_t sh_w_row = ggml_row_bytes(static_cast<uint32_t>(s.type), static_cast<size_t>(es.ne[0]));
                    size_t sh_s_row = 0;
                    if (s.scale_file != nullptr && s.scale_file[0] != '\0') {
                        if (s.type == GGML_TYPE_MLX_NVFP4) sh_s_row = static_cast<size_t>(es.ne[0]) >> 4;
                        else if (s.type == GGML_TYPE_MLX_MXFP8) sh_s_row = static_cast<size_t>(es.ne[0]) >> 5;
                    }
                    trunk_n_bytes += static_cast<uint64_t>(s.row_count) * (sh_w_row + sh_s_row);
                }
                cur_row += s.row_count;
                ext_shards.push_back(s);
            }
            if (!p.is_mtp) {
                trunk_n_elements += static_cast<uint64_t>(es.ne[0]) * static_cast<uint64_t>(es.ne[1]) *
                                    static_cast<uint64_t>(es.ne[2]) * static_cast<uint64_t>(es.ne[3]);
            }
            shard_storage.push_back(std::move(ext_shards));
            es.n_shards = shard_storage.back().size();
            es.shards = shard_storage.back().data();
            sources.push_back(es);
            continue;
        }

        const size_t n_cols = static_cast<size_t>(p.gguf_dims.empty() ? 1 : p.gguf_dims[0]);
        size_t n_rows = 1;
        for (size_t i = 1; i < p.gguf_dims.size(); ++i) {
            n_rows *= static_cast<size_t>(p.gguf_dims[i]);
        }

        if (p.xform == TensorTransform::MlxScaleTensor) {
            if (p.bundle.has_global_scale && p.bundle.global_scale.dtype == "F32" &&
                (p.bundle.global_scale.offset_end - p.bundle.global_scale.offset_begin) >= p.byte_size) {
                es.weight_file = p.bundle.global_scale.file_path.c_str();
                es.weight_offset = p.bundle.global_scale.data_start + p.bundle.global_scale.offset_begin;
                es.weight_nbytes = p.byte_size;
            }
            if (!p.is_mtp) {
                trunk_n_elements += static_cast<uint64_t>(es.ne[0]) * static_cast<uint64_t>(es.ne[1]) *
                                    static_cast<uint64_t>(es.ne[2]) * static_cast<uint64_t>(es.ne[3]);
                trunk_n_bytes += p.byte_size + es.scale_nbytes;
            }
            sources.push_back(es);
            continue;
        }

        const bool direct_xform =
            (p.xform == TensorTransform::None ||
             p.xform == TensorTransform::SqueezeTo2D ||
             p.xform == TensorTransform::SplitRowRange);
        const size_t row_begin = (p.xform == TensorTransform::SplitRowRange) ? p.split_row_begin : 0;

        if (direct_xform &&
            ((p.ggml_type == kGgmlTypeMlxNvfp4 && p.bundle.quant_type == "nvfp4") ||
             (p.ggml_type == kGgmlTypeMlxMxfp8 && p.bundle.quant_type == "mxfp8"))) {
            const size_t w_row = ggml_row_bytes(p.ggml_type, n_cols);
            const size_t s_row = (p.ggml_type == kGgmlTypeMlxNvfp4) ? (n_cols / 16) : (n_cols / 32);
            es.weight_file = p.bundle.weight.file_path.c_str();
            es.weight_offset = p.bundle.weight.data_start + p.bundle.weight.offset_begin +
                               static_cast<uint64_t>(row_begin) * w_row;
            es.weight_nbytes = static_cast<uint64_t>(n_rows) * w_row;
            es.scale_file = p.bundle.scale.file_path.c_str();
            es.scale_offset = p.bundle.scale.data_start + p.bundle.scale.offset_begin +
                              static_cast<uint64_t>(row_begin) * s_row;
            es.scale_nbytes = static_cast<uint64_t>(n_rows) * s_row;
            if (p.ggml_type == kGgmlTypeMlxNvfp4) {
                es.global_scale = 1.0f;
                if (p.bundle.has_global_scale &&
                    (p.bundle.global_scale.offset_end - p.bundle.global_scale.offset_begin) == 4) {
                    pending_gscales.push_back({
                        p.bundle.global_scale.file_path,
                        p.bundle.global_scale.data_start + p.bundle.global_scale.offset_begin,
                        sources.size(), SIZE_MAX, 0
                    });
                }
            }
        } else if (direct_xform && p.bundle.quant_type.empty() &&
                   ((p.ggml_type == kGgmlTypeF32  && p.bundle.weight.dtype == "F32")  ||
                    (p.ggml_type == kGgmlTypeBF16 && p.bundle.weight.dtype == "BF16") ||
                    (p.ggml_type == kGgmlTypeF16  && p.bundle.weight.dtype == "F16"))) {
            const size_t w_row = ggml_row_bytes(p.ggml_type, n_cols);
            es.weight_file = p.bundle.weight.file_path.c_str();
            es.weight_offset = p.bundle.weight.data_start + p.bundle.weight.offset_begin +
                               static_cast<uint64_t>(row_begin) * w_row;
            es.weight_nbytes = static_cast<uint64_t>(n_rows) * w_row;
        }
        if (!p.is_mtp) {
            trunk_n_elements += static_cast<uint64_t>(es.ne[0]) * static_cast<uint64_t>(es.ne[1]) *
                                static_cast<uint64_t>(es.ne[2]) * static_cast<uint64_t>(es.ne[3]);
            trunk_n_bytes += p.byte_size + es.scale_nbytes;
        }
        sources.push_back(es);
    }

    if (!pending_gscales.empty()) {
        std::vector<float> vals(pending_gscales.size(), 1.0f);
        if (pending_gscales.size() > 8) {
            const size_t n_threads = std::min<size_t>(8, std::max<size_t>(1, std::thread::hardware_concurrency()));
            std::atomic<size_t> next_gs{0};
            std::exception_ptr first_err;
            std::mutex err_mtx;
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t wi = 0; wi < n_threads; ++wi) {
                workers.emplace_back([&]() {
                    try {
                        while (true) {
                            const size_t k = next_gs.fetch_add(1, std::memory_order_relaxed);
                            if (k >= pending_gscales.size()) break;
                            read_file_slice(pending_gscales[k].file_path, pending_gscales[k].offset, &vals[k], 4);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (!first_err) first_err = std::current_exception();
                    }
                });
            }
            for (auto& th : workers) th.join();
            if (first_err) std::rethrow_exception(first_err);
        } else {
            for (size_t k = 0; k < pending_gscales.size(); ++k) {
                read_file_slice(pending_gscales[k].file_path, pending_gscales[k].offset, &vals[k], 4);
            }
        }
        for (size_t k = 0; k < pending_gscales.size(); ++k) {
            const auto& pg = pending_gscales[k];
            if (pg.shard_group_idx != SIZE_MAX) {
                shard_storage[pg.shard_group_idx][pg.shard_idx].global_scale = vals[k];
            } else {
                sources[pg.source_idx].global_scale = vals[k];
            }
        }
    }

    std::string load_label;
    if (moe_quant_tensor_total > 0 && dense_quant_tensor_total > 0) {
        load_label = norm_moe_quant + "+dense:" + norm_dense_quant;
    } else if (moe_quant_tensor_total > 0) {
        load_label = norm_moe_quant;
    } else if (dense_quant_tensor_total > 0) {
        load_label = "dense:" + norm_dense_quant;
    }

    DenseDiskCache dense_cache;
    if (dense_quant_tensor_total > 0) {
        if (pre_prog) pre_prog->update(0.09, "checking cache");
        dense_cache.init(
            path_or_manifest, arch, norm_dense_quant, plans, plan_by_name,
            dense_quant_tensor_total, dense_quant_dst_total,
            imatrix ? imatrix->fingerprint_u64 : 0ULL);
    }

    struct NativeCallbackCtx {
        const std::unordered_map<std::string, const VirtualTensorPlan*>& plan_by_name;
        std::string moe_quant_mode;
        std::string load_label;
        bool verbose = false;
        bool is_tty = false;
        size_t moe_tensor_total = 0;
        size_t moe_tensor_done = 0;
        uint64_t moe_src_total = 0;
        uint64_t moe_src_done = 0;
        uint64_t moe_dst_total = 0;
        uint64_t moe_dst_done = 0;
        std::chrono::steady_clock::time_point moe_t_start{};
        std::chrono::steady_clock::time_point last_progress_print{};
        llama_progress_callback orig_progress_cb = nullptr;
        void* orig_progress_ud = nullptr;
        std::string dense_quant_mode;
        size_t dense_tensor_total = 0;
        size_t dense_tensor_done = 0;
        uint64_t dense_src_total = 0;
        uint64_t dense_dst_total = 0;
        std::chrono::steady_clock::time_point dense_t_start{};
        std::chrono::steady_clock::time_point moe_t_end{};
        std::chrono::steady_clock::time_point dense_t_end{};
        uint64_t load_dst_total = 0;
        uint64_t load_dst_done = 0;
        double last_ratio = 0.0;
        int last_nontty_bucket = -1;
        DenseDiskCache* dense_cache = nullptr;
        const ImatrixBundle* imatrix = nullptr;
        std::atomic<size_t> imatrix_matched{0};
        std::atomic<size_t> imatrix_per_exp{0};
        std::atomic<size_t> imatrix_shared{0};
        std::unordered_set<std::string> dense_unique_done{};
    } cb_ctx{
        plan_by_name,
        norm_moe_quant,
        load_label,
        verbose,
#if !defined(_WIN32)
        (::isatty(STDERR_FILENO) != 0),
#else
        false,
#endif
        moe_quant_tensor_total,
        0,
        moe_quant_src_total,
        0,
        moe_quant_dst_total,
        0,
        std::chrono::steady_clock::now(),
        std::chrono::steady_clock::time_point{},
        mparams.progress_callback,
        mparams.progress_callback_user_data,
        norm_dense_quant,
        dense_quant_tensor_total,
        0,
        dense_quant_src_total,
        dense_quant_dst_total,
        std::chrono::steady_clock::now(),
        std::chrono::steady_clock::now(),
        std::chrono::steady_clock::now(),
        load_dst_total,
        0,
        0.0,
        -1,
        &dense_cache,
        imatrix
    };

    auto render_load_progress = [](NativeCallbackCtx* ctx, double ratio, bool force_tty) {
        if (!ctx || (ctx->moe_tensor_total == 0 && ctx->dense_tensor_total == 0)) {
            return;
        }
        ctx->last_ratio = std::max(ctx->last_ratio, std::clamp(ratio, 0.0, 0.99));
        {
            std::string stage;
            if (ctx->moe_tensor_done > 0 && ctx->moe_tensor_total > 0) {
                stage = "MoE " + std::to_string(ctx->moe_tensor_done) + "/" + std::to_string(ctx->moe_tensor_total);
            } else if (ctx->dense_tensor_done > 0 && ctx->dense_tensor_total > 0) {
                stage = "Dense " + std::to_string(ctx->dense_tensor_done) + "/" + std::to_string(ctx->dense_tensor_total);
            } else {
                stage = "loading weights";
            }
            report_load_progress(stage, ctx->last_ratio);
        }
        const double moe_elapsed = (ctx->moe_tensor_done > 0)
            ? std::chrono::duration<double>(std::chrono::steady_clock::now() - ctx->moe_t_start).count()
            : 0.0;
        if (ctx->is_tty) {
            const auto now = std::chrono::steady_clock::now();
            if (!force_tty &&
                ctx->last_progress_print.time_since_epoch().count() != 0 &&
                std::chrono::duration_cast<std::chrono::milliseconds>(now - ctx->last_progress_print).count() < 100) {
                return;
            }
            ctx->last_progress_print = now;
            const size_t max_cols = std::max<size_t>(1, get_stderr_tty_cols() - 1);
            const std::string line = format_load_progress(
                ctx->load_label, ctx->last_ratio,
                ctx->moe_tensor_done, ctx->moe_tensor_total,
                ctx->moe_dst_done, ctx->moe_dst_total,
                ctx->moe_src_done, moe_elapsed,
                ctx->dense_tensor_done, ctx->dense_tensor_total,
                max_cols);
            std::fprintf(stderr, "\r\x1b[2K%s", line.c_str());
            std::fflush(stderr);
        } else {
            const int pct = static_cast<int>(std::round(ctx->last_ratio * 100.0));
            const int bucket = pct / 10;
            if (bucket > ctx->last_nontty_bucket && pct > 0) {
                ctx->last_nontty_bucket = bucket;
                const std::string line = format_load_progress(
                    ctx->load_label, ctx->last_ratio,
                    ctx->moe_tensor_done, ctx->moe_tensor_total,
                    ctx->moe_dst_done, ctx->moe_dst_total,
                    ctx->moe_src_done, moe_elapsed,
                    ctx->dense_tensor_done, ctx->dense_tensor_total,
                    0);
                std::fprintf(stderr, "%s\n", line.c_str());
                std::fflush(stderr);
            }
        }
    };
    (void)render_load_progress;

    struct ProgressDispatch {
        NativeCallbackCtx* ctx = nullptr;
        decltype(render_load_progress)* render_fn = nullptr;
    } prog_dispatch{&cb_ctx, &render_load_progress};

    struct SimpleLoadDispatch {
        LoadPhaseProgress* pre_prog = nullptr;
        llama_progress_callback orig_progress_cb = nullptr;
        void* orig_progress_ud = nullptr;
    } simple_dispatch{pre_prog, mparams.progress_callback, mparams.progress_callback_user_data};

    llama_model_params mp_local = mparams;
    if (moe_quant_tensor_total > 0 || dense_quant_tensor_total > 0) {
        if (pre_prog) pre_prog->clear();
        if (moe_quant_tensor_total > 0) {
            const double src_gib = static_cast<double>(moe_quant_src_total) / (1024.0 * 1024.0 * 1024.0);
            const double dst_gib = static_cast<double>(moe_quant_dst_total) / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[phollama] MoE (%s): %zu tensors (%.2f -> %.2f GiB)\n",
                         norm_moe_quant.c_str(), moe_quant_tensor_total, src_gib, dst_gib);
        }
        if (dense_quant_tensor_total > 0) {
            const double src_gib = static_cast<double>(dense_quant_src_total) / (1024.0 * 1024.0 * 1024.0);
            const double dst_gib = static_cast<double>(dense_quant_dst_total) / (1024.0 * 1024.0 * 1024.0);
            if (dense_cache.hit) {
                std::fprintf(stderr,
                             "[phollama] Dense (%s): %zu tensors (%.2f GiB) from disk cache\n",
                             norm_dense_quant.c_str(), dense_quant_tensor_total, dst_gib);
            } else {
                std::fprintf(stderr,
                             "[phollama] Dense (%s): %zu tensors (%.2f -> %.2f GiB)\n",
                             norm_dense_quant.c_str(), dense_quant_tensor_total, src_gib, dst_gib);
            }
        }
        if (cb_ctx.is_tty) {
            const size_t max_cols = std::max<size_t>(1, get_stderr_tty_cols() - 1);
            const std::string line0 = format_load_progress(
                cb_ctx.load_label, 0.0, 0, moe_quant_tensor_total, 0, moe_quant_dst_total, 0, 0.0,
                0, dense_quant_tensor_total, max_cols);
            std::fprintf(stderr, "\r\x1b[2K%s", line0.c_str());
        }
        std::fflush(stderr);
        report_load_progress("loading weights", 0.0);
        mp_local.progress_callback = [](float progress, void* ud) -> bool {
            auto* pd = static_cast<ProgressDispatch*>(ud);
            if (pd && pd->ctx && pd->render_fn) {
                (*pd->render_fn)(pd->ctx, static_cast<double>(progress), false);
                if (pd->ctx->orig_progress_cb) {
                    return pd->ctx->orig_progress_cb(progress, pd->ctx->orig_progress_ud);
                }
            }
            return true;
        };
        mp_local.progress_callback_user_data = &prog_dispatch;
    } else if (pre_prog) {
        mp_local.progress_callback = [](float progress, void* ud) -> bool {
            auto* sd = static_cast<SimpleLoadDispatch*>(ud);
            if (sd && sd->pre_prog) {
                sd->pre_prog->update(0.10 + 0.89 * static_cast<double>(progress), "loading weights");
                if (sd->orig_progress_cb) {
                    return sd->orig_progress_cb(progress, sd->orig_progress_ud);
                }
            }
            return true;
        };
        mp_local.progress_callback_user_data = &simple_dispatch;
    }

    auto set_tensor_cb = [](struct ggml_tensor* t, void* userdata) {
        auto* pd = static_cast<ProgressDispatch*>(userdata);
        auto* ctx = pd->ctx;
        const char* name = ggml_get_name(t);
        auto it = ctx->plan_by_name.find(name);
        if (it == ctx->plan_by_name.end()) {
            throw std::runtime_error(std::string("Native SafeTensors callback missing plan for tensor: ") + name);
        }
        const VirtualTensorPlan& plan = *it->second;
        const int exc_before = std::uncaught_exceptions();
        struct PlanProgressGuard {
            ProgressDispatch* pd;
            const VirtualTensorPlan& plan;
            int exc_before;
            ~PlanProgressGuard() {
                if (std::uncaught_exceptions() != exc_before || !pd || !pd->ctx || !pd->render_fn) return;
                pd->ctx->load_dst_done += plan.byte_size;
                const double ratio = (pd->ctx->load_dst_total > 0)
                    ? (static_cast<double>(pd->ctx->load_dst_done) / static_cast<double>(pd->ctx->load_dst_total))
                    : 0.0;
                const bool is_moe = (plan.xform == TensorTransform::QuantizeMoeExperts);
                (*pd->render_fn)(pd->ctx, ratio, is_moe);
            }
        } pguard{pd, plan, exc_before};

        if (plan.xform == TensorTransform::QuantizeMoeExperts) {
            if (ctx->moe_tensor_done == 0) {
                ctx->moe_t_start = std::chrono::steady_clock::now();
            }
            const size_t n_cols = static_cast<size_t>(plan.gguf_dims.empty() ? 1 : plan.gguf_dims[0]);
            const size_t rows_per_exp = static_cast<size_t>((plan.gguf_dims.size() >= 2) ? plan.gguf_dims[1] : 1);
            size_t n_experts = 1;
            for (size_t i = 2; i < plan.gguf_dims.size(); ++i) {
                n_experts *= static_cast<size_t>(plan.gguf_dims[i]);
            }

            const enum ggml_type target_type = static_cast<enum ggml_type>(plan.ggml_type);
            ggml_quantize_init(target_type);

            bool tensor_has_imatrix = false;
            if (ctx->imatrix && !ctx->imatrix->entries.empty()) {
                std::vector<float> probe_scratch;
                bool is_pe = false;
                if (lookup_imatrix_tensor(*ctx->imatrix, name, n_cols, n_experts, 0, probe_scratch, &is_pe) != nullptr) {
                    tensor_has_imatrix = true;
                    ctx->imatrix_matched.fetch_add(1, std::memory_order_relaxed);
                    if (is_pe) {
                        ctx->imatrix_per_exp.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        ctx->imatrix_shared.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }

            std::vector<float> gs(n_experts, 1.0f);
            if (plan.bundle.quant_type == "nvfp4" && plan.bundle.has_global_scale) {
                const size_t gs_bytes = static_cast<size_t>(
                    plan.bundle.global_scale.offset_end - plan.bundle.global_scale.offset_begin);
                const size_t gs_n = gs_bytes / sizeof(float);
                if (gs_n > 0) {
                    std::vector<float> raw_gs(gs_n, 1.0f);
                    read_file_slice(plan.bundle.global_scale.file_path,
                                    plan.bundle.global_scale.data_start + plan.bundle.global_scale.offset_begin,
                                    raw_gs.data(), gs_n * sizeof(float));
                    if (gs_n == 1) {
                        std::fill(gs.begin(), gs.end(), raw_gs[0]);
                    } else {
                        for (size_t e = 0; e < std::min(n_experts, gs_n); ++e) {
                            gs[e] = raw_gs[e];
                        }
                    }
                }
            }

            size_t pk_row = 0;
            size_t sc_row = 0;
            int src_fmt = 0; // 0=nvfp4, 1=mxfp8, 2=BF16, 3=F16, 4=F32
            if (plan.bundle.quant_type == "nvfp4") {
                src_fmt = 0;
                pk_row = n_cols / 2;
                sc_row = n_cols / 16;
            } else if (plan.bundle.quant_type == "mxfp8") {
                src_fmt = 1;
                pk_row = n_cols;
                sc_row = n_cols / 32;
            } else if (plan.bundle.weight.dtype == "BF16") {
                src_fmt = 2;
                pk_row = n_cols * 2;
            } else if (plan.bundle.weight.dtype == "F16") {
                src_fmt = 3;
                pk_row = n_cols * 2;
            } else if (plan.bundle.weight.dtype == "F32") {
                src_fmt = 4;
                pk_row = n_cols * 4;
            } else {
                throw std::runtime_error("Unsupported source dtype for QuantizeMoeExperts: " + plan.bundle.weight.dtype);
            }

            const size_t w_exp_bytes = rows_per_exp * pk_row;
            const size_t s_exp_bytes = rows_per_exp * sc_row;
            const size_t q_row_bytes = ggml_row_size(target_type, static_cast<int64_t>(n_cols));
            const size_t q_exp_bytes = rows_per_exp * q_row_bytes;
            if (ggml_nbytes(t) != n_experts * q_exp_bytes) {
                throw std::runtime_error(std::string("Quantized tensor size mismatch for ") + name);
            }

            const uint64_t w_base = plan.bundle.weight.data_start + plan.bundle.weight.offset_begin;
            const uint64_t s_base = plan.bundle.scale.data_start + plan.bundle.scale.offset_begin;
#if !defined(_WIN32)
            ScopedNoCacheFd w_fd(plan.bundle.weight.file_path);
            std::unique_ptr<ScopedNoCacheFd> s_fd;
            if (s_exp_bytes > 0) {
                s_fd = std::make_unique<ScopedNoCacheFd>(plan.bundle.scale.file_path);
            }
#endif

            const size_t hw_thr = std::max<size_t>(1, std::thread::hardware_concurrency());
            const size_t n_threads = std::min<size_t>(n_experts, std::min<size_t>(8, hw_thr));
            std::atomic<size_t> next_exp{0};
            std::mutex tensor_set_mtx;
            std::mutex err_mtx;
            std::exception_ptr first_err;

            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t wi = 0; wi < n_threads; ++wi) {
                workers.emplace_back([&]() {
                    try {
                        std::vector<uint8_t> pk_buf(w_exp_bytes);
                        std::vector<uint8_t> sc_buf(s_exp_bytes);
                        std::vector<float> f32_buf(rows_per_exp * n_cols);
                        std::vector<uint8_t> q_buf(q_exp_bytes);
                        std::vector<float> imat_scratch;

                        while (true) {
                            const size_t e = next_exp.fetch_add(1, std::memory_order_relaxed);
                            if (e >= n_experts) break;

#if !defined(_WIN32)
                            w_fd.pread_exact(w_base + static_cast<uint64_t>(e) * w_exp_bytes, pk_buf.data(), w_exp_bytes);
                            if (s_fd && s_exp_bytes > 0) {
                                s_fd->pread_exact(s_base + static_cast<uint64_t>(e) * s_exp_bytes, sc_buf.data(), s_exp_bytes);
                            }
#else
                            read_file_slice(plan.bundle.weight.file_path,
                                            w_base + static_cast<uint64_t>(e) * w_exp_bytes,
                                            pk_buf.data(), w_exp_bytes);
                            if (s_exp_bytes > 0) {
                                read_file_slice(plan.bundle.scale.file_path,
                                                s_base + static_cast<uint64_t>(e) * s_exp_bytes,
                                                sc_buf.data(), s_exp_bytes);
                            }
#endif

                            if (src_fmt == 0) {
                                const float g = gs[e];
                                for (size_t r = 0; r < rows_per_exp; ++r) {
                                    dequant_mlx_nvfp4_row(pk_buf.data() + r * pk_row,
                                                          sc_buf.data() + r * sc_row,
                                                          g,
                                                          f32_buf.data() + r * n_cols,
                                                          n_cols);
                                }
                            } else if (src_fmt == 1) {
                                for (size_t r = 0; r < rows_per_exp; ++r) {
                                    dequant_mlx_mxfp8_row(pk_buf.data() + r * pk_row,
                                                          sc_buf.data() + r * sc_row,
                                                          f32_buf.data() + r * n_cols,
                                                          n_cols);
                                }
                            } else if (src_fmt == 2) {
                                const auto* p16 = reinterpret_cast<const uint16_t*>(pk_buf.data());
                                const size_t total = rows_per_exp * n_cols;
                                for (size_t i = 0; i < total; ++i) f32_buf[i] = bf16_to_f32(p16[i]);
                            } else if (src_fmt == 3) {
                                const auto* p16 = reinterpret_cast<const uint16_t*>(pk_buf.data());
                                const size_t total = rows_per_exp * n_cols;
                                for (size_t i = 0; i < total; ++i) f32_buf[i] = f16_to_f32(p16[i]);
                            } else {
                                std::memcpy(f32_buf.data(), pk_buf.data(), rows_per_exp * n_cols * sizeof(float));
                            }

                            const float* exp_imat = nullptr;
                            if (tensor_has_imatrix && ctx->imatrix) {
                                exp_imat = lookup_imatrix_tensor(*ctx->imatrix, name, n_cols, n_experts, e, imat_scratch, nullptr);
                            }
                            if (exp_imat != nullptr) {
                                const size_t written = ggml_quantize_chunk(
                                    target_type,
                                    f32_buf.data(),
                                    q_buf.data(),
                                    0,
                                    static_cast<int64_t>(rows_per_exp),
                                    static_cast<int64_t>(n_cols),
                                    exp_imat);
                                if (written != q_exp_bytes) {
                                    throw std::runtime_error("ggml_quantize_chunk returned unexpected byte count");
                                }
                            } else if (ggml_quantize_requires_imatrix(target_type)) {
                                compute_weight_channel_imatrix(f32_buf.data(), rows_per_exp, n_cols, imat_scratch);
                                const size_t written = ggml_quantize_chunk(
                                    target_type,
                                    f32_buf.data(),
                                    q_buf.data(),
                                    0,
                                    static_cast<int64_t>(rows_per_exp),
                                    static_cast<int64_t>(n_cols),
                                    imat_scratch.data());
                                if (written != q_exp_bytes) {
                                    throw std::runtime_error("ggml_quantize_chunk returned unexpected byte count");
                                }
                            } else if (target_type == GGML_TYPE_Q2_K) {
                                quantize_rows_q2_K_fast(f32_buf.data(), q_buf.data(), rows_per_exp, n_cols);
                            } else if (target_type == GGML_TYPE_Q3_K) {
                                quantize_rows_q3_K_fast(f32_buf.data(), q_buf.data(), rows_per_exp, n_cols);
                            } else {
                                const size_t written = ggml_quantize_chunk(
                                    target_type,
                                    f32_buf.data(),
                                    q_buf.data(),
                                    0,
                                    static_cast<int64_t>(rows_per_exp),
                                    static_cast<int64_t>(n_cols),
                                    nullptr);
                                if (written != q_exp_bytes) {
                                    throw std::runtime_error("ggml_quantize_chunk returned unexpected byte count");
                                }
                            }

                            std::lock_guard<std::mutex> lk(tensor_set_mtx);
                            ggml_backend_tensor_set(t, q_buf.data(), e * q_exp_bytes, q_exp_bytes);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (!first_err) first_err = std::current_exception();
                    }
                });
            }
            for (auto& th : workers) th.join();
            if (first_err) std::rethrow_exception(first_err);

            ++ctx->moe_tensor_done;
            ctx->moe_src_done += (plan.bundle.weight.offset_end - plan.bundle.weight.offset_begin);
            if (plan.bundle.has_scale) {
                ctx->moe_src_done += (plan.bundle.scale.offset_end - plan.bundle.scale.offset_begin);
            }
            ctx->moe_dst_done += plan.byte_size;
            if (ctx->moe_tensor_done == ctx->moe_tensor_total) {
                ctx->moe_t_end = std::chrono::steady_clock::now();
            }
            return;
        }

        if (plan.ggml_type == kGgmlTypeQ4_1 && plan.bundle.quant_type == "mlx_affine4" &&
            plan.xform == TensorTransform::None && plan.bundle.has_scale && plan.bundle.has_bias) {
            const size_t n_cols = static_cast<size_t>(plan.gguf_dims.empty() ? 1 : plan.gguf_dims[0]);
            size_t n_rows = 1;
            for (size_t i = 1; i < plan.gguf_dims.size(); ++i) {
                n_rows *= static_cast<size_t>(plan.gguf_dims[i]);
            }
            const size_t group_size = (plan.bundle.group_size > 0) ? static_cast<size_t>(plan.bundle.group_size) : 64u;
            const bool is_bf16 = (plan.bundle.scale.dtype != "F16");
            const size_t pk_row = (n_cols / 8) * 4;
            const size_t sc_row = (n_cols / group_size) * 2;
            const size_t dst_row = (n_cols / 32) * 20;
            const size_t kChunkRows = 4096;
            const size_t max_chunk = std::min(n_rows, kChunkRows);
            std::vector<uint8_t> pk_chunk(max_chunk * pk_row);
            std::vector<uint8_t> sc_chunk(max_chunk * sc_row);
            std::vector<uint8_t> bi_chunk(max_chunk * sc_row);
            std::vector<uint8_t> out_chunk(max_chunk * dst_row);
            const uint64_t w_base = plan.bundle.weight.data_start + plan.bundle.weight.offset_begin;
            const uint64_t s_base = plan.bundle.scale.data_start + plan.bundle.scale.offset_begin;
            const uint64_t b_base = plan.bundle.bias.data_start + plan.bundle.bias.offset_begin;
#if !defined(_WIN32)
            ScopedNoCacheFd w_fd(plan.bundle.weight.file_path);
            ScopedNoCacheFd s_fd(plan.bundle.scale.file_path);
            ScopedNoCacheFd b_fd(plan.bundle.bias.file_path);
#endif
            for (size_t row0 = 0; row0 < n_rows; row0 += kChunkRows) {
                const size_t cur = std::min(kChunkRows, n_rows - row0);
#if !defined(_WIN32)
                w_fd.pread_exact(w_base + static_cast<uint64_t>(row0) * pk_row, pk_chunk.data(), cur * pk_row);
                s_fd.pread_exact(s_base + static_cast<uint64_t>(row0) * sc_row, sc_chunk.data(), cur * sc_row);
                b_fd.pread_exact(b_base + static_cast<uint64_t>(row0) * sc_row, bi_chunk.data(), cur * sc_row);
#else
                read_file_slice(plan.bundle.weight.file_path, w_base + static_cast<uint64_t>(row0) * pk_row, pk_chunk.data(), cur * pk_row);
                read_file_slice(plan.bundle.scale.file_path, s_base + static_cast<uint64_t>(row0) * sc_row, sc_chunk.data(), cur * sc_row);
                read_file_slice(plan.bundle.bias.file_path, b_base + static_cast<uint64_t>(row0) * sc_row, bi_chunk.data(), cur * sc_row);
#endif
                repack_mlx_affine4_to_q4_1(pk_chunk.data(), sc_chunk.data(), bi_chunk.data(), out_chunk.data(),
                                           cur, n_cols, group_size, is_bf16);
                ggml_backend_tensor_set(t, out_chunk.data(), row0 * dst_row, cur * dst_row);
            }
            return;
        }

        if ((plan.ggml_type == kGgmlTypeMlxNvfp4 || plan.ggml_type == kGgmlTypeMlxMxfp8) &&
            (plan.bundle.quant_type == "nvfp4" || plan.bundle.quant_type == "mxfp8")) {
            const size_t n_cols = static_cast<size_t>(plan.gguf_dims.empty() ? 1 : plan.gguf_dims[0]);
            size_t n_rows = 1;
            for (size_t i = 1; i < plan.gguf_dims.size(); ++i) {
                n_rows *= static_cast<size_t>(plan.gguf_dims[i]);
            }
            const size_t pk_row = ggml_row_bytes(plan.ggml_type, n_cols);
            const size_t sc_row = (plan.ggml_type == kGgmlTypeMlxNvfp4) ? (n_cols / 16) : (n_cols / 32);

            std::vector<uint8_t> pk;
            std::vector<uint8_t> sc;
            if (plan.xform == TensorTransform::ConcatRows) {
                const size_t w_a = static_cast<size_t>(plan.bundle.weight.offset_end - plan.bundle.weight.offset_begin);
                const size_t w_b = static_cast<size_t>(plan.bundle_b.weight.offset_end - plan.bundle_b.weight.offset_begin);
                const size_t s_a = static_cast<size_t>(plan.bundle.scale.offset_end - plan.bundle.scale.offset_begin);
                const size_t s_b = static_cast<size_t>(plan.bundle_b.scale.offset_end - plan.bundle_b.scale.offset_begin);
                pk.resize(w_a + w_b);
                sc.resize(s_a + s_b);
                read_file_slice(plan.bundle.weight.file_path,
                                plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                                pk.data(), w_a);
                read_file_slice(plan.bundle_b.weight.file_path,
                                plan.bundle_b.weight.data_start + plan.bundle_b.weight.offset_begin,
                                pk.data() + w_a, w_b);
                read_file_slice(plan.bundle.scale.file_path,
                                plan.bundle.scale.data_start + plan.bundle.scale.offset_begin,
                                sc.data(), s_a);
                read_file_slice(plan.bundle_b.scale.file_path,
                                plan.bundle_b.scale.data_start + plan.bundle_b.scale.offset_begin,
                                sc.data() + s_a, s_b);
            } else {
                pk.resize(plan.bundle.weight.offset_end - plan.bundle.weight.offset_begin);
                read_file_slice(plan.bundle.weight.file_path,
                                plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                                pk.data(), pk.size());
                sc.resize(plan.bundle.scale.offset_end - plan.bundle.scale.offset_begin);
                read_file_slice(plan.bundle.scale.file_path,
                                plan.bundle.scale.data_start + plan.bundle.scale.offset_begin,
                                sc.data(), sc.size());
            }

            if (plan.xform == TensorTransform::VHeadRowReorderFull ||
                plan.xform == TensorTransform::VHeadRowReorderTailV) {
                std::vector<size_t> perm;
                build_vhead_perm(plan.v_num_k_heads, plan.v_num_v_heads, plan.v_head_dim, perm);
                std::vector<uint8_t> pk2 = pk;
                std::vector<uint8_t> sc2 = sc;
                for (size_t i = 0; i < perm.size(); ++i) {
                    size_t dst_r = plan.v_row_offset + i;
                    size_t src_r = plan.v_row_offset + perm[i];
                    std::memcpy(pk2.data() + dst_r * pk_row, pk.data() + src_r * pk_row, pk_row);
                    std::memcpy(sc2.data() + dst_r * sc_row, sc.data() + src_r * sc_row, sc_row);
                }
                pk = std::move(pk2);
                sc = std::move(sc2);
            } else if (plan.xform == TensorTransform::VHeadColReorder) {
                std::vector<size_t> perm;
                build_vhead_perm(plan.v_num_k_heads, plan.v_num_v_heads, 1, perm);
                const size_t w_head = ggml_row_bytes(plan.ggml_type, plan.v_head_dim);
                const size_t s_head = (plan.ggml_type == kGgmlTypeMlxNvfp4)
                    ? (plan.v_head_dim / 16)
                    : (plan.v_head_dim / 32);
                std::vector<uint8_t> pk_tmp(pk_row);
                std::vector<uint8_t> sc_tmp(sc_row);
                for (size_t r = 0; r < n_rows; ++r) {
                    uint8_t* w_dst = pk.data() + r * pk_row;
                    uint8_t* s_dst = sc.data() + r * sc_row;
                    std::memcpy(pk_tmp.data(), w_dst, pk_row);
                    std::memcpy(sc_tmp.data(), s_dst, sc_row);
                    for (size_t h = 0; h < perm.size(); ++h) {
                        std::memcpy(w_dst + h * w_head, pk_tmp.data() + perm[h] * w_head, w_head);
                        std::memcpy(s_dst + h * s_head, sc_tmp.data() + perm[h] * s_head, s_head);
                    }
                }
            }

            ggml_backend_tensor_set(t, pk.data(), 0, pk.size());
            if (t->mlx_scales) {
                ggml_backend_tensor_set(t->mlx_scales, sc.data(), 0, sc.size());
            }
            return;
        }

        if (plan.xform == TensorTransform::QuantizeDense) {
            if (ctx->dense_tensor_done == 0) {
                ctx->dense_t_start = std::chrono::steady_clock::now();
            }
            if (ctx->dense_cache && ctx->dense_cache->has_tensor(name)) {
                ctx->dense_cache->stream_hit(name, t, plan.byte_size);
                if (ctx->dense_unique_done.insert(name).second) {
                    ++ctx->dense_tensor_done;
                }
                ctx->dense_t_end = std::chrono::steady_clock::now();
                return;
            }
            const size_t n_cols = static_cast<size_t>(plan.gguf_dims.empty() ? 1 : plan.gguf_dims[0]);
            size_t n_rows = 1;
            for (size_t i = 1; i < plan.gguf_dims.size(); ++i) {
                n_rows *= static_cast<size_t>(plan.gguf_dims[i]);
            }
            const enum ggml_type target_type = static_cast<enum ggml_type>(plan.ggml_type);
            ggml_quantize_init(target_type);
            std::vector<float> dense_imat_scratch;
            const float* dense_imat_ptr = nullptr;
            if (ctx->imatrix && !ctx->imatrix->entries.empty()) {
                dense_imat_ptr = lookup_imatrix_tensor(*ctx->imatrix, name, n_cols, 1, 0, dense_imat_scratch, nullptr);
                if (dense_imat_ptr != nullptr) {
                    ctx->imatrix_matched.fetch_add(1, std::memory_order_relaxed);
                    ctx->imatrix_shared.fetch_add(1, std::memory_order_relaxed);
                }
            }
            const size_t q_row_bytes = ggml_row_size(target_type, static_cast<int64_t>(n_cols));
            if (ggml_nbytes(t) != n_rows * q_row_bytes) {
                throw std::runtime_error(std::string("Quantized dense tensor size mismatch for ") + name);
            }
            if (ctx->dense_cache && ctx->dense_cache->writable) {
                ctx->dense_cache->begin_tensor(name, plan.ggml_type, ggml_nbytes(t));
            }

            if (plan.pre_xform == TensorTransform::ConcatColsBF16) {
                const size_t cols_a = plan.concat_cols_a;
                const size_t cols_b = plan.concat_cols_b;
                std::vector<uint8_t> w_a(n_rows * cols_a * 2);
                std::vector<uint8_t> w_b(n_rows * cols_b * 2);
                read_file_slice(plan.bundle.weight.file_path,
                                plan.bundle.weight.data_start + plan.bundle.weight.offset_begin,
                                w_a.data(), w_a.size());
                read_file_slice(plan.bundle_b.weight.file_path,
                                plan.bundle_b.weight.data_start + plan.bundle_b.weight.offset_begin,
                                w_b.data(), w_b.size());
                std::vector<uint8_t> bf16(n_rows * (cols_a + cols_b) * 2);
                concat_cols_bf16(w_a.data(), cols_a, w_b.data(), cols_b, bf16.data(), n_rows);
                std::vector<float> f32(n_rows * n_cols);
                const auto* p16 = reinterpret_cast<const uint16_t*>(bf16.data());
                for (size_t i = 0; i < f32.size(); ++i) f32[i] = bf16_to_f32(p16[i]);
                std::vector<uint8_t> q_buf(n_rows * q_row_bytes);
                parallel_for_rows(n_rows, 64, [&](size_t r0, size_t r1) {
                    const size_t written = ggml_quantize_chunk(
                        target_type,
                        f32.data() + r0 * n_cols,
                        q_buf.data() + r0 * q_row_bytes,
                        0,
                        static_cast<int64_t>(r1 - r0),
                        static_cast<int64_t>(n_cols),
                        dense_imat_ptr);
                    if (written != (r1 - r0) * q_row_bytes) {
                        throw std::runtime_error("ggml_quantize_chunk returned unexpected byte count");
                    }
                });
                ggml_backend_tensor_set(t, q_buf.data(), 0, q_buf.size());
                if (ctx->dense_cache) ctx->dense_cache->write_bytes(q_buf.data(), q_buf.size());
            } else if (plan.pre_xform == TensorTransform::ConcatRows) {
                std::vector<float> f32_a = load_bundle_as_f32(plan.bundle, plan.concat_rows_a, n_cols);
                std::vector<float> f32_b = load_bundle_as_f32(plan.bundle_b, plan.concat_rows_b, n_cols);
                std::vector<float> f32(n_rows * n_cols);
                std::memcpy(f32.data(), f32_a.data(), f32_a.size() * sizeof(float));
                std::memcpy(f32.data() + f32_a.size(), f32_b.data(), f32_b.size() * sizeof(float));
                std::vector<uint8_t> q_buf(n_rows * q_row_bytes);
                parallel_for_rows(n_rows, 64, [&](size_t r0, size_t r1) {
                    const size_t written = ggml_quantize_chunk(
                        target_type,
                        f32.data() + r0 * n_cols,
                        q_buf.data() + r0 * q_row_bytes,
                        0,
                        static_cast<int64_t>(r1 - r0),
                        static_cast<int64_t>(n_cols),
                        dense_imat_ptr);
                    if (written != (r1 - r0) * q_row_bytes) {
                        throw std::runtime_error("ggml_quantize_chunk returned unexpected byte count");
                    }
                });
                ggml_backend_tensor_set(t, q_buf.data(), 0, q_buf.size());
                if (ctx->dense_cache) ctx->dense_cache->write_bytes(q_buf.data(), q_buf.size());
            } else if (plan.pre_xform == TensorTransform::VHeadRowReorderFull ||
                       plan.pre_xform == TensorTransform::VHeadRowReorderTailV ||
                       plan.pre_xform == TensorTransform::VHeadColReorder ||
                       plan.pre_xform == TensorTransform::InterleavedHeadReorder ||
                       plan.pre_xform == TensorTransform::UnpermuteRope ||
                       plan.pre_xform == TensorTransform::PermuteRope) {
                std::vector<float> f32 = load_bundle_as_f32(plan.bundle, n_rows, n_cols);
                apply_vhead_f32_transform(plan, plan.pre_xform, n_rows, n_cols, f32);
                std::vector<uint8_t> q_buf(n_rows * q_row_bytes);
                parallel_for_rows(n_rows, 64, [&](size_t r0, size_t r1) {
                    const size_t written = ggml_quantize_chunk(
                        target_type,
                        f32.data() + r0 * n_cols,
                        q_buf.data() + r0 * q_row_bytes,
                        0,
                        static_cast<int64_t>(r1 - r0),
                        static_cast<int64_t>(n_cols),
                        dense_imat_ptr);
                    if (written != (r1 - r0) * q_row_bytes) {
                        throw std::runtime_error("ggml_quantize_chunk returned unexpected byte count");
                    }
                });
                ggml_backend_tensor_set(t, q_buf.data(), 0, q_buf.size());
                if (ctx->dense_cache) ctx->dense_cache->write_bytes(q_buf.data(), q_buf.size());
            } else {
                float global_scale = 1.0f;
                if (plan.bundle.quant_type == "nvfp4" && plan.bundle.has_global_scale) {
                    const size_t gs_bytes = static_cast<size_t>(
                        plan.bundle.global_scale.offset_end - plan.bundle.global_scale.offset_begin);
                    if (gs_bytes >= sizeof(float)) {
                        read_file_slice(plan.bundle.global_scale.file_path,
                                        plan.bundle.global_scale.data_start + plan.bundle.global_scale.offset_begin,
                                        &global_scale, sizeof(float));
                    }
                }
                size_t pk_row = 0;
                size_t sc_row = 0;
                int src_fmt = 0;
                size_t fp8_br = std::max<size_t>(1, plan.fp8_block_r);
                size_t fp8_bc = std::max<size_t>(1, plan.fp8_block_c);
                if (plan.bundle.quant_type == "nvfp4") {
                    src_fmt = 0;
                    pk_row = n_cols / 2;
                    sc_row = n_cols / 16;
                } else if (plan.bundle.quant_type == "mxfp8") {
                    src_fmt = 1;
                    pk_row = n_cols;
                    sc_row = n_cols / 32;
                } else if (plan.bundle.quant_type == "fp8_block32") {
                    src_fmt = 5;
                    pk_row = n_cols;
                    sc_row = (n_cols + fp8_bc - 1) / fp8_bc;
                } else if (plan.bundle.weight.dtype == "BF16") {
                    src_fmt = 2;
                    pk_row = n_cols * 2;
                } else if (plan.bundle.weight.dtype == "F16") {
                    src_fmt = 3;
                    pk_row = n_cols * 2;
                } else if (plan.bundle.weight.dtype == "F32") {
                    src_fmt = 4;
                    pk_row = n_cols * 4;
                } else {
                    throw std::runtime_error("Unsupported source dtype for QuantizeDense: " + plan.bundle.weight.dtype);
                }
                const uint64_t w_base = plan.bundle.weight.data_start + plan.bundle.weight.offset_begin;
                const uint64_t s_base = plan.bundle.scale.data_start + plan.bundle.scale.offset_begin;
#if !defined(_WIN32)
                ScopedNoCacheFd w_fd(plan.bundle.weight.file_path);
                std::unique_ptr<ScopedNoCacheFd> s_fd;
                if (sc_row > 0) {
                    s_fd = std::make_unique<ScopedNoCacheFd>(plan.bundle.scale.file_path);
                }
#endif
                const size_t kChunkRows = (src_fmt == 5)
                    ? std::max(fp8_br, (4096 / fp8_br) * fp8_br)
                    : size_t(4096);
                const size_t max_chunk = std::min<size_t>(kChunkRows, n_rows);
                const size_t max_s_rows = (src_fmt == 5) ? ((max_chunk + fp8_br - 1) / fp8_br) : max_chunk;
                std::vector<uint8_t> pk_chunk(max_chunk * pk_row);
                std::vector<uint8_t> sc_chunk(max_s_rows * sc_row);
                std::vector<float> f32_chunk(max_chunk * n_cols);
                std::vector<uint8_t> q_chunk(max_chunk * q_row_bytes);

                for (size_t row0 = 0; row0 < n_rows; row0 += kChunkRows) {
                    const size_t cur_rows = std::min<size_t>(kChunkRows, n_rows - row0);
                    const size_t cur_s_rows = (src_fmt == 5) ? ((cur_rows + fp8_br - 1) / fp8_br) : cur_rows;
                    const size_t s_row0 = (src_fmt == 5) ? (row0 / fp8_br) : row0;
#if !defined(_WIN32)
                    w_fd.pread_exact(w_base + static_cast<uint64_t>(row0) * pk_row,
                                     pk_chunk.data(), cur_rows * pk_row);
                    if (s_fd && sc_row > 0) {
                        s_fd->pread_exact(s_base + static_cast<uint64_t>(s_row0) * sc_row,
                                          sc_chunk.data(), cur_s_rows * sc_row);
                    }
#else
                    read_file_slice(plan.bundle.weight.file_path,
                                    w_base + static_cast<uint64_t>(row0) * pk_row,
                                    pk_chunk.data(), cur_rows * pk_row);
                    if (sc_row > 0) {
                        read_file_slice(plan.bundle.scale.file_path,
                                        s_base + static_cast<uint64_t>(s_row0) * sc_row,
                                        sc_chunk.data(), cur_s_rows * sc_row);
                    }
#endif
                    const size_t grain = (src_fmt == 5 && (64 % fp8_br != 0)) ? fp8_br : size_t(64);
                    parallel_for_rows(cur_rows, grain, [&](size_t r0, size_t r1) {
                        if (src_fmt == 5) {
                            dequant_fp8_block32_e8m0(pk_chunk.data() + r0 * pk_row,
                                                     sc_chunk.data() + (r0 / fp8_br) * sc_row,
                                                     f32_chunk.data() + r0 * n_cols,
                                                     r1 - r0, n_cols, fp8_br, fp8_bc);
                        } else {
                            for (size_t r = r0; r < r1; ++r) {
                                float* dst_f = f32_chunk.data() + r * n_cols;
                                if (src_fmt == 0) {
                                    dequant_mlx_nvfp4_row(pk_chunk.data() + r * pk_row,
                                                          sc_chunk.data() + r * sc_row,
                                                          global_scale, dst_f, n_cols);
                                } else if (src_fmt == 1) {
                                    dequant_mlx_mxfp8_row(pk_chunk.data() + r * pk_row,
                                                          sc_chunk.data() + r * sc_row,
                                                          dst_f, n_cols);
                                } else if (src_fmt == 2) {
                                    const auto* p16 = reinterpret_cast<const uint16_t*>(pk_chunk.data() + r * pk_row);
                                    for (size_t i = 0; i < n_cols; ++i) dst_f[i] = bf16_to_f32(p16[i]);
                                } else if (src_fmt == 3) {
                                    const auto* p16 = reinterpret_cast<const uint16_t*>(pk_chunk.data() + r * pk_row);
                                    for (size_t i = 0; i < n_cols; ++i) dst_f[i] = f16_to_f32(p16[i]);
                                } else {
                                    std::memcpy(dst_f, pk_chunk.data() + r * pk_row, n_cols * sizeof(float));
                                }
                            }
                        }
                        const size_t written = ggml_quantize_chunk(
                            target_type,
                            f32_chunk.data() + r0 * n_cols,
                            q_chunk.data() + r0 * q_row_bytes,
                            0,
                            static_cast<int64_t>(r1 - r0),
                            static_cast<int64_t>(n_cols),
                            dense_imat_ptr);
                        if (written != (r1 - r0) * q_row_bytes) {
                            throw std::runtime_error("ggml_quantize_chunk returned unexpected byte count");
                        }
                    });
                    ggml_backend_tensor_set(t, q_chunk.data(), row0 * q_row_bytes, cur_rows * q_row_bytes);
                    if (ctx->dense_cache) ctx->dense_cache->write_bytes(q_chunk.data(), cur_rows * q_row_bytes);
                }
            }

            if (ctx->dense_cache) ctx->dense_cache->end_tensor();
            if (ctx->dense_unique_done.insert(name).second) {
                ++ctx->dense_tensor_done;
            }
            ctx->dense_t_end = std::chrono::steady_clock::now();
            return;
        }

        if (plan.xform == TensorTransform::DequantFP8Block32 &&
            (plan.ggml_type == kGgmlTypeBF16 || plan.ggml_type == kGgmlTypeF32)) {
            const size_t n_cols = static_cast<size_t>(plan.gguf_dims.empty() ? 1 : plan.gguf_dims[0]);
            size_t n_rows = 1;
            for (size_t i = 1; i < plan.gguf_dims.size(); ++i) {
                n_rows *= static_cast<size_t>(plan.gguf_dims[i]);
            }
            const size_t fp8_br = std::max<size_t>(1, plan.fp8_block_r);
            const size_t fp8_bc = std::max<size_t>(1, plan.fp8_block_c);
            const size_t pk_row = n_cols;
            const size_t sc_row = (n_cols + fp8_bc - 1) / fp8_bc;
            const size_t dst_row = ggml_row_bytes(plan.ggml_type, n_cols);
            const size_t kChunkRows = std::max(fp8_br, (4096 / fp8_br) * fp8_br);
            const size_t max_chunk = std::min<size_t>(kChunkRows, n_rows);
            const size_t max_s_rows = (max_chunk + fp8_br - 1) / fp8_br;
            const uint64_t w_base = plan.bundle.weight.data_start + plan.bundle.weight.offset_begin;
            const uint64_t s_base = plan.bundle.scale.data_start + plan.bundle.scale.offset_begin;
#if !defined(_WIN32)
            ScopedNoCacheFd w_fd(plan.bundle.weight.file_path);
            ScopedNoCacheFd s_fd(plan.bundle.scale.file_path);
#endif
            std::vector<uint8_t> pk_chunk(max_chunk * pk_row);
            std::vector<uint8_t> sc_chunk(max_s_rows * sc_row);
            std::vector<float> f32_chunk(max_chunk * n_cols);
            std::vector<uint8_t> out_chunk(max_chunk * dst_row);
            const size_t grain = (64 % fp8_br == 0) ? 64 : fp8_br;

            for (size_t row0 = 0; row0 < n_rows; row0 += kChunkRows) {
                const size_t cur_rows = std::min<size_t>(kChunkRows, n_rows - row0);
                const size_t cur_s_rows = (cur_rows + fp8_br - 1) / fp8_br;
                const size_t s_row0 = row0 / fp8_br;
#if !defined(_WIN32)
                w_fd.pread_exact(w_base + static_cast<uint64_t>(row0) * pk_row,
                                 pk_chunk.data(), cur_rows * pk_row);
                s_fd.pread_exact(s_base + static_cast<uint64_t>(s_row0) * sc_row,
                                 sc_chunk.data(), cur_s_rows * sc_row);
#else
                read_file_slice(plan.bundle.weight.file_path,
                                w_base + static_cast<uint64_t>(row0) * pk_row,
                                pk_chunk.data(), cur_rows * pk_row);
                read_file_slice(plan.bundle.scale.file_path,
                                s_base + static_cast<uint64_t>(s_row0) * sc_row,
                                sc_chunk.data(), cur_s_rows * sc_row);
#endif
                parallel_for_rows(cur_rows, grain, [&](size_t r0, size_t r1) {
                    dequant_fp8_block32_e8m0(pk_chunk.data() + r0 * pk_row,
                                             sc_chunk.data() + (r0 / fp8_br) * sc_row,
                                             f32_chunk.data() + r0 * n_cols,
                                             r1 - r0, n_cols, fp8_br, fp8_bc);
                    if (plan.ggml_type == kGgmlTypeF32) {
                        std::memcpy(out_chunk.data() + r0 * dst_row,
                                    f32_chunk.data() + r0 * n_cols,
                                    (r1 - r0) * dst_row);
                    } else {
                        auto* dst16 = reinterpret_cast<uint16_t*>(out_chunk.data() + r0 * dst_row);
                        const float* src_f = f32_chunk.data() + r0 * n_cols;
                        const size_t n_el = (r1 - r0) * n_cols;
                        for (size_t i = 0; i < n_el; ++i) dst16[i] = f32_to_bf16(src_f[i]);
                    }
                });
                ggml_backend_tensor_set(t, out_chunk.data(), row0 * dst_row, cur_rows * dst_row);
            }
            return;
        }

        std::vector<uint8_t> bytes = materialize_tensor_bytes(plan);
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
    };

    llama_model* model = llama_model_load_from_external(
        gctx,
        sources.data(),
        sources.size(),
        set_tensor_cb,
        &prog_dispatch,
        mp_local);

    if (moe_quant_tensor_total == 0 && dense_quant_tensor_total == 0 && pre_prog) {
        pre_prog->clear();
    }

    if (model != nullptr) {
        if (dense_cache.commit(cb_ctx.dense_tensor_done, cb_ctx.dense_tensor_total, dense_quant_dst_total)) {
            const double dst_gib = static_cast<double>(dense_quant_dst_total) / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[phollama] Dense (%s) cache saved: %s (%.2f GiB)\n",
                         norm_dense_quant.c_str(), dense_cache.final_path.c_str(), dst_gib);
        }
    } else {
        dense_cache.cleanup_writer();
    }

    if (moe_quant_tensor_total > 0 || dense_quant_tensor_total > 0) {
        if (cb_ctx.is_tty) {
            std::fprintf(stderr, "\r\x1b[2K");
        }
        if (cb_ctx.dense_tensor_done > 0) {
            const double elapsed_s = std::chrono::duration<double>(
                cb_ctx.dense_t_end - cb_ctx.dense_t_start).count();
            const double src_gib = static_cast<double>(cb_ctx.dense_src_total) / (1024.0 * 1024.0 * 1024.0);
            const double dst_gib = static_cast<double>(cb_ctx.dense_dst_total) / (1024.0 * 1024.0 * 1024.0);
            if (dense_cache.hit) {
                std::fprintf(stderr,
                             "[phollama] Dense (%s): %zu/%zu tensors (%.2f GiB) loaded from cache in %.1fs\n",
                             cb_ctx.dense_quant_mode.c_str(), cb_ctx.dense_tensor_done, cb_ctx.dense_tensor_total,
                             dst_gib, elapsed_s);
            } else {
                std::fprintf(stderr,
                             "[phollama] Dense (%s): %zu/%zu tensors (%.2f -> %.2f GiB) in %.1fs\n",
                             cb_ctx.dense_quant_mode.c_str(), cb_ctx.dense_tensor_done, cb_ctx.dense_tensor_total,
                             src_gib, dst_gib, elapsed_s);
            }
        }
        if (cb_ctx.moe_tensor_done > 0) {
            const double elapsed_s = std::chrono::duration<double>(
                cb_ctx.moe_t_end - cb_ctx.moe_t_start).count();
            const double src_gib = static_cast<double>(cb_ctx.moe_src_total) / (1024.0 * 1024.0 * 1024.0);
            const double dst_gib = static_cast<double>(cb_ctx.moe_dst_total) / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[phollama] MoE (%s): %zu/%zu tensors (%.2f -> %.2f GiB) in %.1fs\n",
                         cb_ctx.moe_quant_mode.c_str(), cb_ctx.moe_tensor_done, cb_ctx.moe_tensor_total,
                         src_gib, dst_gib, elapsed_s);
        }
        std::fflush(stderr);
    }

    const size_t total_imat_matched =
        ext_imatrix_matched + cb_ctx.imatrix_matched.load(std::memory_order_relaxed);
    const size_t total_imat_pe =
        ext_imatrix_per_exp + cb_ctx.imatrix_per_exp.load(std::memory_order_relaxed);
    const size_t total_imat_sh =
        ext_imatrix_shared + cb_ctx.imatrix_shared.load(std::memory_order_relaxed);
    if (imatrix &&
        (imatrix->source_kind != ImatrixSourceKind::None || total_imat_matched > 0) &&
        (cb_ctx.moe_tensor_done > 0 || cb_ctx.dense_tensor_done > 0 || total_imat_matched > 0)) {
        std::fprintf(stderr,
                     "[phollama] imatrix: source=%s (%s), matched=%zu (per_expert=%zu, shared=%zu)\n",
                     imatrix->source_label.c_str(),
                     imatrix_source_kind_name(imatrix->source_kind),
                     total_imat_matched,
                     total_imat_pe,
                     total_imat_sh);
        std::fflush(stderr);
    }

    NativeSafeTensorsLoadResult res;
    res.model = model;
    res.total_weight_bytes = src.total_weight_bytes;
    res.trunk_n_elements = trunk_n_elements;
    res.trunk_n_bytes = trunk_n_bytes;
    res.resolved_arch = std::move(arch);
    res.resolved_name = std::move(src.display_name);
    res.chat_template_override = std::move(src.chat_template);
    res.default_sampling = extract_model_sampling_defaults(src);
    res.resolved_moe_quant = norm_moe_quant;
    res.resolved_dense_quant = norm_dense_quant;
    res.resolved_imatrix_source = imatrix ? imatrix->source_label : std::string("none");
    res.resolved_sensitivity_profile = (imatrix && imatrix->has_profile) ? imatrix->profile.profile_id : std::string();
    res.resolved_moe_effective_bpw = moe_effective_bpw;
    res.imatrix_matched_tensors = total_imat_matched;
    return res;
}

} // namespace

bool safetensors_has_dspark_draft(const std::string& path_or_manifest) {
    try {
        LoadedSourceModel src = load_source_model(path_or_manifest, false);
        const std::string arch = resolve_convert_arch_name(src.config, src.text_config);
        if (!get_model_convert_profile(arch).supports_dspark_draft()) {
            return false;
        }
        return get_hparam_int(src, {"num_nextn_predict_layers"}, 0) > 0 &&
               get_hparam_int(src, {"dspark_block_size"}, 0) > 0 &&
               !get_hparam_i32_array(src, "dspark_target_layer_ids").empty();
    } catch (...) {
        return false;
    }
}

NativeSafeTensorsLoadResult load_safetensors_dspark_model_native(
    const std::string& path_or_manifest,
    const llama_model_params& mparams,
    bool verbose,
    const std::string& dense_quant) {
    std::string eff_dense_quant = "q8_0";
    if (const char* env_dq = std::getenv("PHOLLAMA_DSPARK_DENSE_QUANT"); env_dq != nullptr && *env_dq != '\0') {
        eff_dense_quant = env_dq;
    } else if (dense_quant == "none") {
        eff_dense_quant = "none";
    }
    std::string norm_dense_quant = "none";
    if (!normalize_dense_quant_mode(eff_dense_quant, norm_dense_quant)) {
        throw std::runtime_error(
            "Unsupported --dense-quant mode '" + eff_dense_quant +
            "' (expected none, q4_0, q4_k, q8_0)");
    }

    std::string eff_moe_quant = "none";
    if (const char* env_mq = std::getenv("PHOLLAMA_DSPARK_MOE_QUANT"); env_mq != nullptr && *env_mq != '\0') {
        eff_moe_quant = env_mq;
    }
    std::string norm_moe_quant = "none";
    if (!normalize_moe_quant_mode(eff_moe_quant, norm_moe_quant)) {
        norm_moe_quant = "none";
    }

    LoadPhaseProgress pre_prog(base_name(path_or_manifest));
    pre_prog.update(0.0, "preparing", true);
    const StageProgressFn stage_cb = [&](double ratio, std::string_view detail) {
        pre_prog.update(ratio, detail);
    };

    LoadedSourceModel src = load_source_model(path_or_manifest, true, stage_cb);
    const std::string src_arch = resolve_convert_arch_name(src.config, src.text_config);
    if (!get_model_convert_profile(src_arch).supports_dspark_draft() ||
        get_hparam_int(src, {"num_nextn_predict_layers"}, 0) <= 0 ||
        get_hparam_int(src, {"dspark_block_size"}, 0) <= 0) {
        throw std::runtime_error("Model does not contain DeepSeek-V4.1 DSpark draft weights: " + path_or_manifest);
    }

    struct gguf_context* gctx = gguf_init_empty();
    if (!gctx) {
        throw std::runtime_error("Failed to allocate empty gguf_context for native DSpark load");
    }
    struct GgufGuard {
        struct gguf_context* ctx = nullptr;
        ~GgufGuard() {
            if (ctx) gguf_free(ctx);
        }
    } gguard{gctx};

    GgufCtxKvWriter gkw(gctx);
    std::vector<VirtualTensorPlan> plans = populate_dspark_kv_and_plans(gkw, src, norm_dense_quant, norm_moe_quant);

    llama_model_params mp_draft = mparams;
    mp_draft.load_mtp = false;
    return load_native_plans_with_llama(
        path_or_manifest, src, "dflash", gctx, plans, mp_draft, verbose, norm_moe_quant, norm_dense_quant);
}

bool safetensors_is_dflash_draft(const std::string& path_or_manifest) {
    try {
        LoadedSourceModel src = load_source_model(path_or_manifest, false);
        return is_safetensors_dflash_config(src.config, src.text_config);
    } catch (...) {
        return false;
    }
}

NativeSafeTensorsLoadResult load_safetensors_draft_model_native(
    const std::string& draft_path_or_manifest,
    const std::string& target_path_or_manifest,
    const llama_model* target_model,
    const llama_model_params& mparams,
    bool verbose,
    const std::string& moe_quant,
    const std::string& dense_quant,
    const SafeTensorsImatrixOptions* imat_opts) {
    std::string norm_moe_quant = "none";
    if (!normalize_moe_quant_mode(moe_quant, norm_moe_quant)) {
        throw std::runtime_error("Unsupported --moe-quant mode '" + moe_quant + "'");
    }
    std::string norm_dense_quant = "none";
    if (!normalize_dense_quant_mode(dense_quant, norm_dense_quant)) {
        throw std::runtime_error("Unsupported --dense-quant mode '" + dense_quant + "'");
    }

    LoadPhaseProgress pre_prog(base_name(draft_path_or_manifest));
    pre_prog.update(0.0, "preparing draft", true);
    const StageProgressFn stage_cb = [&](double ratio, std::string_view detail) {
        pre_prog.update(ratio, detail);
    };

    LoadedSourceModel src = load_source_model(draft_path_or_manifest, true, stage_cb);
    if (!is_safetensors_dflash_config(src.config, src.text_config)) {
        return load_safetensors_model_native(
            draft_path_or_manifest, mparams, verbose, norm_moe_quant, norm_dense_quant, nullptr, imat_opts);
    }

    if (const char* env_dq = std::getenv("PHOLLAMA_DFLASH_DENSE_QUANT"); env_dq != nullptr && *env_dq != '\0') {
        std::string env_norm = "none";
        if (!normalize_dense_quant_mode(env_dq, env_norm)) {
            throw std::runtime_error("Unsupported PHOLLAMA_DFLASH_DENSE_QUANT mode '" + std::string(env_dq) + "'");
        }
        norm_dense_quant = env_norm;
    } else if (norm_dense_quant == "q4_0" || norm_dense_quant == "q4_k") {
        // Selector codebooks and conv projections stay in native 16-bit inside populate_dflash_kv_and_plans,
        // so Q4_0 on the 5-layer backbone preserves acceptance while saving ~1.2 GiB RAM (Swap +0 on 32 GiB).
        norm_dense_quant = "q4_0";
    }

    struct gguf_context* gctx = gguf_init_empty();
    if (!gctx) {
        throw std::runtime_error("Failed to allocate empty gguf_context for native DFlash draft load");
    }
    struct GgufGuard {
        struct gguf_context* ctx = nullptr;
        ~GgufGuard() {
            if (ctx) gguf_free(ctx);
        }
    } gguard{gctx};

    GgufCtxKvWriter gkw(gctx);
    std::vector<VirtualTensorPlan> plans = populate_dflash_kv_and_plans(
        gkw, src, target_path_or_manifest, target_model, norm_dense_quant);

    llama_model_params mp_draft = mparams;
    mp_draft.load_mtp = false;
    return load_native_plans_with_llama(
        draft_path_or_manifest, src, "dflash", gctx, plans, mp_draft, verbose, "none", norm_dense_quant);
}

namespace {

uint32_t gguf_get_u32_any(const struct gguf_context* gctx, const std::string& key, uint32_t def) {
    if (!gctx) return def;
    const int64_t kid = gguf_find_key(gctx, key.c_str());
    if (kid < 0) return def;
    switch (gguf_get_kv_type(gctx, kid)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(gctx, kid);
        case GGUF_TYPE_INT32:  return static_cast<uint32_t>(std::max<int32_t>(0, gguf_get_val_i32(gctx, kid)));
        case GGUF_TYPE_UINT64: return static_cast<uint32_t>(gguf_get_val_u64(gctx, kid));
        case GGUF_TYPE_INT64:  return static_cast<uint32_t>(std::max<int64_t>(0, gguf_get_val_i64(gctx, kid)));
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(gctx, kid);
        case GGUF_TYPE_INT16:  return static_cast<uint32_t>(std::max<int16_t>(0, gguf_get_val_i16(gctx, kid)));
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8(gctx, kid);
        case GGUF_TYPE_INT8:   return static_cast<uint32_t>(std::max<int8_t>(0, gguf_get_val_i8(gctx, kid)));
        default: return def;
    }
}

std::vector<uint32_t> gguf_get_u32_array_or_scalar(const struct gguf_context* gctx,
                                                   const std::string& key,
                                                   size_t n_layers,
                                                   uint32_t def) {
    std::vector<uint32_t> out(n_layers, def);
    if (!gctx || n_layers == 0) return out;
    const int64_t kid = gguf_find_key(gctx, key.c_str());
    if (kid < 0) return out;
    if (gguf_get_kv_type(gctx, kid) != GGUF_TYPE_ARRAY) {
        const uint32_t v = gguf_get_u32_any(gctx, key, def);
        std::fill(out.begin(), out.end(), v);
        return out;
    }
    const size_t n = gguf_get_arr_n(gctx, kid);
    const gguf_type et = gguf_get_arr_type(gctx, kid);
    const void* data = gguf_get_arr_data(gctx, kid);
    if (!data || n == 0) return out;
    for (size_t i = 0; i < std::min(n_layers, n); ++i) {
        switch (et) {
            case GGUF_TYPE_UINT32: out[i] = static_cast<const uint32_t*>(data)[i]; break;
            case GGUF_TYPE_INT32:  out[i] = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<const int32_t*>(data)[i])); break;
            case GGUF_TYPE_UINT64: out[i] = static_cast<uint32_t>(static_cast<const uint64_t*>(data)[i]); break;
            case GGUF_TYPE_INT64:  out[i] = static_cast<uint32_t>(std::max<int64_t>(0, static_cast<const int64_t*>(data)[i])); break;
            case GGUF_TYPE_BOOL:   out[i] = static_cast<const int8_t*>(data)[i] ? 1u : 0u; break;
            case GGUF_TYPE_UINT8:  out[i] = static_cast<const uint8_t*>(data)[i]; break;
            default: break;
        }
    }
    return out;
}

UmaDenseBudgetResult compute_uma_dense_gpu_layers_from_gguf_and_tensors(
    const struct gguf_context* gctx,
    const std::vector<std::pair<std::string, uint64_t>>& tensor_sizes,
    const UmaDenseBudgetRequest& req) {
    UmaDenseBudgetResult empty_res;
    if (!req.enabled || req.gpu_working_set_bytes == 0 || !gctx) {
        return empty_res;
    }

    const int64_t arch_kid = gguf_find_key(gctx, "general.architecture");
    if (arch_kid < 0 || gguf_get_kv_type(gctx, arch_kid) != GGUF_TYPE_STRING) {
        return empty_res;
    }
    const std::string arch = gguf_get_val_str(gctx, arch_kid);
    if (arch.empty()) {
        return empty_res;
    }

    const bool has_cpu_moe_override = req.cpu_moe || req.n_cpu_moe > 0;
    const bool is_moe_model = (gguf_get_u32_any(gctx, arch + ".expert_count", 0u) > 0u);
    bool seen_moe_tensor = is_moe_model;
    uint32_t max_blk_seen = 0;
    bool has_blk_seen = false;
    for (const auto& [name, _] : tensor_sizes) {
        if (name.find("_exps.") != std::string::npos ||
            ends_with(name, "ffn_gate_inp.weight") ||
            ends_with(name, "ffn_gate_inp.bias")) {
            seen_moe_tensor = true;
        }
        if (starts_with(name, "blk.")) {
            const size_t dot = name.find('.', 4);
            if (dot != std::string::npos && dot > 4) {
                bool digits = true;
                for (size_t i = 4; i < dot; ++i) {
                    if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                        digits = false;
                        break;
                    }
                }
                if (digits) {
                    const uint32_t il = static_cast<uint32_t>(std::stoul(name.substr(4, dot - 4)));
                    max_blk_seen = std::max(max_blk_seen, il);
                    has_blk_seen = true;
                }
            }
        }
    }
    // Preserve previous behavior: only budget MoE models when routed experts are offloaded to CPU.
    if (seen_moe_tensor && !has_cpu_moe_override) {
        return empty_res;
    }

    uint32_t n_blocks = gguf_get_u32_any(gctx, arch + ".block_count", 0u);
    if (has_blk_seen) {
        n_blocks = std::max(n_blocks, max_blk_seen + 1u);
    }
    if (n_blocks == 0) {
        return empty_res;
    }
    const uint32_t n_nextn = gguf_get_u32_any(gctx, arch + ".nextn_predict_layers", 0u);
    const uint32_t n_trunk = (n_nextn > 0 && n_nextn < n_blocks) ? (n_blocks - n_nextn) : n_blocks;
    const uint32_t n_active_blocks = req.load_mtp ? n_blocks : n_trunk;

    UmaDenseBudgetInput bud;
    bud.gpu_working_set_bytes = req.gpu_working_set_bytes;
    bud.avail_ram_bytes = req.avail_ram_bytes;
    bud.external_reserve_bytes = req.external_reserve_bytes;
    bud.layer_bytes.assign(n_active_blocks, 0ULL);

    auto is_routed_expert_tensor = [](std::string_view tname) -> bool {
        return tname.find("ffn_up_exps.") != std::string_view::npos ||
               tname.find("ffn_down_exps.") != std::string_view::npos ||
               tname.find("ffn_gate_exps.") != std::string_view::npos ||
               tname.find("ffn_gate_up_exps.") != std::string_view::npos;
    };

    for (const auto& [name, bytes] : tensor_sizes) {
        if (starts_with(name, "blk.")) {
            const size_t dot = name.find('.', 4);
            if (dot != std::string::npos && dot > 4) {
                bool digits = true;
                for (size_t i = 4; i < dot; ++i) {
                    if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                        digits = false;
                        break;
                    }
                }
                if (digits) {
                    const uint32_t il = static_cast<uint32_t>(std::stoul(name.substr(4, dot - 4)));
                    if (il >= n_active_blocks) {
                        continue;
                    }
                    const bool is_cpu_exp_layer = (il < n_trunk) &&
                        (req.cpu_moe || (req.n_cpu_moe > 0 && il < static_cast<uint32_t>(req.n_cpu_moe)));
                    if (is_cpu_exp_layer && is_routed_expert_tensor(name)) {
                        continue;
                    }
                    bud.layer_bytes[il] += bytes;
                    continue;
                }
            }
        }
        if (name == "token_embd.weight" ||
            name == "token_embd_norm.weight" ||
            name == "per_layer_token_embd.weight" ||
            starts_with(name, "pos_embd.")) {
            bud.input_layer_bytes += bytes;
        } else {
            bud.output_layer_gpu_bytes += bytes;
        }
    }

    const uint32_t n_ctx_train = gguf_get_u32_any(gctx, arch + ".context_length", 4096u);
    const uint32_t n_embd = gguf_get_u32_any(gctx, arch + ".embedding_length", 0u);
    const uint32_t n_head = gguf_get_u32_any(gctx, arch + ".attention.head_count", 0u);
    const std::vector<uint32_t> n_ff_arr = gguf_get_u32_array_or_scalar(gctx, arch + ".feed_forward_length", n_blocks, 0u);
    uint32_t max_n_ff = 0;
    for (uint32_t v : n_ff_arr) max_n_ff = std::max(max_n_ff, v);

    uint32_t vocab_size = gguf_get_u32_any(gctx, arch + ".vocab_size", 0u);
    if (vocab_size == 0) {
        const int64_t tok_kid = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (tok_kid >= 0 && gguf_get_kv_type(gctx, tok_kid) == GGUF_TYPE_ARRAY) {
            vocab_size = static_cast<uint32_t>(gguf_get_arr_n(gctx, tok_kid));
        }
    }

    const uint32_t default_hd = (n_head > 0 && n_embd > 0) ? (n_embd / n_head) : 128u;
    const uint32_t head_dim_k = gguf_get_u32_any(gctx, arch + ".attention.key_length", default_hd);
    const uint32_t head_dim_v = gguf_get_u32_any(gctx, arch + ".attention.value_length", head_dim_k);
    const std::vector<uint32_t> head_kv_arr =
        gguf_get_u32_array_or_scalar(gctx, arch + ".attention.head_count_kv", n_blocks, n_head);
    const uint32_t swa_window = gguf_get_u32_any(gctx, arch + ".attention.sliding_window", 0u);
    std::vector<uint32_t> swa_pattern(n_blocks, swa_window > 0 ? 1u : 0u);
    if (swa_window > 0 && gguf_find_key(gctx, (arch + ".attention.sliding_window_pattern").c_str()) >= 0) {
        swa_pattern = gguf_get_u32_array_or_scalar(gctx, arch + ".attention.sliding_window_pattern", n_blocks, 0u);
    }
    const uint32_t indexer_head_dim = gguf_get_u32_any(gctx, arch + ".attention.indexer.key_length", 0u);

    const uint32_t n_slots = std::max<uint32_t>(1u, req.n_parallel);
    uint32_t per_slot_ctx = (req.context_size > 0)
        ? req.context_size
        : std::min<uint32_t>(n_ctx_train > 0 ? n_ctx_train : 4096u, 8192u);
    if (per_slot_ctx < 32u) per_slot_ctx = 32u;

    UmaKvComputeReserveInput kv_in;
    kv_in.n_ctx_total = per_slot_ctx * n_slots;
    kv_in.n_batch = (req.n_batch > 0) ? req.n_batch : 512u;
    kv_in.n_parallel = n_slots;
    kv_in.type_k = req.type_k;
    kv_in.type_v = req.type_v;
    kv_in.n_embd = n_embd;
    kv_in.n_ff = max_n_ff;
    kv_in.n_head = n_head;
    kv_in.head_dim_k = head_dim_k;
    kv_in.vocab_size = vocab_size;
    kv_in.indexer_head_dim = indexer_head_dim;
    auto has_tensor = [&](const std::string& target) -> bool {
        for (const auto& [name, _] : tensor_sizes) {
            if (name == target) return true;
        }
        return false;
    };
    const uint32_t full_attn_interval = gguf_get_u32_any(gctx, arch + ".attention.full_attention_interval", 0u);
    kv_in.layers.reserve(n_active_blocks);
    uint64_t recurrent_state_bytes = 0ULL;
    for (uint32_t il = 0; il < n_active_blocks; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const bool has_attn_k =
            has_tensor(pfx + "attn_k.weight") ||
            has_tensor(pfx + "attn_k_b.weight");
        const bool has_recurrent_tensor =
            has_tensor(pfx + "ssm_a") ||
            has_tensor(pfx + "ssm_out.weight") ||
            has_tensor(pfx + "ssm_conv1d.weight") ||
            has_tensor(pfx + "linear_attn.conv1d.weight");
        const bool is_recurrent_layer =
            (!has_attn_k && has_recurrent_tensor) ||
            (!has_attn_k && full_attn_interval > 0u && (((il + 1u) % full_attn_interval) != 0u));
        UmaKvLayerSpec sp;
        sp.n_head_kv = is_recurrent_layer ? 0u : head_kv_arr[il];
        sp.head_dim_k = head_dim_k;
        sp.head_dim_v = head_dim_v;
        sp.swa_window = (swa_window > 0 && swa_pattern[il] != 0) ? swa_window : 0u;
        sp.has_indexer = (indexer_head_dim > 0 && sp.n_head_kv > 0);
        kv_in.layers.push_back(sp);
        if (is_recurrent_layer) {
            recurrent_state_bytes += 3ULL * 1024ULL * 1024ULL * static_cast<uint64_t>(n_slots);
        }
    }

    const UmaKvComputeReserveResult resv = estimate_uma_kv_and_compute_bytes(kv_in);
    bud.kv_cache_bytes = resv.kv_cache_bytes + recurrent_state_bytes;
    bud.compute_buffer_bytes = resv.compute_buffer_bytes;
    return compute_uma_dense_gpu_layers(bud);
}

} // namespace

UmaDenseBudgetResult compute_uma_dense_gpu_layers_for_gguf_file(
    const std::string& gguf_path,
    const UmaDenseBudgetRequest& req) {
    UmaDenseBudgetResult empty_res;
    if (!req.enabled || req.gpu_working_set_bytes == 0 || gguf_path.empty()) {
        return empty_res;
    }
    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    struct gguf_context* gctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gctx) {
        return empty_res;
    }
    struct Guard {
        struct gguf_context* c = nullptr;
        ~Guard() { if (c) gguf_free(c); }
    } guard{gctx};

    std::vector<std::pair<std::string, uint64_t>> tensor_sizes;
    auto collect_tensors = [&](const struct gguf_context* c) {
        const int64_t n_tensors = gguf_get_n_tensors(c);
        tensor_sizes.reserve(tensor_sizes.size() + static_cast<size_t>(std::max<int64_t>(0, n_tensors)));
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char* tname = gguf_get_tensor_name(c, i);
            if (!tname) continue;
            tensor_sizes.emplace_back(tname, static_cast<uint64_t>(gguf_get_tensor_size(c, i)));
        }
    };
    collect_tensors(gctx);

    // Aggregate sibling split GGUF shards matching *-NNNNN-of-MMMMM.gguf.
    const std::string ext = ".gguf";
    if (gguf_path.size() > 19 && gguf_path.compare(gguf_path.size() - ext.size(), ext.size(), ext) == 0) {
        const std::string stem = gguf_path.substr(0, gguf_path.size() - ext.size());
        if (stem.size() > 15 && stem.compare(stem.size() - 9, 4, "-of-") == 0) {
            const std::string total_str = stem.substr(stem.size() - 5);
            const std::string shard_str = stem.substr(stem.size() - 14, 5);
            auto is_5_digits = [](const std::string& s) {
                if (s.size() != 5) return false;
                for (char c : s) if (c < '0' || c > '9') return false;
                return true;
            };
            if (stem[stem.size() - 15] == '-' && is_5_digits(total_str) && is_5_digits(shard_str)) {
                const uint32_t total_shards = static_cast<uint32_t>(std::stoul(total_str));
                const uint32_t cur_shard = static_cast<uint32_t>(std::stoul(shard_str));
                if (total_shards > 1 && total_shards <= 512) {
                    const std::string prefix = stem.substr(0, stem.size() - 14);
                    for (uint32_t s = 1; s <= total_shards; ++s) {
                        if (s == cur_shard) continue;
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "%05u-of-%05u.gguf", s, total_shards);
                        const std::string sp = prefix + buf;
                        struct gguf_context* sg = gguf_init_from_file(sp.c_str(), params);
                        if (sg) {
                            collect_tensors(sg);
                            gguf_free(sg);
                        }
                    }
                }
            }
        }
    }

    return compute_uma_dense_gpu_layers_from_gguf_and_tensors(gctx, tensor_sizes, req);
}

NativeSafeTensorsLoadResult load_safetensors_model_native(
    const std::string& path_or_manifest,
    const llama_model_params& mparams,
    bool verbose,
    const std::string& moe_quant,
    const std::string& dense_quant,
    const UmaDenseBudgetRequest* uma_budget,
    const SafeTensorsImatrixOptions* imat_opts) {
    std::string norm_moe_quant = "none";
    if (!normalize_moe_quant_mode(moe_quant, norm_moe_quant)) {
        throw std::runtime_error(
            "Unsupported --moe-quant mode '" + moe_quant +
            "' (expected none, auto, mixed, q2_k, q3_k, q4_0, iq3_xxs, iq2_s, iq2_xs, iq2_xxs, iq1_s, q2_0)");
    }
    std::string norm_dense_quant = "none";
    if (!normalize_dense_quant_mode(dense_quant, norm_dense_quant)) {
        throw std::runtime_error(
            "Unsupported --dense-quant mode '" + dense_quant +
            "' (expected none, q4_0, q4_k, q8_0)");
    }

    LoadPhaseProgress pre_prog(base_name(path_or_manifest));
    pre_prog.update(0.0, "preparing", true);
    const StageProgressFn stage_cb = [&](double ratio, std::string_view detail) {
        pre_prog.update(ratio, detail);
    };

    LoadedSourceModel src = load_source_model(path_or_manifest, true, stage_cb);
    std::string arch = resolve_convert_arch_name(src.config, src.text_config);
    const ModelConvertProfile& profile = get_model_convert_profile(arch);

    if (norm_moe_quant == "auto" && !profile.auto_moe_quant_override().empty()) {
        norm_moe_quant = std::string(profile.auto_moe_quant_override());
    } else if (norm_moe_quant == "auto") {
        uint64_t moe_elements = 0;
        uint64_t dense_bytes = 0;
        for (const auto& [raw_name, b] : src.bundles) {
            bool skipped = false;
            std::string s = strip_model_prefixes(raw_name, skipped);
            if (skipped || (!mparams.load_mtp && starts_with(s, "mtp."))) continue;
            if (s.find("per_layer_token_embd") != std::string::npos) continue;
            if (s.find("mlp.experts.") != std::string::npos) {
                uint64_t elems = 1;
                for (int64_t d : b.weight.shape) {
                    if (d > 0) elems *= static_cast<uint64_t>(d);
                }
                if (b.quant_type == "nvfp4") elems *= 8ULL;
                else if (b.quant_type == "mxfp8") elems *= 4ULL;
                moe_elements += elems;
            } else {
                uint64_t b_bytes = (b.weight.offset_end - b.weight.offset_begin);
                if (b.has_scale) b_bytes += (b.scale.offset_end - b.scale.offset_begin);
                if (norm_dense_quant != "none" && b.weight.shape.size() == 2) {
                    uint64_t ncols = static_cast<uint64_t>(b.weight.shape[1]);
                    uint64_t nrows = static_cast<uint64_t>(b.weight.shape[0]);
                    if (b.quant_type == "nvfp4") ncols *= 8ULL;
                    else if (b.quant_type == "mxfp8") ncols *= 4ULL;
                    if (ncols >= 256 && nrows >= 64) {
                        uint64_t elems = nrows * ncols;
                        const bool sensitive_bundle =
                            (s.find("embed_tokens.") != std::string::npos ||
                             s.find("embed.") != std::string::npos ||
                             s.find("lm_head.") != std::string::npos ||
                             s.find("head.weight") != std::string::npos ||
                             s.find("hyper_connection") != std::string::npos);
                        const bool already_compact =
                            (b.quant_type == "mxfp8" || b.quant_type == "nvfp4" ||
                             b.quant_type == "fp8_block32" || b.quant_type == "fp8_e8m0_row");
                        if (norm_dense_quant == "q4_0" || norm_dense_quant == "q4_k") {
                            if (sensitive_bundle && already_compact) {
                                // Keep native compact precision instead of 4-bit downgrade.
                            } else if (sensitive_bundle) {
                                b_bytes = (elems * 34ULL) / 32ULL;
                            } else {
                                b_bytes = (elems * 18ULL) / 32ULL;
                            }
                        } else if (norm_dense_quant == "q8_0") {
                            b_bytes = (elems * 34ULL) / 32ULL;
                        }
                    }
                }
                dense_bytes += b_bytes;
            }
        }
        uint64_t avail_ram = 0;
        uint64_t total_ram = 0;
        query_system_ram_bytes(avail_ram, total_ram);
        norm_moe_quant = select_auto_moe_quant_mode(moe_elements, dense_bytes, avail_ram, total_ram);
        if (moe_elements > 0) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "[phollama] --moe-quant auto: selected %s (avail %.1f / %.1f GiB RAM; override with --moe-quant q4_0|q3_k|mixed|q2_k)\n",
                         norm_moe_quant.c_str(),
                         static_cast<double>(avail_ram) / kGiB,
                         static_cast<double>(total_ram) / kGiB);
            std::fflush(stderr);
        }
    }

    struct gguf_context* gctx = gguf_init_empty();
    if (!gctx) {
        throw std::runtime_error("Failed to allocate empty gguf_context for native SafeTensors load");
    }
    struct GgufGuard {
        struct gguf_context* ctx = nullptr;
        ~GgufGuard() {
            if (ctx) gguf_free(ctx);
        }
    } gguard{gctx};

    GgufCtxKvWriter gkw(gctx);
    std::vector<VirtualTensorPlan> plans = populate_safetensors_kv_and_plans(
        gkw, src, arch, true, mparams.load_mtp, norm_moe_quant, norm_dense_quant, stage_cb);

    // Zero-RAM per-expert Direct-I/O streaming for 3D MLX affine-4 MoE tensors when --cpu-moe is active
    if (mparams.tensor_buft_overrides != nullptr && norm_moe_quant == "none") {
        for (auto& p : plans) {
            if (p.xform == TensorTransform::None &&
                p.ggml_type == kGgmlTypeQ4_1 &&
                p.bundle.quant_type == "mlx_affine4" &&
                p.bundle.has_scale && p.bundle.has_bias &&
                p.bundle.weight.shape.size() == 3 &&
                p.gguf_dims.size() == 3 &&
                p.gguf_name.find("_exps.weight") != std::string::npos) {
                const size_t n_exp = static_cast<size_t>(p.bundle.weight.shape[0]);
                const size_t exp_rows = static_cast<size_t>(p.bundle.weight.shape[1]);
                const size_t n_cols = static_cast<size_t>(p.gguf_dims[0]);
                const uint32_t gs = (p.bundle.group_size > 0) ? p.bundle.group_size : 64u;
                const size_t w_exp = exp_rows * (n_cols / 8) * 4;
                const size_t s_exp = exp_rows * (n_cols / gs) * 2;
                p.experts.clear();
                p.experts.reserve(n_exp);
                for (size_t e = 0; e < n_exp; ++e) {
                    StQuantBundle eb = p.bundle;
                    eb.weight.offset_begin = p.bundle.weight.offset_begin + static_cast<uint64_t>(e) * w_exp;
                    eb.weight.offset_end   = eb.weight.offset_begin + w_exp;
                    eb.scale.offset_begin  = p.bundle.scale.offset_begin + static_cast<uint64_t>(e) * s_exp;
                    eb.scale.offset_end    = eb.scale.offset_begin + s_exp;
                    eb.bias.offset_begin   = p.bundle.bias.offset_begin + static_cast<uint64_t>(e) * s_exp;
                    eb.bias.offset_end     = eb.bias.offset_begin + s_exp;
                    p.experts.push_back(std::move(eb));
                }
                p.xform = TensorTransform::ExternalMoeMxfp4;
            }
        }
    }

    ImatrixBundle imatrix;
    double moe_effective_bpw = 0.0;
    const bool explicit_imat = imat_opts && (!imat_opts->imatrix_path.empty() || !imat_opts->sensitivity_profile.empty());
    bool has_ext_moe_plan = false;
    for (const auto& p : plans) {
        if (p.xform == TensorTransform::ExternalMoeMxfp4) {
            has_ext_moe_plan = true;
            break;
        }
    }
    if (explicit_imat || norm_moe_quant != "none" || norm_dense_quant != "none" || has_ext_moe_plan) {
        ImatrixResolveOptions iro;
        iro.model_path = path_or_manifest;
        iro.arch = arch;
        iro.model_name = src.display_name;
        if (imat_opts) {
            iro.imatrix_path = imat_opts->imatrix_path;
            iro.auto_fetch = imat_opts->auto_fetch;
            iro.sensitivity_profile = imat_opts->sensitivity_profile;
        }
        imatrix = resolve_imatrix_for_model(iro);
    }
    if (norm_moe_quant == "mixed") {
        const float req_bpw = imat_opts ? imat_opts->moe_target_bpw : 0.0f;
        moe_effective_bpw = apply_sensitivity_mixed_moe_allocation(
            plans, src, imatrix, req_bpw, verbose);
    }

    llama_model_params mp_eff = mparams;
    int32_t resolved_gpu_layers = mparams.n_gpu_layers;
    if (uma_budget && uma_budget->enabled && mp_eff.n_gpu_layers > 0) {
        std::vector<std::pair<std::string, uint64_t>> tensor_sizes;
        tensor_sizes.reserve(plans.size());
        for (const auto& p : plans) {
            uint64_t bsz = p.byte_size;
            if ((p.ggml_type == kGgmlTypeMlxNvfp4 || p.ggml_type == kGgmlTypeMlxMxfp8) &&
                p.xform != TensorTransform::ConcatShardsQ4_0 &&
                p.xform != TensorTransform::ExternalMoeMxfp4 &&
                !p.gguf_dims.empty()) {
                const uint64_t n_cols = p.gguf_dims[0];
                uint64_t n_rows = 1;
                for (size_t i = 1; i < p.gguf_dims.size(); ++i) n_rows *= p.gguf_dims[i];
                const uint64_t s_row = (p.ggml_type == kGgmlTypeMlxNvfp4) ? (n_cols / 16) : (n_cols / 32);
                bsz += n_rows * s_row;
            }
            tensor_sizes.emplace_back(p.gguf_name, bsz);
        }
        const UmaDenseBudgetResult bres =
            compute_uma_dense_gpu_layers_from_gguf_and_tensors(gctx, tensor_sizes, *uma_budget);
        if (bres.capped) {
            mp_eff.n_gpu_layers = bres.gpu_layers;
            resolved_gpu_layers = bres.gpu_layers;
            pre_prog.clear();
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "[phollama] Dense text weights (%.2f GiB, %.2f GiB GPU-offloadable) exceed Metal/RAM budget "
                         "(budget %.2f GiB from %.2f GiB working set, %.2f GiB avail RAM, %.2f GiB KV, %.2f GiB compute); "
                         "auto-offloading %d/%u blocks%s (%.2f GiB) to GPU (override with --gpu-layers)\n",
                         static_cast<double>(bres.total_text_weight_bytes) / kGiB,
                         static_cast<double>(bres.gpu_offloadable_bytes) / kGiB,
                         static_cast<double>(bres.gpu_budget_bytes) / kGiB,
                         static_cast<double>(uma_budget->gpu_working_set_bytes) / kGiB,
                         static_cast<double>(uma_budget->avail_ram_bytes) / kGiB,
                         static_cast<double>(bres.kv_cache_bytes) / kGiB,
                         static_cast<double>(bres.compute_buffer_bytes) / kGiB,
                         bres.gpu_block_count,
                         bres.total_block_count,
                         (bres.gpu_layers > 0 ? " + output" : ""),
                         static_cast<double>(bres.gpu_weight_bytes) / kGiB);
            std::fflush(stderr);
        }
    }

    NativeSafeTensorsLoadResult out = load_native_plans_with_llama(
        path_or_manifest, src, std::move(arch), gctx, plans, mp_eff, verbose, norm_moe_quant, norm_dense_quant, &pre_prog,
        &imatrix, moe_effective_bpw);
    out.resolved_gpu_layers = resolved_gpu_layers;
    return out;
}
#endif

namespace {
thread_local LoadProgressSinkFn g_load_progress_sink;
} // namespace

ScopedLoadProgressSink::ScopedLoadProgressSink(LoadProgressSinkFn sink)
    : prev_(std::move(g_load_progress_sink)) {
    g_load_progress_sink = std::move(sink);
}

ScopedLoadProgressSink::~ScopedLoadProgressSink() {
    g_load_progress_sink = std::move(prev_);
}

void report_load_progress(std::string_view stage, double progress) {
    if (g_load_progress_sink) {
        g_load_progress_sink(stage, std::clamp(progress, 0.0, 1.0));
    }
}

namespace {

bool is_valid_local_dflash_draft(const std::string& p) {
    uint64_t fsz = 0;
    if (is_regular_file(p, &fsz)) {
        return fsz >= 4096ULL && detect_model_format(p) == ModelFormat::Gguf;
    }
#if defined(PHOLLAMA_HAS_LLAMACPP)
    if (is_dir(p)) {
        return safetensors_is_dflash_draft(p);
    }
#endif
    return false;
}

} // namespace

bool is_muse_glimmer_30b_target(const std::string& path_or_manifest) {
    try {
        const ModelFormat fmt = detect_model_format(path_or_manifest);
        bool check_st = (fmt == ModelFormat::SafeTensors);
        std::string gguf_path;

        if (fmt == ModelFormat::OllamaManifest) {
            OllamaManifestInfo mi;
            if (!parse_ollama_manifest(path_or_manifest, mi, nullptr)) {
                return false;
            }
            if (mi.is_gguf) {
                gguf_path = mi.gguf_blob_path;
            } else {
                check_st = true;
            }
        } else if (fmt == ModelFormat::Gguf) {
            gguf_path = path_or_manifest;
        }

        if (check_st) {
            LoadedSourceModel src = load_source_model(path_or_manifest, /*scan_tensors=*/false);
            const std::string arch = resolve_convert_arch_name(src.config, src.text_config);
            if (arch != "muse-glimmer") {
                return false;
            }
            const int64_t n_layers = get_hparam_int(src, {"num_hidden_layers"}, 0);
            const int64_t n_embd = get_hparam_int(src, {"hidden_size"}, 0);
            const int64_t vocab_sz = get_hparam_int(src, {"vocab_size"}, 0);
            return n_layers == 52 && n_embd == 6656 && vocab_sz == 202048;
        }

#if defined(PHOLLAMA_HAS_LLAMACPP)
        if (!gguf_path.empty()) {
            struct gguf_init_params params = {
                /*.no_alloc =*/ true,
                /*.ctx      =*/ nullptr,
            };
            struct gguf_context* gctx = gguf_init_from_file(gguf_path.c_str(), params);
            if (!gctx) {
                return false;
            }
            struct Guard {
                struct gguf_context* c = nullptr;
                ~Guard() { if (c) gguf_free(c); }
            } guard{gctx};

            const int64_t arch_kid = gguf_find_key(gctx, "general.architecture");
            if (arch_kid < 0 || gguf_get_kv_type(gctx, arch_kid) != GGUF_TYPE_STRING) {
                return false;
            }
            const std::string arch = gguf_get_val_str(gctx, arch_kid);
            if (arch != "muse-glimmer") {
                return false;
            }
            const uint32_t n_layers = gguf_get_u32_any(gctx, arch + ".block_count", 0u);
            const uint32_t n_embd = gguf_get_u32_any(gctx, arch + ".embedding_length", 0u);
            uint32_t vocab_sz = gguf_get_u32_any(gctx, arch + ".vocab_size", 0u);
            if (vocab_sz == 0) {
                const int64_t tok_kid = gguf_find_key(gctx, "tokenizer.ggml.tokens");
                if (tok_kid >= 0 && gguf_get_kv_type(gctx, tok_kid) == GGUF_TYPE_ARRAY) {
                    vocab_sz = static_cast<uint32_t>(gguf_get_arr_n(gctx, tok_kid));
                }
            }
            return n_layers == 52u && n_embd == 6656u && vocab_sz == 202048u;
        }
#else
        (void) gguf_path;
#endif
    } catch (...) {
    }
    return false;
}

bool is_qwen4_35b_a3b_target(const std::string& path_or_manifest) {
    const std::string low = ascii_lower(path_or_manifest);
    if (low.find("dflash") != std::string::npos ||
        low.find("draft") != std::string::npos ||
        low.find("assistant") != std::string::npos) {
        return false;
    }
    return low.find("qwen4-35b-a3b") != std::string::npos ||
           low.find("qwen4_35b_a3b") != std::string::npos ||
           low.find("qwen4:35b-a3b") != std::string::npos ||
           low.find("qwen4/35b-a3b") != std::string::npos;
}

std::string resolve_hyper_fast_companion_draft(const std::string& target_model_path,
                                               bool allow_pull,
                                               bool verbose) {
    const bool is_qwen4 = is_qwen4_35b_a3b_target(target_model_path);
    const bool is_muse = !is_qwen4 && is_muse_glimmer_30b_target(target_model_path);
    if (!is_muse && !is_qwen4) {
        return "";
    }

    const std::string target_parent = parent_path(target_model_path);
    const std::string target_grandparent = target_parent.empty() ? std::string() : parent_path(target_parent);
    const char* env_draft_dir = std::getenv("PHOLLAMA_DRAFT_DIR");
    const char* env_models_dir = std::getenv("PHOLLAMA_MODELS");
#ifdef _WIN32
    const char* env_home = std::getenv("USERPROFILE");
#else
    const char* env_home = std::getenv("HOME");
#endif

    if (is_qwen4) {
        static constexpr const char* kQwen4DraftFiles[] = {
            "dflash-Qwen4-35B-A3B-Q8_0.gguf",
            "Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            "Qwen4-35B-A3B-DFlash2-BF16.gguf",
            "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            "dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
            "Qwen4-35B-A3B-DFlash2",
        };
        std::vector<std::string> q_cands;
        auto push_dir = [&](const std::string& dir) {
            if (dir.empty()) return;
            for (const char* nm : kQwen4DraftFiles) {
                q_cands.push_back(join_path(dir, nm));
                q_cands.push_back(join_path(dir, std::string(".phollama-drafts/") + nm));
            }
        };
        push_dir(target_parent);
        if (target_grandparent != target_parent) push_dir(target_grandparent);
        if (env_draft_dir && env_draft_dir[0] != '\0') push_dir(env_draft_dir);
        if (env_home && env_home[0] != '\0') push_dir(join_path(env_home, ".phollama/drafts"));
        if (env_models_dir && env_models_dir[0] != '\0') push_dir(env_models_dir);
        // Check local Hugging Face hub cache snapshots before network auto-pull.
        if (env_home && env_home[0] != '\0') {
            const std::string hf_hub = join_path(env_home, ".cache/huggingface/hub");
            std::error_code ec;
            if (std::filesystem::is_directory(hf_hub, ec)) {
                for (const auto& ent : std::filesystem::directory_iterator(hf_hub, ec)) {
                    if (!ent.is_directory(ec)) continue;
                    const std::string bn = ascii_lower(ent.path().filename().string());
                    if (bn.find("qwen4-35b-a3b") == std::string::npos) continue;
                    const std::string snaps = join_path(ent.path().string(), "snapshots");
                    if (!std::filesystem::is_directory(snaps, ec)) continue;
                    for (const auto& sn : std::filesystem::directory_iterator(snaps, ec)) {
                        if (!sn.is_directory(ec)) continue;
                        push_dir(sn.path().string());
                        push_dir(join_path(sn.path().string(), "MTP"));
                    }
                }
            }
        }

        for (const auto& cand : q_cands) {
            if (is_valid_local_dflash_draft(cand)) {
                if (verbose) {
                    std::fprintf(stderr, "[phollama] found local Qwen4 companion DFlash2 draft '%s'\n", cand.c_str());
                    std::fflush(stderr);
                }
                return cand;
            }
        }
        if (!allow_pull || !has_pull_support()) {
            return "";
        }
        if (const char* nap = std::getenv("PHOLLAMA_NO_AUTO_PULL"); nap != nullptr && std::atoi(nap) != 0) {
            return "";
        }
        constexpr const char* kQwen4DraftPullSpec =
            "hf:unsloth/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf";
        constexpr uint64_t kQwen4MinPullFreeBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        std::vector<std::string> q_dl_dirs;
        if (env_draft_dir && env_draft_dir[0] != '\0') q_dl_dirs.emplace_back(env_draft_dir);
        if (env_home && env_home[0] != '\0') q_dl_dirs.push_back(join_path(env_home, ".phollama/drafts"));
        if (!target_parent.empty()) q_dl_dirs.push_back(join_path(target_parent, ".phollama-drafts"));
        if (env_models_dir && env_models_dir[0] != '\0') q_dl_dirs.push_back(join_path(env_models_dir, ".phollama-drafts"));
        std::string q_chosen_dir;
        for (const auto& dir : q_dl_dirs) {
            if (!mkdir_p(dir)) continue;
#ifdef _WIN32
            if (::_access(dir.c_str(), 2) != 0) continue;
#else
            if (::access(dir.c_str(), W_OK | X_OK) != 0) continue;
#endif
            if (dir_free_bytes(dir) >= kQwen4MinPullFreeBytes) {
                q_chosen_dir = dir;
                break;
            }
        }
        if (q_chosen_dir.empty()) {
            std::fprintf(stderr,
                         "[phollama] WARNING: --hyper-fast needs >= 2.0 GiB free to download Qwen4 DFlash2 draft; continuing with --fast\n");
            std::fflush(stderr);
            return "";
        }
        std::fprintf(stderr,
                     "[phollama] --hyper-fast: downloading Qwen4 companion DFlash2 draft (~411 MiB) -> %s\n",
                     q_chosen_dir.c_str());
        std::fflush(stderr);
        PullOptions popts;
        popts.models_dir = q_chosen_dir;
        popts.allow_resume = true;
        popts.verify_magic = true;
        try {
            PullResult res = pull_model(kQwen4DraftPullSpec, popts, [&](const PullProgress& p) {
                if (p.status == "downloading" && p.total_bytes > 0) {
                    const double ratio = static_cast<double>(p.completed_bytes) / static_cast<double>(p.total_bytes);
                    report_load_progress("downloading companion draft", std::clamp(ratio, 0.0, 1.0));
                }
                return true;
            });
            return res.saved_path;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "[phollama] WARNING: --hyper-fast Qwen4 companion draft download failed (%s); continuing with --fast\n",
                         e.what());
            std::fflush(stderr);
            return "";
        }
    }

    constexpr const char* kDraftFilename = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    constexpr const char* kDraftPullSpec =
        "hf:meta-models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    constexpr uint64_t kMinPullFreeBytes = 3ULL * 1024ULL * 1024ULL * 1024ULL;

    bool target_is_safetensors = false;
    try {
        const ModelFormat fmt = detect_model_format(target_model_path);
        if (fmt == ModelFormat::SafeTensors) {
            target_is_safetensors = true;
        } else if (fmt == ModelFormat::OllamaManifest) {
            OllamaManifestInfo mi;
            if (parse_ollama_manifest(target_model_path, mi, nullptr) && !mi.is_gguf) {
                target_is_safetensors = true;
            }
        }
    } catch (...) {
    }

    std::vector<std::string> candidates;
    auto push_assistant_candidates = [&]() {
        if (env_draft_dir && env_draft_dir[0] != '\0') {
            candidates.push_back(join_path(env_draft_dir, "Muse-Glimmer-1.5-30B-assistant"));
        }
        if (!target_parent.empty()) {
            candidates.push_back(join_path(target_parent, "Muse-Glimmer-1.5-30B-assistant"));
        }
        if (env_home && env_home[0] != '\0') {
            candidates.push_back(join_path(env_home, ".phollama/drafts/Muse-Glimmer-1.5-30B-assistant"));
        }
        if (env_models_dir && env_models_dir[0] != '\0') {
            candidates.push_back(join_path(env_models_dir, "Muse-Glimmer-1.5-30B-assistant"));
        }
    };
    auto push_gguf_candidates = [&]() {
        if (env_draft_dir && env_draft_dir[0] != '\0') {
            candidates.push_back(join_path(env_draft_dir, kDraftFilename));
        }
        if (env_home && env_home[0] != '\0') {
            candidates.push_back(join_path(env_home, std::string(".phollama/drafts/") + kDraftFilename));
        }
        if (!target_parent.empty()) {
            candidates.push_back(join_path(target_parent, std::string(".phollama-drafts/") + kDraftFilename));
            candidates.push_back(join_path(target_parent, kDraftFilename));
        }
        if (env_models_dir && env_models_dir[0] != '\0') {
            candidates.push_back(join_path(env_models_dir, std::string(".phollama-drafts/") + kDraftFilename));
            candidates.push_back(join_path(env_models_dir, kDraftFilename));
        }
    };
    auto push_nvfp4_candidates = [&]() {
        if (env_draft_dir && env_draft_dir[0] != '\0') {
            candidates.push_back(join_path(env_draft_dir, "Muse-Glimmer-1.5-30B-NVFP4-assistant"));
        }
        if (!target_parent.empty()) {
            candidates.push_back(join_path(target_parent, "Muse-Glimmer-1.5-30B-NVFP4-assistant"));
        }
    };
    if (target_is_safetensors) {
        push_assistant_candidates();
        push_gguf_candidates();
        push_nvfp4_candidates();
    } else {
        push_gguf_candidates();
        push_assistant_candidates();
        push_nvfp4_candidates();
    }

    for (const auto& cand : candidates) {
        if (is_valid_local_dflash_draft(cand)) {
            if (verbose) {
                std::fprintf(stderr, "[phollama] --hyper-fast: found local companion draft '%s'\n", cand.c_str());
                std::fflush(stderr);
            }
            return cand;
        }
    }

    if (!allow_pull || !has_pull_support()) {
        return "";
    }
    if (const char* nap = std::getenv("PHOLLAMA_NO_AUTO_PULL"); nap != nullptr && std::atoi(nap) != 0) {
        return "";
    }

    std::vector<std::string> dl_dirs;
    if (env_draft_dir && env_draft_dir[0] != '\0') {
        dl_dirs.emplace_back(env_draft_dir);
    }
    if (env_home && env_home[0] != '\0') {
        dl_dirs.push_back(join_path(env_home, ".phollama/drafts"));
    }
    if (!target_parent.empty()) {
        dl_dirs.push_back(join_path(target_parent, ".phollama-drafts"));
    }
    if (env_models_dir && env_models_dir[0] != '\0') {
        dl_dirs.push_back(join_path(env_models_dir, ".phollama-drafts"));
    }

    std::string chosen_dir;
    for (const auto& dir : dl_dirs) {
        if (!mkdir_p(dir)) continue;
#ifdef _WIN32
        if (::_access(dir.c_str(), 2) != 0) continue;
#else
        if (::access(dir.c_str(), W_OK | X_OK) != 0) continue;
#endif
        if (dir_free_bytes(dir) >= kMinPullFreeBytes) {
            chosen_dir = dir;
            break;
        }
    }

    if (chosen_dir.empty()) {
        std::fprintf(stderr,
                     "[phollama] WARNING: --hyper-fast needs >= 3.0 GiB free to download companion DFlash2 draft '%s'; continuing with --fast\n",
                     kDraftFilename);
        std::fflush(stderr);
        return "";
    }

    std::fprintf(stderr,
                 "[phollama] --hyper-fast: downloading companion DFlash2 draft '%s' (~1.75 GiB) -> %s\n",
                 kDraftFilename, chosen_dir.c_str());
    std::fflush(stderr);

    PullOptions popts;
    popts.models_dir = chosen_dir;
    popts.allow_resume = true;
    popts.verify_magic = true;

    try {
        uint64_t last_pct = 999;
        PullResult res = pull_model(kDraftPullSpec, popts, [&](const PullProgress& p) {
            if (p.status == "downloading" && p.total_bytes > 0) {
                const uint64_t pct = (p.completed_bytes * 100ULL) / p.total_bytes;
                const double ratio = static_cast<double>(p.completed_bytes) / static_cast<double>(p.total_bytes);
                report_load_progress("downloading companion draft", std::clamp(ratio, 0.0, 1.0));
                if (pct != last_pct && (pct % 10 == 0 || pct == 100)) {
                    last_pct = pct;
                    std::fprintf(stderr,
                                 "[phollama] downloading %s: %llu%% (%s / %s)\n",
                                 p.filename.c_str(),
                                 static_cast<unsigned long long>(pct),
                                 format_bytes_human(p.completed_bytes).c_str(),
                                 format_bytes_human(p.total_bytes).c_str());
                    std::fflush(stderr);
                }
            }
            return true;
        });
        return res.saved_path;
    } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "[phollama] WARNING: --hyper-fast companion draft download failed (%s); continuing with --fast\n",
                     e.what());
        std::fflush(stderr);
        return "";
    }
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
namespace {

std::vector<std::string> expand_gguf_split_paths(const std::string& path) {
    const std::string ext = ".gguf";
    if (path.size() > 19 && path.compare(path.size() - ext.size(), ext.size(), ext) == 0) {
        const std::string stem = path.substr(0, path.size() - ext.size());
        if (stem.size() > 15 && stem.compare(stem.size() - 9, 4, "-of-") == 0) {
            const std::string total_str = stem.substr(stem.size() - 5);
            const std::string shard_str = stem.substr(stem.size() - 14, 5);
            auto is_5_digits = [](const std::string& s) {
                if (s.size() != 5) return false;
                for (char c : s) {
                    if (c < '0' || c > '9') return false;
                }
                return true;
            };
            if (stem[stem.size() - 15] == '-' && is_5_digits(total_str) && is_5_digits(shard_str)) {
                const uint32_t total_shards = static_cast<uint32_t>(std::stoul(total_str));
                if (total_shards > 1 && total_shards <= 512) {
                    const std::string prefix = stem.substr(0, stem.size() - 14);
                    std::vector<std::string> out;
                    out.reserve(total_shards);
                    for (uint32_t s = 1; s <= total_shards; ++s) {
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "%05u-of-%05u.gguf", s, total_shards);
                        std::string sp = prefix + buf;
                        if (!is_regular_file(sp)) {
                            throw std::runtime_error("Missing GGUF split shard: " + sp);
                        }
                        out.push_back(std::move(sp));
                    }
                    return out;
                }
            }
        }
    }
    return {path};
}

std::string get_gguf_str_or_empty(const gguf_context* gctx, const char* key) {
    if (!gctx || !key) return "";
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0 || gguf_get_kv_type(gctx, kid) != GGUF_TYPE_STRING) return "";
    const char* s = gguf_get_val_str(gctx, kid);
    return s ? std::string(s) : std::string();
}

enum ggml_type moe_quant_str_to_ggml_type(const std::string& norm_mode) {
    if (norm_mode == "q4_0") return GGML_TYPE_Q4_0;
    if (norm_mode == "q2_k") return GGML_TYPE_Q2_K;
    if (norm_mode == "q3_k") return GGML_TYPE_Q3_K;
    if (norm_mode == "q2_0") return GGML_TYPE_Q2_0;
    if (norm_mode == "iq2_s") return GGML_TYPE_IQ2_S;
    if (norm_mode == "iq2_xs") return GGML_TYPE_IQ2_XS;
    if (norm_mode == "iq2_xxs") return GGML_TYPE_IQ2_XXS;
    if (norm_mode == "iq3_xxs") return GGML_TYPE_IQ3_XXS;
    if (norm_mode == "iq1_s") return GGML_TYPE_IQ1_S;
    return GGML_TYPE_Q4_0;
}

enum ggml_type dense_quant_str_to_ggml_type(const std::string& norm_mode) {
    if (norm_mode == "q4_0") return GGML_TYPE_Q4_0;
    if (norm_mode == "q4_k") return GGML_TYPE_Q4_K;
    if (norm_mode == "q8_0") return GGML_TYPE_Q8_0;
    return GGML_TYPE_F16;
}

void dequant_rows_to_f32(enum ggml_type type,
                         const uint8_t* src,
                         float* dst,
                         size_t n_rows,
                         size_t n_cols) {
    if (n_rows == 0 || n_cols == 0) return;
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, n_rows * n_cols * sizeof(float));
        return;
    }
    if (type == GGML_TYPE_F16) {
        const auto* h = reinterpret_cast<const ggml_fp16_t*>(src);
        ggml_fp16_to_fp32_row(h, dst, static_cast<int64_t>(n_rows * n_cols));
        return;
    }
    if (type == GGML_TYPE_BF16) {
        const auto* b = reinterpret_cast<const ggml_bf16_t*>(src);
        ggml_bf16_to_fp32_row(b, dst, static_cast<int64_t>(n_rows * n_cols));
        return;
    }
    const struct ggml_type_traits* traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) {
        throw std::runtime_error(std::string("Cannot dequantize tensor type '") +
                                 (ggml_type_name(type) ? ggml_type_name(type) : "unknown") +
                                 "' for on-the-fly weight merge");
    }
    const size_t src_row_bytes = ggml_row_size(type, static_cast<int64_t>(n_cols));
    for (size_t r = 0; r < n_rows; ++r) {
        traits->to_float(src + r * src_row_bytes, dst + r * n_cols, static_cast<int64_t>(n_cols));
    }
}

void encode_rows_from_f32(enum ggml_type type,
                          const float* src,
                          uint8_t* dst,
                          size_t n_rows,
                          size_t n_cols) {
    if (n_rows == 0 || n_cols == 0) return;
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, n_rows * n_cols * sizeof(float));
        return;
    }
    if (type == GGML_TYPE_F16) {
        auto* h = reinterpret_cast<ggml_fp16_t*>(dst);
        ggml_fp32_to_fp16_row(src, h, static_cast<int64_t>(n_rows * n_cols));
        return;
    }
    if (type == GGML_TYPE_BF16) {
        auto* b = reinterpret_cast<ggml_bf16_t*>(dst);
        ggml_fp32_to_bf16_row(src, b, static_cast<int64_t>(n_rows * n_cols));
        return;
    }
    const size_t dst_row_bytes = ggml_row_size(type, static_cast<int64_t>(n_cols));
    const size_t expected = n_rows * dst_row_bytes;
    const size_t written = ggml_quantize_chunk(
        type, src, dst, 0, static_cast<int64_t>(n_rows), static_cast<int64_t>(n_cols), nullptr);
    if (written != expected) {
        throw std::runtime_error(std::string("ggml_quantize_chunk size mismatch for type '") +
                                 (ggml_type_name(type) ? ggml_type_name(type) : "unknown") + "'");
    }
}

bool is_float_or_quant_type(enum ggml_type t) {
    return t != GGML_TYPE_I8 && t != GGML_TYPE_I16 && t != GGML_TYPE_I32 && t != GGML_TYPE_I64;
}

bool can_preserve_merge_type(enum ggml_type t, int64_t ne0) {
    if (t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) return true;
    if (static_cast<uint32_t>(t) == kGgmlTypeMlxNvfp4 || static_cast<uint32_t>(t) == kGgmlTypeMlxMxfp8) {
        return false;
    }
    if (!is_float_or_quant_type(t)) return false;
    if (ggml_quantize_requires_imatrix(t)) return false;
    const int64_t bs = ggml_blck_size(t);
    if (bs <= 0 || (ne0 % bs) != 0) return false;
    const struct ggml_type_traits* traits = ggml_get_type_traits(t);
    return traits != nullptr && traits->to_float != nullptr;
}

struct MergeSourceTensorEntry {
    std::string name;
    enum ggml_type type = GGML_TYPE_F32;
    int32_t n_dims = 1;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t byte_size = 0;
    bool is_virtual = false;
    std::string file_path;
    uint64_t abs_offset = 0;
};

struct MergeSourceReader {
    std::string original_path;
    std::vector<gguf_context*> gctxs;
    std::vector<ggml_context*> meta_ctxs;
    gguf_context* primary_gctx = nullptr;
    std::shared_ptr<VirtualGgufStreamState> virtual_state;
    std::string arch;
    std::string display_name;
    std::string chat_template_override;
    ModelSamplingDefaults default_sampling;
    uint64_t total_weight_bytes = 0;
    std::vector<std::string> ordered_names;
    std::unordered_map<std::string, MergeSourceTensorEntry> tensors;
    mutable std::mutex io_mtx;

    ~MergeSourceReader() {
        for (ggml_context* mc : meta_ctxs) {
            if (mc) ggml_free(mc);
        }
        for (gguf_context* g : gctxs) {
            if (g) gguf_free(g);
        }
    }

    void open(const std::string& path_or_manifest) {
        original_path = path_or_manifest;
        const ModelFormat fmt = detect_model_format(path_or_manifest);
        bool use_virtual = false;
        std::string gguf_entry_path;

        if (fmt == ModelFormat::OllamaManifest) {
            OllamaManifestInfo mi;
            std::string merr;
            if (!parse_ollama_manifest(path_or_manifest, mi, &merr)) {
                throw std::runtime_error("Invalid Ollama manifest '" + path_or_manifest + "': " + merr);
            }
            display_name = mi.model_id;
            if (mi.is_gguf) {
                gguf_entry_path = mi.gguf_blob_path;
                if (!mi.template_blob_path.empty() && is_regular_file(mi.template_blob_path)) {
                    chat_template_override = read_text_file(mi.template_blob_path, 1024 * 1024);
                }
                if (!mi.params_blob_path.empty() && is_regular_file(mi.params_blob_path)) {
                    try {
                        apply_sampling_defaults_from_json(
                            JsonValue::parse(read_text_file(mi.params_blob_path, 256 * 1024)),
                            default_sampling);
                    } catch (...) {
                    }
                }
            } else {
                use_virtual = true;
            }
        } else if (fmt == ModelFormat::SafeTensors) {
            use_virtual = true;
        } else if (fmt == ModelFormat::Gguf) {
            gguf_entry_path = path_or_manifest;
        } else {
            throw std::runtime_error("Unsupported model format for weight merge: " + path_or_manifest);
        }

        if (use_virtual) {
            BuiltVirtualGguf built = build_virtual_gguf(path_or_manifest);
            virtual_state = std::move(built.state);
            arch = std::move(built.resolved_arch);
            if (display_name.empty()) display_name = std::move(built.resolved_name);
            if (chat_template_override.empty()) chat_template_override = std::move(built.chat_template_override);
            total_weight_bytes = built.total_weight_bytes;

            ggml_context* mctx = nullptr;
            struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &mctx };
            gguf_context* gctx = gguf_init_from_buffer(
                virtual_state->header_bytes.data(), virtual_state->header_bytes.size(), gp);
            if (!gctx) {
                if (mctx) ggml_free(mctx);
                throw std::runtime_error("Failed to parse virtual GGUF header for: " + path_or_manifest);
            }
            if (mctx) meta_ctxs.push_back(mctx);
            gctxs.push_back(gctx);
            primary_gctx = gctx;

            const int64_t n_t = gguf_get_n_tensors(gctx);
            ordered_names.reserve(static_cast<size_t>(std::max<int64_t>(0, n_t)));
            for (int64_t i = 0; i < n_t; ++i) {
                MergeSourceTensorEntry e;
                e.name = gguf_get_tensor_name(gctx, i);
                e.type = gguf_get_tensor_type(gctx, i);
                const int64_t* ne = gguf_get_tensor_ne(gctx, i);
                e.n_dims = 1;
                for (int d = 0; d < 4; ++d) {
                    e.ne[d] = (ne && ne[d] > 0) ? ne[d] : 1;
                    if (e.ne[d] > 1) e.n_dims = d + 1;
                }
                ggml_tensor* cur = mctx ? ggml_get_tensor(mctx, e.name.c_str()) : nullptr;
                if (cur) {
                    e.n_dims = ggml_n_dims(cur);
                }
                e.byte_size = static_cast<uint64_t>(gguf_get_tensor_size(gctx, i));
                e.is_virtual = true;
                e.abs_offset = static_cast<uint64_t>(gguf_get_tensor_offset(gctx, i));
                ordered_names.push_back(e.name);
                tensors.emplace(e.name, std::move(e));
            }
            return;
        }

        const std::vector<std::string> shards = expand_gguf_split_paths(gguf_entry_path);
        for (size_t si = 0; si < shards.size(); ++si) {
            ggml_context* mctx = nullptr;
            struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &mctx };
            gguf_context* gctx = gguf_init_from_file(shards[si].c_str(), gp);
            if (!gctx) {
                if (mctx) ggml_free(mctx);
                throw std::runtime_error("Failed to open GGUF file for weight merge: " + shards[si]);
            }
            if (mctx) meta_ctxs.push_back(mctx);
            gctxs.push_back(gctx);
            if (si == 0) {
                primary_gctx = gctx;
                arch = get_gguf_str_or_empty(gctx, "general.architecture");
                if (arch.empty()) arch = "llama";
                if (display_name.empty()) {
                    display_name = get_gguf_str_or_empty(gctx, "general.name");
                    if (display_name.empty()) display_name = base_name(path_or_manifest);
                }
            }
            const uint64_t data_off = static_cast<uint64_t>(gguf_get_data_offset(gctx));
            const int64_t n_t = gguf_get_n_tensors(gctx);
            for (int64_t i = 0; i < n_t; ++i) {
                MergeSourceTensorEntry e;
                e.name = gguf_get_tensor_name(gctx, i);
                e.type = gguf_get_tensor_type(gctx, i);
                const int64_t* ne = gguf_get_tensor_ne(gctx, i);
                e.n_dims = 1;
                for (int d = 0; d < 4; ++d) {
                    e.ne[d] = (ne && ne[d] > 0) ? ne[d] : 1;
                    if (e.ne[d] > 1) e.n_dims = d + 1;
                }
                ggml_tensor* cur = mctx ? ggml_get_tensor(mctx, e.name.c_str()) : nullptr;
                if (cur) {
                    e.n_dims = ggml_n_dims(cur);
                }
                e.byte_size = static_cast<uint64_t>(gguf_get_tensor_size(gctx, i));
                e.is_virtual = false;
                e.file_path = shards[si];
                e.abs_offset = data_off + static_cast<uint64_t>(gguf_get_tensor_offset(gctx, i));
                total_weight_bytes += e.byte_size;
                if (tensors.find(e.name) == tensors.end()) {
                    ordered_names.push_back(e.name);
                    tensors.emplace(e.name, std::move(e));
                }
            }
        }
    }

    void read_bytes(const MergeSourceTensorEntry& entry,
                    uint64_t byte_offset,
                    uint8_t* dst,
                    size_t n_bytes) const {
        if (n_bytes == 0) return;
        if (entry.is_virtual) {
            std::lock_guard<std::mutex> lk(io_mtx);
            virtual_state->pos = virtual_state->data_start_offset + entry.abs_offset + byte_offset;
            size_t done = 0;
            while (done < n_bytes) {
                const int chunk = static_cast<int>(std::min<size_t>(n_bytes - done, 64ULL * 1024ULL * 1024ULL));
                const int got = virtual_state->read(reinterpret_cast<char*>(dst + done), chunk);
                if (got <= 0) {
                    throw std::runtime_error("Short read from virtual SafeTensors tensor '" + entry.name + "'");
                }
                done += static_cast<size_t>(got);
            }
            return;
        }
        read_file_slice(entry.file_path, entry.abs_offset + byte_offset, dst, n_bytes);
    }
};

} // namespace

NativeSafeTensorsLoadResult load_merged_model_native(
    const std::vector<std::string>& source_paths,
    const std::vector<float>& weights,
    const std::string& merge_method,
    float slerp_t,
    bool slerp_t_explicit,
    const llama_model_params& mparams,
    bool verbose,
    const std::string& moe_quant,
    const std::string& dense_quant,
    const UmaDenseBudgetRequest* uma_budget,
    const SafeTensorsImatrixOptions* imat_opts) {
    (void)imat_opts;
    if (source_paths.size() < 2) {
        throw std::runtime_error("On-the-fly weight merge requires at least 2 source models");
    }

    std::string method = merge_method;
    for (char& c : method) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (method.empty()) method = "linear";
    if (method != "linear" && method != "slerp") {
        throw std::runtime_error("Unsupported weight merge method '" + merge_method + "' (expected linear or slerp)");
    }
    if (method == "slerp" && source_paths.size() != 2) {
        throw std::runtime_error("SLERP weight merge requires exactly 2 models");
    }

    std::string norm_moe_quant = "none";
    if (!normalize_moe_quant_mode(moe_quant, norm_moe_quant)) {
        throw std::runtime_error("Unsupported --moe-quant mode '" + moe_quant + "'");
    }
    std::string norm_dense_quant = "none";
    if (!normalize_dense_quant_mode(dense_quant, norm_dense_quant)) {
        throw std::runtime_error("Unsupported --dense-quant mode '" + dense_quant + "'");
    }

    std::vector<float> eff_weights;
    float eff_slerp_t = 0.5f;
    if (method == "slerp") {
        if (slerp_t_explicit) {
            if (!std::isfinite(slerp_t)) {
                throw std::runtime_error("SLERP t must be finite");
            }
            eff_slerp_t = std::clamp(slerp_t, 0.0f, 1.0f);
        } else if (weights.size() == 2 && (weights[0] + weights[1]) > 1e-9f) {
            eff_slerp_t = std::clamp(weights[1] / (weights[0] + weights[1]), 0.0f, 1.0f);
        }
        eff_weights = {1.0f - eff_slerp_t, eff_slerp_t};
    } else {
        if (weights.empty()) {
            eff_weights.assign(source_paths.size(), 1.0f / static_cast<float>(source_paths.size()));
        } else {
            if (weights.size() != source_paths.size()) {
                throw std::runtime_error("Weight merge weights count (" + std::to_string(weights.size()) +
                                         ") must match source model count (" + std::to_string(source_paths.size()) + ")");
            }
            for (float w : weights) {
                if (!std::isfinite(w)) {
                    throw std::runtime_error("Weight merge weights must be finite numbers");
                }
            }
            eff_weights = weights;
        }
    }

    LoadPhaseProgress pre_prog("weight-merge");
    pre_prog.update(0.0, "inspecting merge sources", true);

    std::vector<std::unique_ptr<MergeSourceReader>> readers;
    readers.reserve(source_paths.size());
    for (size_t i = 0; i < source_paths.size(); ++i) {
        auto r = std::make_unique<MergeSourceReader>();
        r->open(source_paths[i]);
        readers.push_back(std::move(r));
    }

    const MergeSourceReader& src0 = *readers[0];
    for (size_t i = 1; i < readers.size(); ++i) {
        if (readers[i]->arch != src0.arch) {
            throw std::runtime_error(
                "Architecture mismatch for on-the-fly weight merge: '" + src0.arch +
                "' vs '" + readers[i]->arch + "' (" + source_paths[i] + ")");
        }
    }

    // Clone KV metadata into a fresh KV-only gguf_context (no tensor entries)
    gguf_context* meta_gctx = gguf_init_empty();
    if (!meta_gctx) {
        throw std::runtime_error("Failed to allocate empty gguf_context for weight merge");
    }
    struct GgufGuard {
        gguf_context* c = nullptr;
        ~GgufGuard() { if (c) gguf_free(c); }
    } meta_guard{meta_gctx};
    gguf_set_kv(meta_gctx, src0.primary_gctx);

    llama_model_params mp_eff = mparams;
    bool skip_mtp = !mparams.load_mtp;
    if (!skip_mtp) {
        for (const std::string& tname : src0.ordered_names) {
            if (!starts_with(tname, "mtp.")) continue;
            for (size_t i = 1; i < readers.size(); ++i) {
                if (readers[i]->tensors.find(tname) == readers[i]->tensors.end()) {
                    skip_mtp = true;
                    break;
                }
            }
            if (skip_mtp) break;
        }
    }
    if (skip_mtp) mp_eff.load_mtp = false;

    struct MergedTensorPlan {
        std::string name;
        enum ggml_type out_type = GGML_TYPE_F32;
        int32_t n_dims = 1;
        int64_t ne[4] = {1, 1, 1, 1};
        uint64_t out_bytes = 0;
        bool copy_source0_only = false;
        std::vector<const MergeSourceTensorEntry*> src_entries;
    };

    std::vector<MergedTensorPlan> plans;
    plans.reserve(src0.ordered_names.size());
    std::unordered_map<std::string, const MergedTensorPlan*> plan_by_name;
    plan_by_name.reserve(src0.ordered_names.size());
    uint64_t total_out_bytes = 0;
    uint64_t trunk_n_elements = 0;
    uint64_t trunk_n_bytes = 0;

    for (const std::string& tname : src0.ordered_names) {
        if (skip_mtp && starts_with(tname, "mtp.")) continue;
        const auto& e0 = src0.tensors.at(tname);
        MergedTensorPlan mp;
        mp.name = tname;
        mp.n_dims = e0.n_dims;
        for (int d = 0; d < 4; ++d) mp.ne[d] = e0.ne[d];
        mp.src_entries.reserve(readers.size());
        mp.src_entries.push_back(&e0);

        for (size_t i = 1; i < readers.size(); ++i) {
            auto it = readers[i]->tensors.find(tname);
            if (it == readers[i]->tensors.end()) {
                throw std::runtime_error(
                    "Tensor '" + tname + "' present in model 0 is missing in model " +
                    std::to_string(i) + " (" + source_paths[i] + ")");
            }
            const auto& ei = it->second;
            for (int d = 0; d < 4; ++d) {
                if (ei.ne[d] != e0.ne[d]) {
                    throw std::runtime_error(
                        "Tensor shape mismatch for '" + tname + "' between model 0 [" +
                        std::to_string(e0.ne[0]) + "," + std::to_string(e0.ne[1]) + "," +
                        std::to_string(e0.ne[2]) + "," + std::to_string(e0.ne[3]) + "] and model " +
                        std::to_string(i) + " [" +
                        std::to_string(ei.ne[0]) + "," + std::to_string(ei.ne[1]) + "," +
                        std::to_string(ei.ne[2]) + "," + std::to_string(ei.ne[3]) + "]");
                }
            }
            mp.src_entries.push_back(&ei);
        }

        if (!is_float_or_quant_type(e0.type)) {
            mp.out_type = e0.type;
            mp.copy_source0_only = true;
        } else {
            const bool is_1d = (e0.n_dims == 1);
            const bool is_norm_or_bias =
                (tname.find("_norm.weight") != std::string::npos || ends_with(tname, ".bias"));
            const bool is_moe_exp = (tname.find("_exps") != std::string::npos);
            const bool is_embd = (tname == "token_embd.weight");

            enum ggml_type chosen = GGML_TYPE_F16;
            if (is_1d || is_norm_or_bias) {
                chosen = (e0.type == GGML_TYPE_F32 || e0.type == GGML_TYPE_F16 || e0.type == GGML_TYPE_BF16)
                             ? e0.type
                             : GGML_TYPE_F32;
            } else if (is_moe_exp && norm_moe_quant != "none" && norm_moe_quant != "auto" && norm_moe_quant != "mixed") {
                const enum ggml_type q = moe_quant_str_to_ggml_type(norm_moe_quant);
                const int64_t bs = ggml_blck_size(q);
                chosen = (bs > 0 && (e0.ne[0] % bs) == 0) ? q : GGML_TYPE_Q8_0;
            } else if (!is_moe_exp && norm_dense_quant != "none" &&
                       !is_precision_sensitive_dense_tensor(tname, is_embd)) {
                const enum ggml_type q = dense_quant_str_to_ggml_type(norm_dense_quant);
                const int64_t bs = ggml_blck_size(q);
                chosen = (bs > 0 && (e0.ne[0] % bs) == 0) ? q : GGML_TYPE_Q8_0;
            } else if (can_preserve_merge_type(e0.type, e0.ne[0])) {
                chosen = e0.type;
            } else if ((e0.ne[0] % 256) == 0) {
                chosen = GGML_TYPE_Q4_K;
            } else if ((e0.ne[0] % 32) == 0) {
                chosen = GGML_TYPE_Q8_0;
            } else {
                chosen = GGML_TYPE_F16;
            }
            mp.out_type = chosen;
        }

        const size_t row_bytes = ggml_row_size(mp.out_type, mp.ne[0]);
        uint64_t n_rows = 1;
        for (int d = 1; d < 4; ++d) n_rows *= static_cast<uint64_t>(mp.ne[d]);
        mp.out_bytes = row_bytes * n_rows;
        total_out_bytes += mp.out_bytes;
        if (!starts_with(tname, "mtp.")) {
            trunk_n_elements += static_cast<uint64_t>(mp.ne[0]) * n_rows;
            trunk_n_bytes += mp.out_bytes;
        }
        plans.push_back(std::move(mp));
    }

    for (const auto& p : plans) {
        plan_by_name.emplace(p.name, &p);
    }

    int32_t resolved_gpu_layers = mparams.n_gpu_layers;
    if (uma_budget && uma_budget->enabled && mp_eff.n_gpu_layers > 0) {
        std::vector<std::pair<std::string, uint64_t>> tensor_sizes;
        tensor_sizes.reserve(plans.size());
        for (const auto& p : plans) {
            tensor_sizes.emplace_back(p.name, p.out_bytes);
        }
        const UmaDenseBudgetResult bres =
            compute_uma_dense_gpu_layers_from_gguf_and_tensors(meta_gctx, tensor_sizes, *uma_budget);
        if (bres.capped) {
            mp_eff.n_gpu_layers = bres.gpu_layers;
            resolved_gpu_layers = bres.gpu_layers;
        }
    }

    std::vector<llama_external_tensor_source> sources;
    sources.reserve(plans.size());
    for (const auto& p : plans) {
        llama_external_tensor_source es{};
        es.name = p.name.c_str();
        es.type = p.out_type;
        es.n_dims = p.n_dims;
        for (int d = 0; d < 4; ++d) es.ne[d] = p.ne[d];
        sources.push_back(es);
    }

    struct MergeCallbackCtx {
        const std::vector<std::unique_ptr<MergeSourceReader>>& readers;
        const std::unordered_map<std::string, const MergedTensorPlan*>& plan_by_name;
        const std::vector<float>& eff_weights;
        std::string method;
        float slerp_t;
        uint64_t total_out_bytes;
        std::atomic<uint64_t> done_out_bytes{0};
        std::mutex progress_mtx;
    } cb_ctx{readers, plan_by_name, eff_weights, method, eff_slerp_t, total_out_bytes, 0, {}};

    auto set_tensor_cb = [](struct ggml_tensor* t, void* userdata) {
        auto* ctx = static_cast<MergeCallbackCtx*>(userdata);
        const std::string tname = ggml_get_name(t);
        auto it = ctx->plan_by_name.find(tname);
        if (it == ctx->plan_by_name.end()) {
            throw std::runtime_error("Unexpected tensor requested during weight merge: " + tname);
        }
        const MergedTensorPlan& p = *it->second;
        const size_t n_cols = static_cast<size_t>(p.ne[0]);
        size_t n_rows = 1;
        for (int d = 1; d < 4; ++d) n_rows *= static_cast<size_t>(p.ne[d]);
        const size_t dst_row_bytes = ggml_row_size(p.out_type, p.ne[0]);

        constexpr size_t kChunkRows = 512;
        const size_t k = ctx->readers.size();

        if (p.copy_source0_only) {
            std::vector<uint8_t> raw_buf(std::min(n_rows, kChunkRows) * dst_row_bytes);
            for (size_t row0 = 0; row0 < n_rows; row0 += kChunkRows) {
                const size_t cur_rows = std::min(kChunkRows, n_rows - row0);
                const size_t n_bytes = cur_rows * dst_row_bytes;
                ctx->readers[0]->read_bytes(*p.src_entries[0], row0 * dst_row_bytes, raw_buf.data(), n_bytes);
                ggml_backend_tensor_set(t, raw_buf.data(), row0 * dst_row_bytes, n_bytes);
            }
            const uint64_t done = ctx->done_out_bytes.fetch_add(p.out_bytes, std::memory_order_relaxed) + p.out_bytes;
            if (ctx->total_out_bytes > 0) {
                report_load_progress("merging weights", std::clamp(static_cast<double>(done) / static_cast<double>(ctx->total_out_bytes), 0.0, 0.99));
            }
            return;
        }

        const size_t max_chunk = std::min(kChunkRows, n_rows);
        std::vector<std::vector<uint8_t>> raw_chunks(k);
        std::vector<std::vector<float>> f32_chunks(k);
        std::vector<size_t> src_row_bytes(k, 0);
        for (size_t i = 0; i < k; ++i) {
            src_row_bytes[i] = ggml_row_size(p.src_entries[i]->type, p.ne[0]);
            raw_chunks[i].resize(max_chunk * src_row_bytes[i]);
            f32_chunks[i].resize(max_chunk * n_cols);
        }
        std::vector<float> merged_f32(max_chunk * n_cols);
        std::vector<uint8_t> out_buf(max_chunk * dst_row_bytes);

        const size_t hw_threads = std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));
        const size_t max_workers = std::min<size_t>(8, hw_threads);

        for (size_t row0 = 0; row0 < n_rows; row0 += kChunkRows) {
            const size_t cur_rows = std::min(kChunkRows, n_rows - row0);
            for (size_t i = 0; i < k; ++i) {
                const size_t rbytes = src_row_bytes[i];
                ctx->readers[i]->read_bytes(
                    *p.src_entries[i], row0 * rbytes, raw_chunks[i].data(), cur_rows * rbytes);
            }

            auto compute_slice = [&](size_t r_begin, size_t r_end) {
                const size_t slice_rows = r_end - r_begin;
                if (slice_rows == 0) return;
                std::vector<const float*> local_src_ptrs(k, nullptr);
                for (size_t i = 0; i < k; ++i) {
                    const size_t rbytes = src_row_bytes[i];
                    float* dst_f32 = f32_chunks[i].data() + r_begin * n_cols;
                    dequant_rows_to_f32(
                        p.src_entries[i]->type,
                        raw_chunks[i].data() + r_begin * rbytes,
                        dst_f32,
                        slice_rows,
                        n_cols);
                    local_src_ptrs[i] = dst_f32;
                }
                float* merged_slice = merged_f32.data() + r_begin * n_cols;
                const size_t n_el = slice_rows * n_cols;
                if (ctx->method == "slerp") {
                    slerp_rows_f32(local_src_ptrs[0], local_src_ptrs[1],
                                   ctx->slerp_t, slice_rows, n_cols, merged_slice);
                } else {
                    linear_merge_rows_f32(local_src_ptrs.data(), ctx->eff_weights.data(),
                                          k, n_el, merged_slice);
                }
                encode_rows_from_f32(
                    p.out_type,
                    merged_slice,
                    out_buf.data() + r_begin * dst_row_bytes,
                    slice_rows,
                    n_cols);
            };

            const size_t n_workers = (cur_rows * n_cols >= 65536)
                                         ? std::min(max_workers, cur_rows)
                                         : 1;
            if (n_workers <= 1) {
                compute_slice(0, cur_rows);
            } else {
                std::vector<std::thread> workers;
                workers.reserve(n_workers);
                std::mutex err_mtx;
                std::exception_ptr first_err;
                const size_t rows_per_worker = (cur_rows + n_workers - 1) / n_workers;
                for (size_t wi = 0; wi < n_workers; ++wi) {
                    const size_t r_begin = wi * rows_per_worker;
                    const size_t r_end = std::min(cur_rows, r_begin + rows_per_worker);
                    if (r_begin >= r_end) break;
                    workers.emplace_back([&, r_begin, r_end]() {
                        try {
                            compute_slice(r_begin, r_end);
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (!first_err) first_err = std::current_exception();
                        }
                    });
                }
                for (auto& w : workers) w.join();
                if (first_err) std::rethrow_exception(first_err);
            }

            ggml_backend_tensor_set(t, out_buf.data(), row0 * dst_row_bytes, cur_rows * dst_row_bytes);
        }

        const uint64_t done = ctx->done_out_bytes.fetch_add(p.out_bytes, std::memory_order_relaxed) + p.out_bytes;
        if (ctx->total_out_bytes > 0) {
            std::lock_guard<std::mutex> lk(ctx->progress_mtx);
            report_load_progress("merging weights", std::clamp(static_cast<double>(done) / static_cast<double>(ctx->total_out_bytes), 0.0, 0.99));
        }
    };

    if (verbose) {
        std::fprintf(stderr, "[phollama] Merging %zu model(s) on the fly (method=%s, dense_quant=%s, moe_quant=%s)\n",
                     source_paths.size(), method.c_str(), norm_dense_quant.c_str(), norm_moe_quant.c_str());
        std::fflush(stderr);
    }

    llama_model* model = llama_model_load_from_external(
        meta_gctx, sources.data(), sources.size(), set_tensor_cb, &cb_ctx, mp_eff);
    pre_prog.clear();

    NativeSafeTensorsLoadResult res;
    res.model = model;
    res.total_weight_bytes = total_out_bytes;
    res.trunk_n_elements = trunk_n_elements;
    res.trunk_n_bytes = trunk_n_bytes;
    res.resolved_arch = src0.arch;
    res.resolved_name = src0.display_name;
    res.chat_template_override = src0.chat_template_override;
    res.default_sampling = src0.default_sampling;
    res.resolved_moe_quant = norm_moe_quant;
    res.resolved_dense_quant = norm_dense_quant;
    res.resolved_gpu_layers = resolved_gpu_layers;
    return res;
}
#endif

} // namespace phollama
