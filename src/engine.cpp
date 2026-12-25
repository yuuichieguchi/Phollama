#include "phollama/engine.hpp"
#include "phollama/json.hpp"
#include "phollama/llama_engine.hpp"
#include "phollama/photon.hpp"
#include "phollama/phuf.hpp"
#include "phollama/safetensors_gguf.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "posix_compat.hpp"

namespace phollama {

namespace {

std::string filename_stem(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) {
        return base.substr(0, dot);
    }
    return base;
}

uint64_t get_file_size(const std::string& path) {
    PhollamaStat st {};
    if (phollama_stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return 0;
    }
    return static_cast<uint64_t>(st.st_size);
}

uint64_t mul_div_u64(uint64_t a, uint64_t b, uint64_t d) {
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) / d);
#else
    auto mul64x64 = [](uint64_t x, uint64_t y, uint64_t& hi, uint64_t& lo) {
        const uint64_t x0 = x & 0xFFFFFFFFULL;
        const uint64_t x1 = x >> 32;
        const uint64_t y0 = y & 0xFFFFFFFFULL;
        const uint64_t y1 = y >> 32;
        const uint64_t p00 = x0 * y0;
        const uint64_t p01 = x0 * y1;
        const uint64_t p10 = x1 * y0;
        const uint64_t p11 = x1 * y1;
        const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
        lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
        hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    };
    uint64_t hi = 0, lo = 0;
    mul64x64(a, b, hi, lo);
    if (hi == 0) return lo / d;
    uint64_t q = 0;
    uint64_t rem = hi % d;
    for (int i = 63; i >= 0; --i) {
        const uint64_t bit = (lo >> i) & 1ULL;
        const bool carry = (rem >> 63) != 0;
        rem = (rem << 1) | bit;
        if (carry || rem >= d) {
            rem -= d;
            q |= (1ULL << i);
        }
    }
    return q;
#endif
}

template <typename T>
bool read_val(std::ifstream& ifs, T& out) {
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_phuf_str(std::ifstream& ifs, std::string& out) {
    uint32_t len = 0;
    if (!read_val(ifs, len) || len > 64 * 1024 * 1024) return false;
    out.resize(len);
    if (len > 0 && !ifs.read(out.data(), len)) return false;
    return true;
}

class BufferedFileReader {
public:
    explicit BufferedFileReader(const std::string& path, size_t buf_size = 256 * 1024)
        : ifs_(path, std::ios::binary), buf_(buf_size) {}

    bool is_open() const { return ifs_.is_open(); }

    bool read_bytes(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            const size_t avail = end_ - pos_;
            if (avail > 0) {
                const size_t take = std::min(avail, n);
                std::memcpy(out, buf_.data() + pos_, take);
                pos_ += take;
                out += take;
                n -= take;
                continue;
            }
            if (n >= buf_.size()) {
                if (eof_reached_) return false;
                ifs_.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(n));
                const std::streamsize got = ifs_.gcount();
                if (ifs_.eof()) {
                    eof_reached_ = true;
                    ifs_.clear();
                }
                if (got <= 0 || static_cast<size_t>(got) < n) return false;
                return true;
            }
            if (!refill()) return false;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& out) {
        if (end_ - pos_ >= sizeof(T)) {
            std::memcpy(&out, buf_.data() + pos_, sizeof(T));
            pos_ += sizeof(T);
            return true;
        }
        return read_bytes(&out, sizeof(T));
    }

    bool skip_bytes(uint64_t n) {
        if (n == 0) return true;
        const size_t avail = end_ - pos_;
        if (n <= avail) {
            pos_ += static_cast<size_t>(n);
            return true;
        }
        n -= avail;
        pos_ = 0;
        end_ = 0;
        if (eof_reached_) return false;
        while (n > 0) {
            const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
            const uint64_t step = std::min<uint64_t>(n, max_off);
            ifs_.seekg(static_cast<std::streamoff>(step), std::ios::cur);
            if (!ifs_) return false;
            n -= step;
        }
        return true;
    }

private:
    bool refill() {
        if (eof_reached_) return false;
        pos_ = 0;
        end_ = 0;
        ifs_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(buf_.size()));
        const std::streamsize got = ifs_.gcount();
        if (ifs_.eof()) {
            eof_reached_ = true;
            ifs_.clear();
        }
        if (got <= 0) return false;
        end_ = static_cast<size_t>(got);
        return true;
    }

    std::ifstream ifs_;
    std::vector<uint8_t> buf_;
    size_t pos_ = 0;
    size_t end_ = 0;
    bool eof_reached_ = false;
};

bool read_gguf_str(BufferedFileReader& r, std::string& out) {
    uint64_t len = 0;
    if (!r.read_pod(len) || len > 64 * 1024 * 1024) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !r.read_bytes(out.data(), static_cast<size_t>(len))) return false;
    return true;
}

size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: // UINT8
        case 1: // INT8
        case 7: // BOOL
            return 1;
        case 2: // UINT16
        case 3: // INT16
            return 2;
        case 4: // UINT32
        case 5: // INT32
        case 6: // FLOAT32
            return 4;
        case 10: // UINT64
        case 11: // INT64
        case 12: // FLOAT64
            return 8;
        default:
            return 0;
    }
}

bool skip_gguf_value(BufferedFileReader& r, uint32_t vtype) {
    if (vtype == 8) {
        uint64_t len = 0;
        if (!r.read_pod(len) || len > 256 * 1024 * 1024) return false;
        return r.skip_bytes(len);
    }
    if (vtype == 9) {
        uint32_t elem_type = 0;
        uint64_t arr_len = 0;
        if (!r.read_pod(elem_type) || !r.read_pod(arr_len)) return false;
        size_t ssz = gguf_scalar_size(elem_type);
        if (ssz > 0) {
            if (arr_len > std::numeric_limits<uint64_t>::max() / ssz) return false;
            return r.skip_bytes(arr_len * ssz);
        }
        if (elem_type == 8) {
            for (uint64_t i = 0; i < arr_len; ++i) {
                uint64_t slen = 0;
                if (!r.read_pod(slen) || slen > 256 * 1024 * 1024 || !r.skip_bytes(slen)) return false;
            }
            return true;
        }
        for (uint64_t i = 0; i < arr_len; ++i) {
            if (!skip_gguf_value(r, elem_type)) return false;
        }
        return true;
    }
    size_t ssz = gguf_scalar_size(vtype);
    if (ssz == 0) return false;
    return r.skip_bytes(ssz);
}

std::string gguf_ftype_string(uint32_t ftype) {
    switch (ftype) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 7: return "Q8_0";
        case 8: return "Q5_0";
        case 9: return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        case 36: return "TQ1_0";
        case 37: return "TQ2_0";
        default: return "GGUF";
    }
}

ModelMetadata probe_phuf_header(const std::string& path, const std::string& alias) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open PHUF file: " + path);

    char magic[4]{};
    uint32_t ver = 0;
    uint32_t dtype_u32 = 0;
    if (!ifs.read(magic, 4) || std::memcmp(magic, "PHUF", 4) != 0 ||
        !read_val(ifs, ver) || ver != 1 || !read_val(ifs, dtype_u32)) {
        throw std::runtime_error("Invalid PHUF header: " + path);
    }

    std::string cfg_json;
    if (!read_phuf_str(ifs, cfg_json)) {
        throw std::runtime_error("Corrupt PHUF config in: " + path);
    }
    PhotonConfig cfg = PhotonConfig::from_json(JsonValue::parse(cfg_json));

    uint32_t bos = 0, eos = 0, pad = 0, vocab_len = 0;
    if (!read_val(ifs, bos) || !read_val(ifs, eos) || !read_val(ifs, pad) || !read_val(ifs, vocab_len)) {
        throw std::runtime_error("Corrupt PHUF vocab header in: " + path);
    }
    (void)bos;
    (void)eos;
    (void)pad;
    for (uint32_t i = 0; i < vocab_len; ++i) {
        uint32_t slen = 0;
        if (!read_val(ifs, slen)) throw std::runtime_error("Corrupt PHUF vocab entry in: " + path);
        ifs.seekg(static_cast<std::streamoff>(slen), std::ios::cur);
    }
    uint32_t merges_len = 0;
    if (!read_val(ifs, merges_len)) throw std::runtime_error("Corrupt PHUF merges header in: " + path);
    ifs.seekg(static_cast<std::streamoff>(merges_len) * 8, std::ios::cur);

    uint32_t n_tensors = 0;
    if (!read_val(ifs, n_tensors)) throw std::runtime_error("Corrupt PHUF tensor count in: " + path);

    uint64_t total_params = 0;
    uint64_t total_bytes = 0;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        std::string tname;
        uint32_t t_dt = 0;
        uint32_t ndim = 0;
        if (!read_phuf_str(ifs, tname) || !read_val(ifs, t_dt) || !read_val(ifs, ndim)) {
            throw std::runtime_error("Corrupt PHUF tensor header in: " + path);
        }
        (void)t_dt;
        uint64_t elems = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            uint64_t dim = 0;
            if (!read_val(ifs, dim)) throw std::runtime_error("Corrupt PHUF tensor shape in: " + path);
            elems *= dim;
        }
        uint64_t off = 0, blen = 0;
        if (!read_val(ifs, off) || !read_val(ifs, blen)) {
            throw std::runtime_error("Corrupt PHUF tensor bounds in: " + path);
        }
        (void)off;
        total_params += elems;
        total_bytes += blen;
    }

    ModelMetadata meta;
    meta.model_name = alias.empty() ? cfg.model_name : alias;
    meta.architecture = "photon";
    meta.format = "phuf";
    meta.quantization = dtype_name(static_cast<DType>(dtype_u32));
    meta.path = path;
    meta.vocab_size = cfg.vocab_size;
    meta.max_context_tokens = cfg.max_context_tokens;
    meta.parameter_count = total_params;
    meta.weight_bytes = (total_bytes > 0) ? total_bytes : get_file_size(path);
    meta.is_photon = true;
    meta.supports_prefix_cache = false;
    meta.extra_details["levels"] = static_cast<int64_t>(cfg.num_levels());
    meta.extra_details["meta_context_size"] = static_cast<int64_t>(cfg.meta_context_size());
    meta.extra_details["dtype"] = meta.quantization;
    return meta;
}

ModelMetadata probe_gguf_header(const std::string& path, const std::string& alias) {
    BufferedFileReader r(path);
    if (!r.is_open()) throw std::runtime_error("Cannot open GGUF file: " + path);

    char magic[4]{};
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read_pod(version) || version < 2 || version > 3 ||
        !r.read_pod(tensor_count) || !r.read_pod(kv_count)) {
        throw std::runtime_error("Invalid GGUF header: " + path);
    }

    std::string arch = "llama";
    std::string gname;
    uint32_t ftype = 1024;
    uint32_t ctx_len = 0;
    uint32_t vocab_size = 0;
    uint32_t expert_count = 0;
    uint32_t block_count = 0;
    uint32_t nextn_predict_layers = 0;
    bool nextn_shared_target_tensors = false;
    uint32_t embedding_length = 0;
    uint32_t head_count = 0;
    uint32_t head_count_kv_scalar = 0;
    bool has_head_count_kv_scalar = false;
    std::vector<uint32_t> head_count_kv_arr;
    uint32_t key_length = 0;
    uint32_t value_length = 0;
    uint32_t indexer_key_length = 0;

    auto read_u32_like = [&](uint32_t vtype, uint32_t& out) -> bool {
        if (vtype == 4) return r.read_pod(out);
        if (vtype == 5) {
            int32_t v = 0;
            if (!r.read_pod(v)) return false;
            out = (v >= 0) ? static_cast<uint32_t>(v) : 0;
            return true;
        }
        if (vtype == 10) {
            uint64_t v = 0;
            if (!r.read_pod(v)) return false;
            out = static_cast<uint32_t>(v);
            return true;
        }
        if (vtype == 11) {
            int64_t v = 0;
            if (!r.read_pod(v)) return false;
            out = (v >= 0) ? static_cast<uint32_t>(v) : 0;
            return true;
        }
        return false;
    };

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_str(r, key) || !r.read_pod(vtype)) {
            throw std::runtime_error("Corrupt GGUF KV entry in: " + path);
        }

        if (key == "general.architecture" && vtype == 8) {
            if (!read_gguf_str(r, arch)) throw std::runtime_error("Corrupt GGUF arch string");
        } else if (key == "general.name" && vtype == 8) {
            if (!read_gguf_str(r, gname)) throw std::runtime_error("Corrupt GGUF name string");
        } else if (key == "general.file_type") {
            if (!read_u32_like(vtype, ftype) && !skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF file_type");
            }
        } else if (key.size() > 15 &&
                   key.compare(key.size() - 15, 15, ".context_length") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                ctx_len = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF context_length");
            }
        } else if (key.size() > 13 &&
                   key.compare(key.size() - 13, 13, ".expert_count") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                expert_count = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF expert_count");
            }
        } else if (key.size() > 12 &&
                   key.compare(key.size() - 12, 12, ".block_count") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                block_count = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF block_count");
            }
        } else if (key.size() > 21 &&
                   key.compare(key.size() - 21, 21, ".nextn_predict_layers") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                nextn_predict_layers = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF nextn_predict_layers");
            }
        } else if (key.size() > 27 &&
                   key.compare(key.size() - 27, 27, ".nextn_shared_target_tensors") == 0 &&
                   vtype == 7) {
            uint8_t bv = 0;
            if (!r.read_pod(bv)) throw std::runtime_error("Corrupt GGUF nextn_shared_target_tensors");
            nextn_shared_target_tensors = (bv != 0);
        } else if (key.size() > 17 &&
                   key.compare(key.size() - 17, 17, ".embedding_length") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                embedding_length = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF embedding_length");
            }
        } else if (key.size() > 21 &&
                   key.compare(key.size() - 21, 21, ".attention.head_count") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                head_count = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF head_count");
            }
        } else if (key.size() > 24 &&
                   key.compare(key.size() - 24, 24, ".attention.head_count_kv") == 0) {
            if (vtype == 9) {
                uint32_t elem_type = 0;
                uint64_t arr_len = 0;
                if (!r.read_pod(elem_type) || !r.read_pod(arr_len) || arr_len > 4096) {
                    throw std::runtime_error("Corrupt GGUF head_count_kv array");
                }
                head_count_kv_arr.clear();
                head_count_kv_arr.reserve(static_cast<size_t>(arr_len));
                for (uint64_t j = 0; j < arr_len; ++j) {
                    uint32_t val = 0;
                    if (read_u32_like(elem_type, val)) {
                        head_count_kv_arr.push_back(val);
                    } else if (!skip_gguf_value(r, elem_type)) {
                        throw std::runtime_error("Corrupt GGUF head_count_kv element");
                    }
                }
            } else if (read_u32_like(vtype, head_count_kv_scalar)) {
                has_head_count_kv_scalar = true;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF head_count_kv");
            }
        } else if (key.size() > 21 &&
                   key.compare(key.size() - 21, 21, ".attention.key_length") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                key_length = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF key_length");
            }
        } else if (key.size() > 23 &&
                   key.compare(key.size() - 23, 23, ".attention.value_length") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                value_length = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF value_length");
            }
        } else if (key.size() > 29 &&
                   key.compare(key.size() - 29, 29, ".attention.indexer.key_length") == 0) {
            uint32_t val = 0;
            if (read_u32_like(vtype, val)) {
                indexer_key_length = val;
            } else if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF indexer.key_length");
            }
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t elem_type = 0;
            uint64_t arr_len = 0;
            if (!r.read_pod(elem_type) || !r.read_pod(arr_len)) {
                throw std::runtime_error("Corrupt GGUF tokens array");
            }
            vocab_size = static_cast<uint32_t>(arr_len);
            if (elem_type == 8) {
                for (uint64_t j = 0; j < arr_len; ++j) {
                    uint64_t slen = 0;
                    if (!r.read_pod(slen) || slen > 256 * 1024 * 1024 || !r.skip_bytes(slen)) {
                        throw std::runtime_error("Corrupt GGUF token entry");
                    }
                }
            } else {
                for (uint64_t j = 0; j < arr_len; ++j) {
                    if (!skip_gguf_value(r, elem_type)) {
                        throw std::runtime_error("Corrupt GGUF token entry");
                    }
                }
            }
        } else {
            if (!skip_gguf_value(r, vtype)) {
                throw std::runtime_error("Corrupt GGUF KV value for key: " + key);
            }
        }
    }

    auto estimate_gguf_tensor_bytes = [](uint64_t elems, uint32_t ggml_type) -> uint64_t {
        switch (ggml_type) {
            case 0:  return elems * 4ULL;                 // F32
            case 1:  return elems * 2ULL;                 // F16
            case 2:  return (elems / 32ULL) * 18ULL;      // Q4_0
            case 3:  return (elems / 32ULL) * 20ULL;      // Q4_1
            case 6:  return (elems / 32ULL) * 22ULL;      // Q5_0
            case 7:  return (elems / 32ULL) * 24ULL;      // Q5_1
            case 8:  return (elems / 32ULL) * 34ULL;      // Q8_0
            case 10: return (elems / 256ULL) * 84ULL;     // Q2_K
            case 11: return (elems / 256ULL) * 110ULL;    // Q3_K
            case 12: return (elems / 256ULL) * 144ULL;    // Q4_K
            case 13: return (elems / 256ULL) * 176ULL;    // Q5_K
            case 14: return (elems / 256ULL) * 210ULL;    // Q6_K
            case 16: return (elems / 256ULL) * 66ULL;     // IQ2_XXS
            case 17: return (elems / 256ULL) * 74ULL;     // IQ2_XS
            case 18: return (elems / 256ULL) * 98ULL;     // IQ3_XXS
            case 19: return (elems / 256ULL) * 50ULL;     // IQ1_S
            case 20: return (elems / 32ULL) * 18ULL;      // IQ4_NL
            case 21: return (elems / 256ULL) * 110ULL;    // IQ3_S
            case 22: return (elems / 256ULL) * 82ULL;     // IQ2_S
            case 23: return (elems / 256ULL) * 136ULL;    // IQ4_XS
            case 24: return elems;                        // I8
            case 26: return elems * 4ULL;                 // I32
            case 27: return elems * 8ULL;                 // I64
            case 30: return elems * 2ULL;                 // BF16
            case 39: return (elems / 32ULL) * 17ULL;      // MXFP4
            case 40: return (elems / 64ULL) * 36ULL;      // NVFP4
            case 41: return (elems / 128ULL) * 18ULL;     // Q1_0
            case 42: return (elems / 128ULL) * 34ULL;     // Q2_0
            case 43: return elems;                        // F8_E4M3
            default: return elems * 2ULL;
        }
    };

    uint64_t total_params = 0;
    uint64_t moe_params = 0;
    uint64_t moe_bytes_exact = 0;
    uint64_t ple_weight_bytes = 0;
    bool has_blk0_tensor = false;
    auto scan_tensor_infos = [&](BufferedFileReader& sr, uint64_t tcount) {
        for (uint64_t t = 0; t < tcount; ++t) {
            std::string tname;
            uint32_t ndim = 0;
            if (!read_gguf_str(sr, tname) || !sr.read_pod(ndim) || ndim > 8) break;
            uint64_t elems = 1;
            bool ok = true;
            for (uint32_t d = 0; d < ndim; ++d) {
                uint64_t dim = 0;
                if (!sr.read_pod(dim)) {
                    ok = false;
                    break;
                }
                elems *= dim;
            }
            uint32_t ggml_type = 0;
            uint64_t offset = 0;
            if (!ok || !sr.read_pod(ggml_type) || !sr.read_pod(offset)) break;
            (void)offset;
            if (tname.compare(0, 6, "blk.0.") == 0) {
                has_blk0_tensor = true;
            }
            const bool is_scale_tensor =
                (tname.size() > 6 && tname.compare(tname.size() - 6, 6, ".scale") == 0) ||
                (tname.size() > 12 && tname.compare(tname.size() - 12, 12, ".input_scale") == 0);
            if (!is_scale_tensor) {
                total_params += elems;
            }
            if (tname.find("ffn_gate_exps") != std::string::npos ||
                tname.find("ffn_up_exps") != std::string::npos ||
                tname.find("ffn_down_exps") != std::string::npos ||
                tname.find("ffn_gate_up_exps") != std::string::npos) {
                moe_params += elems;
                moe_bytes_exact += estimate_gguf_tensor_bytes(elems, ggml_type);
            }
            if (tname == "per_layer_token_embd.weight") {
                ple_weight_bytes += estimate_gguf_tensor_bytes(elems, ggml_type);
            }
        }
    };
    scan_tensor_infos(r, tensor_count);

    // Aggregate all split GGUF shards matching *-NNNNN-of-MMMMM.gguf if present
    uint64_t total_file_bytes = get_file_size(path);
    {
        const std::string ext = ".gguf";
        if (path.size() > 19 && path.compare(path.size() - ext.size(), ext.size(), ext) == 0) {
            const std::string stem = path.substr(0, path.size() - ext.size());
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
                        uint64_t sum_bytes = 0;
                        bool all_found = true;
                        std::vector<std::string> sibling_paths;
                        for (uint32_t s = 1; s <= total_shards; ++s) {
                            char buf[32];
                            std::snprintf(buf, sizeof(buf), "%05u-of-%05u.gguf", s, total_shards);
                            std::string sp = prefix + buf;
                            uint64_t sz = get_file_size(sp);
                            if (sz == 0) {
                                all_found = false;
                                break;
                            }
                            sum_bytes += sz;
                            if (s != cur_shard) {
                                sibling_paths.push_back(std::move(sp));
                            }
                        }
                        if (all_found && sum_bytes > 0) {
                            total_file_bytes = sum_bytes;
                            for (const auto& sp : sibling_paths) {
                                BufferedFileReader sr(sp);
                                if (!sr.is_open()) continue;
                                char smagic[4]{};
                                uint32_t sver = 0;
                                uint64_t stcount = 0;
                                uint64_t skvcount = 0;
                                if (!sr.read_bytes(smagic, 4) || std::memcmp(smagic, "GGUF", 4) != 0 ||
                                    !sr.read_pod(sver) || sver < 2 || sver > 3 ||
                                    !sr.read_pod(stcount) || !sr.read_pod(skvcount)) {
                                    continue;
                                }
                                bool kv_ok = true;
                                for (uint64_t k = 0; k < skvcount; ++k) {
                                    std::string skey;
                                    uint32_t svt = 0;
                                    if (!read_gguf_str(sr, skey) || !sr.read_pod(svt) || !skip_gguf_value(sr, svt)) {
                                        kv_ok = false;
                                        break;
                                    }
                                }
                                if (kv_ok) {
                                    scan_tensor_infos(sr, stcount);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const uint64_t moe_weight_bytes = (moe_bytes_exact > 0)
        ? moe_bytes_exact
        : ((total_params > 0 && moe_params > 0)
            ? mul_div_u64(total_file_bytes, moe_params, total_params)
            : 0ULL);

    ModelMetadata meta;
    meta.model_name = !alias.empty() ? alias : (!gname.empty() ? gname : filename_stem(path));
    meta.architecture = arch;
    meta.format = "gguf";
    meta.quantization = (ftype != 1024) ? gguf_ftype_string(ftype) : "GGUF";
    meta.path = path;
    meta.vocab_size = vocab_size;
    meta.max_context_tokens = (ctx_len > 0) ? ctx_len : 4096;
    meta.parameter_count = total_params;
    meta.weight_bytes = total_file_bytes;
    meta.is_photon = false;
    meta.supports_prefix_cache = true;
    meta.extra_details["backend"] = "llama.cpp";
    meta.extra_details["gguf_version"] = static_cast<int64_t>(version);
    if (block_count > 0) meta.extra_details["block_count"] = static_cast<int64_t>(block_count);
    if (nextn_predict_layers > 0) {
        meta.extra_details["nextn_predict_layers"] = static_cast<int64_t>(nextn_predict_layers);
    }
    if ((nextn_predict_layers > 0 || nextn_shared_target_tensors) && tensor_count > 0 && !has_blk0_tensor) {
        meta.extra_details["is_mtp_only_draft"] = true;
    }
    const uint32_t n_trunk = (nextn_predict_layers > 0 && nextn_predict_layers < block_count)
        ? (block_count - nextn_predict_layers)
        : block_count;
    if (n_trunk > 0) {
        const uint32_t default_hd = (head_count > 0 && embedding_length > 0) ? (embedding_length / head_count) : 0u;
        const uint32_t hd_k = (key_length > 0) ? key_length : default_hd;
        const uint32_t hd_v = (value_length > 0) ? value_length : hd_k;
        auto q8_row_bytes = [](uint64_t elems) -> uint64_t {
            if (elems == 0) return 0ULL;
            return ((elems + 31ULL) / 32ULL) * 34ULL;
        };
        uint64_t kv_q8_bpt = 0;
        for (uint32_t il = 0; il < n_trunk; ++il) {
            uint32_t nhkv = 0;
            if (!head_count_kv_arr.empty()) {
                nhkv = (il < head_count_kv_arr.size()) ? head_count_kv_arr[il] : 0u;
            } else if (has_head_count_kv_scalar) {
                nhkv = head_count_kv_scalar;
            } else {
                nhkv = head_count;
            }
            if (nhkv == 0) continue;
            kv_q8_bpt += q8_row_bytes(static_cast<uint64_t>(nhkv) * hd_k);
            kv_q8_bpt += q8_row_bytes(static_cast<uint64_t>(nhkv) * hd_v);
            if (indexer_key_length > 0) {
                kv_q8_bpt += q8_row_bytes(static_cast<uint64_t>(indexer_key_length));
            }
        }
        if (kv_q8_bpt > 0) {
            meta.extra_details["kv_q8_bytes_per_token"] = static_cast<int64_t>(kv_q8_bpt);
        }
    }
    if (expert_count > 0) meta.extra_details["expert_count"] = static_cast<int64_t>(expert_count);
    meta.extra_details["is_moe"] = (expert_count > 0 || moe_params > 0);
    if (moe_weight_bytes > 0) meta.extra_details["moe_weight_bytes"] = static_cast<int64_t>(moe_weight_bytes);
    if (ple_weight_bytes > 0) meta.extra_details["ple_weight_bytes"] = static_cast<int64_t>(ple_weight_bytes);
    return meta;
}

} // namespace

ModelFormat detect_model_format(const std::string& path) {
    PhollamaStat st {};
    if (phollama_stat(path.c_str(), &st) != 0) {
        return ModelFormat::Unknown;
    }
    if (S_ISDIR(st.st_mode)) {
        if (is_huggingface_safetensors_dir(path)) {
            return ModelFormat::SafeTensors;
        }
        return ModelFormat::Unknown;
    }
    if (!S_ISREG(st.st_mode)) {
        return ModelFormat::Unknown;
    }
    if (path.size() > 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0) {
        return ModelFormat::SafeTensors;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return ModelFormat::Unknown;
    char magic[4]{};
    if (!ifs.read(magic, 4)) return ModelFormat::Unknown;
    if (std::memcmp(magic, "PHUF", 4) == 0) return ModelFormat::Phuf;
    if (std::memcmp(magic, "GGUF", 4) == 0) return ModelFormat::Gguf;

    OllamaManifestInfo mi;
    if (parse_ollama_manifest(path, mi, nullptr)) {
        return ModelFormat::OllamaManifest;
    }
    return ModelFormat::Unknown;
}

ModelMetadata probe_model_metadata(const std::string& path, const std::string& alias) {
    ModelFormat fmt = detect_model_format(path);
    switch (fmt) {
        case ModelFormat::Phuf:
            return probe_phuf_header(path, alias);
        case ModelFormat::Gguf:
            return probe_gguf_header(path, alias);
        case ModelFormat::SafeTensors:
            return probe_safetensors_metadata(path, alias);
        case ModelFormat::OllamaManifest:
            return probe_ollama_manifest_metadata(path, alias);
        case ModelFormat::Unknown:
        default:
            throw std::runtime_error("Unknown or unsupported model format (expected PHUF, GGUF, SafeTensors, or Ollama manifest): " + path);
    }
}

std::unique_ptr<InferenceEngine> load_engine(const std::string& path, const EngineLoadOptions& opts) {
    if (opts.weight_merge_sources.size() >= 2) {
#if defined(PHOLLAMA_HAS_LLAMACPP)
        return std::make_unique<LlamaEngine>(opts.weight_merge_sources.front(), opts);
#else
        throw std::runtime_error(
            "On-the-fly weight merge requires the llama.cpp backend, but this Phollama binary was built without llama.cpp support.");
#endif
    }
    ModelFormat fmt = detect_model_format(path);
    if (fmt == ModelFormat::Phuf) {
        auto pf = std::make_unique<PhufFile>();
        pf->open(path);
        return std::make_unique<PhotonEngine>(std::move(pf), opts.context_size, opts.model_alias);
    }
    if (fmt == ModelFormat::Gguf || fmt == ModelFormat::SafeTensors || fmt == ModelFormat::OllamaManifest) {
#if defined(PHOLLAMA_HAS_LLAMACPP)
        return std::make_unique<LlamaEngine>(path, opts);
#else
        throw std::runtime_error(
            "Model '" + path + "' requires the llama.cpp backend, but this Phollama binary was built without llama.cpp support "
            "(rebuild with CMake -DPHOLLAMA_ENABLE_LLAMACPP=ON).");
#endif
    }
    throw std::runtime_error("Unsupported model path (expected PHUF, GGUF, SafeTensors, or Ollama manifest): " + path);
}

bool has_llamacpp_backend() {
#if defined(PHOLLAMA_HAS_LLAMACPP)
    return true;
#else
    return false;
#endif
}

std::vector<std::string> supported_backends() {
    std::vector<std::string> out;
    out.emplace_back("photon");
#if defined(PHOLLAMA_HAS_LLAMACPP)
    out.emplace_back("llama.cpp");
#endif
    return out;
}

std::vector<std::string> supported_capabilities() {
    std::vector<std::string> out;
#if defined(__APPLE__)
    out.emplace_back("metal");
#endif
#if defined(PHOLLAMA_HAS_CUDA)
    out.emplace_back("cuda");
#endif
#if defined(PHOLLAMA_HAS_HIP)
    out.emplace_back("hip");
#endif
#if defined(PHOLLAMA_HAS_SYCL)
    out.emplace_back("sycl");
#endif
#if defined(PHOLLAMA_HAS_VULKAN)
    out.emplace_back("vulkan");
#endif
#if defined(PHOLLAMA_HAS_MTMD)
    out.emplace_back("mtmd");
#endif
#if defined(__linux__) && defined(PHOLLAMA_HAS_IO_URING)
    out.emplace_back("io_uring");
#endif
    return out;
}

GenerationResult InferenceEngine::generate_multimodal(
    const std::string& prompt_text,
    const std::vector<MediaAttachment>& media,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    if (media.empty()) {
        return generate(tokenize(prompt_text, true), params, on_token);
    }
    throw std::runtime_error(
        "This engine or loaded model does not have a vision projector (mmproj) configured.");
}

bool parse_layer_split_spec(const std::string& spec,
                            int32_t n_layers,
                            size_t n_gpus,
                            std::vector<float>& out_fractions,
                            std::string& err_out) {
    out_fractions.clear();
    if (n_gpus == 0) {
        err_out = "No GPUs available for layer split.";
        return false;
    }
    if (spec.empty() || spec == "auto") {
        out_fractions.assign(n_gpus, 1.0f / static_cast<float>(n_gpus));
        return true;
    }
    if (n_gpus == 1) {
        out_fractions.assign(1, 1.0f);
        return true;
    }
    if (n_layers <= 0) {
        err_out = "Model layer count must be positive for explicit --layer-split.";
        return false;
    }

    std::vector<int32_t> cuts;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) {
            err_out = "Empty entry in --layer-split: " + spec;
            return false;
        }
        try {
            int32_t v = std::stoi(tok);
            cuts.push_back(v);
        } catch (...) {
            err_out = "Invalid integer in --layer-split: " + tok;
            return false;
        }
    }
    if (cuts.size() != n_gpus - 1) {
        err_out = "Expected " + std::to_string(n_gpus - 1) +
                  " cut points for " + std::to_string(n_gpus) +
                  " GPUs, got " + std::to_string(cuts.size()) + ".";
        return false;
    }
    int32_t prev = 0;
    out_fractions.reserve(n_gpus);
    for (int32_t c : cuts) {
        if (c <= prev || c >= n_layers) {
            err_out = "Layer split cut points must be strictly increasing within (0, " +
                      std::to_string(n_layers) + ").";
            return false;
        }
        out_fractions.push_back(static_cast<float>(c - prev) / static_cast<float>(n_layers));
        prev = c;
    }
    out_fractions.push_back(static_cast<float>(n_layers - prev) / static_cast<float>(n_layers));
    return true;
}

bool apply_tier_preset(const std::string& tier,
                       EngineLoadOptions& opts,
                       bool moe_quant_explicit,
                       bool dense_quant_explicit,
                       bool cache_k_explicit,
                       bool cache_v_explicit,
                       bool moe_cache_aware_explicit,
                       std::string& err_out) {
    std::string t = tier;
    for (char& c : t) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (t.empty() || t == "default") return true;
    opts.tier = t;
    if (t == "compact") {
        if (!moe_quant_explicit) opts.moe_quant = "auto";
        if (!dense_quant_explicit) opts.dense_quant = "q4_0";
        if (!cache_k_explicit) opts.cache_type_k = "q8_0";
        if (!cache_v_explicit) opts.cache_type_v = "q4_0";
        if (!moe_cache_aware_explicit) opts.moe_cache_aware = true;
        return true;
    }
    if (t == "balanced") {
        if (!moe_quant_explicit) opts.moe_quant = "q4_0";
        if (!dense_quant_explicit) opts.dense_quant = "none";
        if (!cache_k_explicit) opts.cache_type_k = "q8_0";
        if (!cache_v_explicit) opts.cache_type_v = "q8_0";
        return true;
    }
    if (t == "ultra") {
        if (!moe_quant_explicit) opts.moe_quant = "none";
        if (!dense_quant_explicit) opts.dense_quant = "none";
        if (!cache_k_explicit) opts.cache_type_k = "f16";
        if (!cache_v_explicit) opts.cache_type_v = "f16";
        return true;
    }
    err_out = "Unknown tier preset '" + tier + "' (expected compact, balanced, or ultra).";
    return false;
}

GpuRolePlan resolve_gpu_role_assignment(int32_t prefill_gpu,
                                        int32_t decode_gpu,
                                        int32_t main_gpu,
                                        const std::vector<int32_t>& gpu_indices,
                                        int32_t total_gpus) {
    GpuRolePlan plan;
    plan.effective_main_gpu = (main_gpu >= 0) ? main_gpu : 0;
    if (total_gpus <= 0) {
        if (prefill_gpu >= 0 || decode_gpu >= 0) {
            plan.note = "No GPUs detected; ignoring --prefill-gpu/--decode-gpu.";
        }
        return plan;
    }

    auto valid_idx = [&](int32_t idx) -> bool {
        if (idx < 0 || idx >= total_gpus) return false;
        if (!gpu_indices.empty()) {
            return std::find(gpu_indices.begin(), gpu_indices.end(), idx) != gpu_indices.end();
        }
        return true;
    };

    const bool has_p = (prefill_gpu >= 0);
    const bool has_d = (decode_gpu >= 0);
    if (!has_p && !has_d) {
        return plan;
    }
    if (has_p && !valid_idx(prefill_gpu)) {
        plan.note = "Invalid --prefill-gpu index " + std::to_string(prefill_gpu) + "; falling back to default GPU.";
        prefill_gpu = -1;
    }
    if (has_d && !valid_idx(decode_gpu)) {
        plan.note = "Invalid --decode-gpu index " + std::to_string(decode_gpu) + "; falling back to default GPU.";
        decode_gpu = -1;
    }
    if (prefill_gpu >= 0 && decode_gpu >= 0 && prefill_gpu != decode_gpu) {
        plan.disaggregated = true;
        plan.prefill_gpu = prefill_gpu;
        plan.decode_gpu = decode_gpu;
        plan.effective_main_gpu = decode_gpu;
        return plan;
    }
    if (decode_gpu >= 0) {
        plan.prefill_gpu = decode_gpu;
        plan.decode_gpu = decode_gpu;
        plan.effective_main_gpu = decode_gpu;
        if (prefill_gpu == decode_gpu) {
            plan.note = "prefill-gpu and decode-gpu are identical; running unified context on GPU " +
                        std::to_string(decode_gpu) + ".";
        }
        return plan;
    }
    if (prefill_gpu >= 0) {
        plan.prefill_gpu = prefill_gpu;
        plan.decode_gpu = prefill_gpu;
        plan.effective_main_gpu = prefill_gpu;
        return plan;
    }
    return plan;
}

int32_t effective_prefill_skip_tail_layers(int32_t requested, int32_t n_layers) {
    if (requested <= 0 || n_layers < 4) return 0;
    return std::min<int32_t>(requested, n_layers / 4);
}

size_t compute_pinned_arena_budget_bytes(float requested_gib, size_t total_ram_bytes, size_t avail_ram_bytes) {
    constexpr size_t kMarginBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    const size_t max_total = (total_ram_bytes > kMarginBytes) ? (total_ram_bytes - kMarginBytes) : 0;
    const size_t max_avail = (avail_ram_bytes > kMarginBytes) ? (avail_ram_bytes - kMarginBytes) : 0;
    if (requested_gib > 0.0f) {
        const size_t req_bytes = static_cast<size_t>(static_cast<double>(requested_gib) * 1024.0 * 1024.0 * 1024.0);
        return std::min(req_bytes, std::min(max_total, max_avail));
    }
    const size_t half_total = (total_ram_bytes / 2ULL > kMarginBytes) ? (total_ram_bytes / 2ULL - kMarginBytes) : 0;
    return std::min(half_total, max_avail);
}

float compute_adapt_mid_share(float base_share, double occupancy, double hit_rate_ema) {
    const float clamped_base = std::clamp(base_share, 0.0f, 1.0f);
    if (occupancy < 0.15 || occupancy > 0.65) {
        return clamped_base;
    }
    double eff = static_cast<double>(clamped_base);
    if (hit_rate_ema < 0.55) {
        const double boost = std::min(0.20, (0.55 - hit_rate_ema) * 0.8);
        eff = std::clamp(eff + boost, 0.15, 0.85);
    } else if (hit_rate_ema > 0.82) {
        const double drop = std::min(0.15, (hit_rate_ema - 0.82) * 0.8);
        eff = std::clamp(eff - drop, 0.15, 0.85);
    }
    return static_cast<float>(eff);
}

static uint32_t pad_up_256(uint32_t v) {
    return (v + 255u) & ~255u;
}

KvStreamingPlan compute_kv_streaming_plan(bool streaming,
                                          int32_t req_resident_layers,
                                          int32_t n_kv_layers,
                                          uint64_t total_kv_bytes) {
    KvStreamingPlan plan;
    if (n_kv_layers <= 0) {
        return plan;
    }
    if (!streaming) {
        plan.enabled = false;
        plan.resident_layers = n_kv_layers;
        plan.streamed_layers = 0;
        plan.vram_kv_bytes = total_kv_bytes;
        plan.host_kv_bytes = 0;
        plan.stage_kv_bytes = 0;
        return plan;
    }
    const int32_t raw_res = (req_resident_layers < 0) ? 0 : req_resident_layers;
    const int32_t res = std::clamp<int32_t>(raw_res, 0, n_kv_layers);
    const int32_t str = n_kv_layers - res;
    const uint64_t per_layer = total_kv_bytes / static_cast<uint64_t>(n_kv_layers);
    plan.enabled = (str > 0);
    plan.resident_layers = res;
    plan.streamed_layers = str;
    plan.vram_kv_bytes = per_layer * static_cast<uint64_t>(res);
    plan.host_kv_bytes = (total_kv_bytes > plan.vram_kv_bytes) ? (total_kv_bytes - plan.vram_kv_bytes) : 0;
    const uint64_t stage_slots = (str > 0) ? static_cast<uint64_t>(std::min<int32_t>(2, str)) : 0;
    plan.stage_kv_bytes = per_layer * stage_slots;
    return plan;
}

uint32_t compute_kv_grow_initial_ctx(uint32_t max_total_ctx,
                                     uint32_t target_batch,
                                     uint32_t req_init_total_ctx) {
    if (max_total_ctx == 0) {
        return 256u;
    }
    const uint32_t max_aligned = (max_total_ctx >= 256u) ? pad_up_256(max_total_ctx) : 256u;
    const uint32_t min_floor = std::max<uint32_t>(256u, pad_up_256(target_batch));
    const uint32_t desired = (req_init_total_ctx > 0)
        ? pad_up_256(req_init_total_ctx)
        : std::max<uint32_t>(512u, min_floor);
    const uint32_t clamped = std::max<uint32_t>(min_floor, desired);
    return std::min<uint32_t>(clamped, max_aligned);
}

uint32_t compute_kv_grow_next_ctx(uint32_t cur_ctx,
                                  uint32_t needed_ctx,
                                  uint32_t max_ctx) {
    if (max_ctx == 0) {
        return cur_ctx;
    }
    const uint32_t max_aligned = pad_up_256(max_ctx);
    if (cur_ctx >= max_aligned) {
        return max_aligned;
    }
    const uint32_t need_aligned = (needed_ctx > 0) ? pad_up_256(needed_ctx) : 256u;
    const uint32_t doubled = (cur_ctx == 0)
        ? 512u
        : ((cur_ctx <= max_aligned / 2u) ? pad_up_256(cur_ctx * 2u) : max_aligned);
    const uint32_t next_sz = std::max<uint32_t>(doubled, need_aligned);
    const uint32_t bounded = std::min<uint32_t>(next_sz, max_aligned);
    if (bounded <= cur_ctx) {
        const uint32_t stepped = (cur_ctx + 256u <= max_aligned) ? (cur_ctx + 256u) : max_aligned;
        return stepped;
    }
    return bounded;
}

bool is_low_bit_moe_quant(std::string_view moe_quant) {
    size_t b = 0;
    size_t e = moe_quant.size();
    while (b < e && std::isspace(static_cast<unsigned char>(moe_quant[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(moe_quant[e - 1]))) --e;
    std::string q;
    q.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        q.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(moe_quant[i]))));
    }
    return q == "q2_k" || q == "q2_0" || q == "iq2_s" || q == "iq2_xs" ||
           q == "iq2_xxs" || q == "iq1_s";
}

void apply_low_bit_moe_sampling_guard(ModelSamplingDefaults& d, std::string_view moe_quant) {
    if (!is_low_bit_moe_quant(moe_quant)) {
        return;
    }
    const bool no_repeat = (!d.has_repeat_penalty || d.repeat_penalty <= 1.0f);
    const bool no_presence = (!d.has_presence_penalty || d.presence_penalty == 0.0f);
    const bool no_frequency = (!d.has_frequency_penalty || d.frequency_penalty == 0.0f);
    if (no_repeat && no_presence && no_frequency) {
        d.has_repeat_penalty = true;
        d.repeat_penalty = 1.05f;
        d.has_presence_penalty = true;
        d.presence_penalty = 0.6f;
    }
    if (!d.has_min_p || d.min_p <= 0.0f) {
        d.has_min_p = true;
        d.min_p = 0.05f;
    }
}

GenerationResult InferenceEngine::generate_chat(
    const std::vector<ChatMessage>& messages,
    const JsonArray& tools,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    std::string formatted = format_chat(messages, tools, true);
    SamplingParams turn_sp = params;
    for (const auto& ds : default_stop_sequences()) {
        if (std::find(turn_sp.stop_sequences.begin(), turn_sp.stop_sequences.end(), ds) ==
            turn_sp.stop_sequences.end()) {
            turn_sp.stop_sequences.push_back(ds);
        }
    }
    const size_t last_open = formatted.rfind("<think>");
    const size_t last_close = formatted.rfind("</think>");
    if (last_open != std::string::npos && (last_close == std::string::npos || last_open > last_close)) {
        if (turn_sp.reasoning_budget_tokens == 0) {
            formatted += "</think>\n\n";
            turn_sp.prompt_opens_think = false;
        } else {
            turn_sp.prompt_opens_think = true;
        }
    }
    const std::vector<uint32_t> prompt_ids = tokenize(formatted, true);
    return generate(prompt_ids, turn_sp, on_token);
}

EngineTelemetry InferenceEngine::telemetry_snapshot() const {
    EngineTelemetry t;
    const auto& m = metadata();
    t.model_name = m.model_name;
    t.architecture = m.architecture;
    t.backend = m.is_photon ? "photon" : "llama.cpp";
    t.quantization = m.quantization;
    t.is_photon = m.is_photon;
    t.n_slots = 1;
    t.n_ctx_per_slot = m.max_context_tokens;
    return t;
}

IdleKvCompressResult InferenceEngine::compress_idle_kv(
    float retain_ratio,
    size_t min_tokens,
    const std::shared_ptr<std::atomic<bool>>& cancel_flag) const {
    (void)retain_ratio;
    (void)min_tokens;
    IdleKvCompressResult r;
    r.preempted = (cancel_flag && cancel_flag->load(std::memory_order_acquire));
    return r;
}

size_t InferenceEngine::prewarm_workspace_tokens(
    const std::vector<uint32_t>& file_tokens,
    const std::shared_ptr<std::atomic<bool>>& cancel_flag) const {
    (void)file_tokens;
    (void)cancel_flag;
    return 0;
}

bool InferenceEngine::kv_branch_create(const std::string& branch_id,
                                       const std::vector<uint32_t>& tokens,
                                       std::string* err_out) const {
    if (branch_id.empty()) {
        if (err_out) *err_out = "branch_id must not be empty";
        return false;
    }
    std::lock_guard<std::mutex> lk(fallback_branch_mtx_);
    FallbackBranchRecord rec;
    rec.info.branch_id = branch_id;
    rec.info.model_id = metadata().model_name;
    rec.info.token_count = tokens.size();
    rec.info.physical_kv_cells = tokens.size();
    rec.info.fork_cursor = 0;
    rec.info.resident_in_vram = false;
    rec.info.seq_id = -1;
    rec.tokens = tokens;
    fallback_branches_[branch_id] = std::move(rec);
    return true;
}

bool InferenceEngine::kv_branch_fork(const std::string& parent_id,
                                     const std::string& child_id,
                                     int64_t at_token,
                                     KvBranchSnapshotInfo* out_info,
                                     std::string* err_out) const {
    if (parent_id.empty() || child_id.empty()) {
        if (err_out) *err_out = "parent_branch and branch_id must not be empty";
        return false;
    }
    std::lock_guard<std::mutex> lk(fallback_branch_mtx_);
    auto pit = fallback_branches_.find(parent_id);
    if (pit == fallback_branches_.end()) {
        if (err_out) *err_out = "Parent KV branch not found: " + parent_id;
        return false;
    }
    const auto& ptokens = pit->second.tokens;
    const size_t fork_pos = (at_token < 0)
                                ? ptokens.size()
                                : std::min<size_t>(static_cast<size_t>(at_token), ptokens.size());
    FallbackBranchRecord rec;
    rec.info.branch_id = child_id;
    rec.info.parent_branch = parent_id;
    rec.info.model_id = metadata().model_name;
    rec.info.fork_cursor = fork_pos;
    rec.info.token_count = fork_pos;
    rec.info.physical_kv_cells = fork_pos;
    rec.info.resident_in_vram = false;
    rec.info.seq_id = -1;
    rec.tokens.assign(ptokens.begin(), ptokens.begin() + static_cast<ptrdiff_t>(fork_pos));
    if (out_info) *out_info = rec.info;
    fallback_branches_[child_id] = std::move(rec);
    return true;
}

bool InferenceEngine::kv_branch_rewind(const std::string& branch_id,
                                       size_t to_token,
                                       size_t* out_new_tokens,
                                       std::string* err_out) const {
    std::lock_guard<std::mutex> lk(fallback_branch_mtx_);
    auto it = fallback_branches_.find(branch_id);
    if (it == fallback_branches_.end()) {
        if (err_out) *err_out = "KV branch not found: " + branch_id;
        return false;
    }
    const size_t target = std::min(to_token, it->second.tokens.size());
    it->second.tokens.resize(target);
    it->second.info.token_count = target;
    it->second.info.physical_kv_cells = target;
    if (it->second.info.fork_cursor > target) {
        it->second.info.fork_cursor = target;
    }
    if (out_new_tokens) *out_new_tokens = target;
    return true;
}

KvSquashMergeResult InferenceEngine::kv_branch_squash_merge(
    const std::string& source_id,
    const std::string& target_id,
    const std::vector<uint32_t>& summary_tokens,
    bool delete_source,
    bool prefill_now) const {
    (void)prefill_now;
    KvSquashMergeResult res;
    std::lock_guard<std::mutex> lk(fallback_branch_mtx_);
    auto sit = fallback_branches_.find(source_id);
    if (sit == fallback_branches_.end()) {
        res.error = "Source KV branch not found: " + source_id;
        return res;
    }
    auto tit = fallback_branches_.find(target_id);
    if (tit == fallback_branches_.end()) {
        res.error = "Target KV branch not found: " + target_id;
        return res;
    }
    if (source_id == target_id) {
        res.error = "source_branch and target_branch must differ";
        return res;
    }
    const size_t fork_cur = sit->second.info.fork_cursor;
    const size_t src_len = sit->second.tokens.size();
    res.target_cursor_before = tit->second.tokens.size();
    res.discarded_intermediate_tokens = (src_len > fork_cur) ? (src_len - fork_cur) : 0;
    res.spliced_summary_tokens = summary_tokens.size();
    res.recomputed_parent_tokens = 0;

    tit->second.tokens.insert(tit->second.tokens.end(), summary_tokens.begin(), summary_tokens.end());
    tit->second.info.token_count = tit->second.tokens.size();
    tit->second.info.physical_kv_cells = tit->second.tokens.size();
    res.target_cursor_after = tit->second.tokens.size();

    if (delete_source) {
        fallback_branches_.erase(sit);
        res.source_deleted = true;
    }
    res.ok = true;
    return res;
}

bool InferenceEngine::kv_branch_delete(const std::string& branch_id) const {
    std::lock_guard<std::mutex> lk(fallback_branch_mtx_);
    return fallback_branches_.erase(branch_id) > 0;
}

bool InferenceEngine::kv_branch_get(const std::string& branch_id,
                                    KvBranchSnapshotInfo& out_info,
                                    std::vector<uint32_t>* out_tokens) const {
    std::lock_guard<std::mutex> lk(fallback_branch_mtx_);
    auto it = fallback_branches_.find(branch_id);
    if (it == fallback_branches_.end()) return false;
    out_info = it->second.info;
    if (out_tokens) *out_tokens = it->second.tokens;
    return true;
}

std::vector<KvBranchSnapshotInfo> InferenceEngine::kv_branch_list() const {
    std::lock_guard<std::mutex> lk(fallback_branch_mtx_);
    std::vector<KvBranchSnapshotInfo> out;
    out.reserve(fallback_branches_.size());
    for (const auto& [_, rec] : fallback_branches_) {
        out.push_back(rec.info);
    }
    return out;
}

std::string format_bytes_human(size_t bytes) {
    char buf[64];
    if (bytes >= 1024ULL * 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= 1024ULL * 1024) {
        std::snprintf(buf, sizeof(buf), "%.2f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else if (bytes >= 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%.2f KiB", static_cast<double>(bytes) / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%zu B", bytes);
    }
    return std::string(buf);
}

} // namespace phollama
