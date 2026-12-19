#include "phollama/phuf.hpp"

#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#endif
#include "posix_compat.hpp"

namespace phollama {

namespace {

void* map_readonly(int fd, size_t size) {
#ifdef _WIN32
    auto file = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) return nullptr;
    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size);
    CloseHandle(mapping);
    return view;
#else
    void* view = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    return view == MAP_FAILED ? nullptr : view;
#endif
}

void unmap_file(void* view, size_t size) {
#ifdef _WIN32
    (void)size;
    UnmapViewOfFile(view);
#else
    ::munmap(view, size);
#endif
}

constexpr char PHUF_MAGIC[4] = {'P', 'H', 'U', 'F'};
constexpr uint32_t PHUF_VERSION = 1;
constexpr size_t PHUF_ALIGNMENT = 64;

size_t align_up(size_t v, size_t align) {
    return (v + align - 1) & ~(align - 1);
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool file_exists(const std::string& path) {
    PhollamaStat st {};
    return phollama_stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool is_directory(const std::string& path) {
    PhollamaStat st {};
    return phollama_stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

template <typename T>
void write_pod(std::ofstream& ofs, const T& v) {
    ofs.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

void write_str(std::ofstream& ofs, const std::string& s) {
    uint32_t len = static_cast<uint32_t>(s.size());
    write_pod(ofs, len);
    if (len > 0) ofs.write(s.data(), len);
}

template <typename T>
T read_pod(const uint8_t*& cur, const uint8_t* end) {
    if (cur + sizeof(T) > end) throw std::runtime_error("Unexpected EOF reading PHUF header");
    T val{};
    std::memcpy(&val, cur, sizeof(T));
    cur += sizeof(T);
    return val;
}

std::string read_str(const uint8_t*& cur, const uint8_t* end) {
    uint32_t len = read_pod<uint32_t>(cur, end);
    if (cur + len > end) throw std::runtime_error("Unexpected EOF reading PHUF string");
    std::string s(reinterpret_cast<const char*>(cur), len);
    cur += len;
    return s;
}

} // namespace

JsonObject PhotonConfig::to_json() const {
    JsonObject root;
    root["architecture"] = "photon";
    root["model_name"] = model_name;
    root["vocab_size"] = static_cast<int64_t>(vocab_size);
    root["d_embed_0"] = static_cast<int64_t>(d_embed_0);
    root["rms_norm_eps"] = static_cast<double>(rms_norm_eps);
    root["rope_theta"] = static_cast<double>(rope_theta);
    root["max_context_tokens"] = static_cast<int64_t>(max_context_tokens);

    JsonArray lv_arr;
    for (const auto& lv : levels) {
        JsonObject o;
        o["chunk_size"] = static_cast<int64_t>(lv.chunk_size);
        o["converter_tokens"] = static_cast<int64_t>(lv.converter_tokens);
        o["d_model"] = static_cast<int64_t>(lv.d_model);
        o["d_ff"] = static_cast<int64_t>(lv.d_ff);
        o["n_heads"] = static_cast<int64_t>(lv.n_heads);
        o["n_kv_heads"] = static_cast<int64_t>(lv.n_kv_heads);
        o["head_dim"] = static_cast<int64_t>(lv.head_dim);
        o["n_enc_layers"] = static_cast<int64_t>(lv.n_enc_layers);
        o["n_dec_layers"] = static_cast<int64_t>(lv.n_dec_layers);
        o["chunker_has_linear"] = lv.chunker_has_linear;
        if (lv.rope_theta > 0.0f) o["rope_theta"] = static_cast<double>(lv.rope_theta);
        if (lv.rope_scale != 1.0f) o["rope_scale"] = static_cast<double>(lv.rope_scale);
        lv_arr.emplace_back(std::move(o));
    }
    root["levels"] = std::move(lv_arr);
    return root;
}

PhotonConfig PhotonConfig::from_json(const JsonValue& v) {
    if (!v.is_object()) throw std::runtime_error("PhotonConfig JSON must be an object");
    PhotonConfig cfg;
    cfg.model_name = v.at_or_null("model_name").as_string_or("photon-model");
    cfg.vocab_size = static_cast<uint32_t>(v.at_or_null("vocab_size").as_int(320));
    cfg.d_embed_0 = static_cast<uint32_t>(v.at_or_null("d_embed_0").as_int(32));
    cfg.rms_norm_eps = static_cast<float>(v.at_or_null("rms_norm_eps").as_double(1e-5));
    cfg.rope_theta = static_cast<float>(v.at_or_null("rope_theta").as_double(10000.0));
    cfg.max_context_tokens = static_cast<uint32_t>(v.at_or_null("max_context_tokens").as_int(32768));

    const JsonValue& lv_val = v.at_or_null("levels");
    if (!lv_val.is_array() || lv_val.as_array().empty()) {
        throw std::runtime_error("PhotonConfig requires non-empty 'levels' array");
    }
    for (const auto& item : lv_val.as_array()) {
        PhotonLevelConfig lv;
        lv.chunk_size = static_cast<uint32_t>(item.at_or_null("chunk_size").as_int(4));
        lv.converter_tokens = static_cast<uint32_t>(item.at_or_null("converter_tokens").as_int(2));
        lv.d_model = static_cast<uint32_t>(item.at_or_null("d_model").as_int(128));
        lv.d_ff = static_cast<uint32_t>(item.at_or_null("d_ff").as_int(256));
        lv.n_heads = static_cast<uint32_t>(item.at_or_null("n_heads").as_int(4));
        lv.n_kv_heads = static_cast<uint32_t>(item.at_or_null("n_kv_heads").as_int(lv.n_heads));
        lv.head_dim = static_cast<uint32_t>(item.at_or_null("head_dim").as_int(lv.d_model / lv.n_heads));
        lv.n_enc_layers = static_cast<uint32_t>(item.at_or_null("n_enc_layers").as_int(2));
        lv.n_dec_layers = static_cast<uint32_t>(item.at_or_null("n_dec_layers").as_int(2));
        lv.chunker_has_linear = item.contains("chunker_has_linear")
                                    ? item.at_or_null("chunker_has_linear").as_bool(true)
                                    : true;
        lv.rope_theta = static_cast<float>(item.at_or_null("rope_theta").as_double(0.0));
        lv.rope_scale = static_cast<float>(item.at_or_null("rope_scale").as_double(1.0));
        cfg.levels.push_back(lv);
    }
    return cfg;
}

PhufFile::~PhufFile() {
    close();
}

PhufFile::PhufFile(PhufFile&& other) noexcept
    : path_(std::move(other.path_)),
      config_(std::move(other.config_)),
      tokenizer_(std::move(other.tokenizer_)),
      primary_dtype_(other.primary_dtype_),
      tensors_(std::move(other.tensors_)),
      fd_(other.fd_),
      mmap_addr_(other.mmap_addr_),
      mmap_size_(other.mmap_size_),
      data_base_(other.data_base_) {
    other.fd_ = -1;
    other.mmap_addr_ = nullptr;
    other.mmap_size_ = 0;
    other.data_base_ = nullptr;
}

PhufFile& PhufFile::operator=(PhufFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        config_ = std::move(other.config_);
        tokenizer_ = std::move(other.tokenizer_);
        primary_dtype_ = other.primary_dtype_;
        tensors_ = std::move(other.tensors_);
        fd_ = other.fd_;
        mmap_addr_ = other.mmap_addr_;
        mmap_size_ = other.mmap_size_;
        data_base_ = other.data_base_;
        other.fd_ = -1;
        other.mmap_addr_ = nullptr;
        other.mmap_size_ = 0;
        other.data_base_ = nullptr;
    }
    return *this;
}

void PhufFile::close() {
    if (mmap_addr_ != nullptr) {
        unmap_file(mmap_addr_, mmap_size_);
    }
    if (fd_ >= 0) {
#ifdef _WIN32
        ::_close(fd_);
#else
        ::close(fd_);
#endif
    }
    fd_ = -1;
    mmap_addr_ = nullptr;
    mmap_size_ = 0;
    data_base_ = nullptr;
    tensors_.clear();
}

void PhufFile::open(const std::string& path) {
    close();
    if (is_directory(path)) {
        throw std::runtime_error("'" + path + "' is a directory; run 'Phollama convert --in " + path +
                                 " --out model.phuf' first");
    }
#ifdef _WIN32
    fd_ = ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
#endif
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open PHUF file: " + path);
    }
    PhollamaStat st {};
    if (phollama_fstat(fd_, &st) != 0 || st.st_size < 16) {
#ifdef _WIN32
        ::_close(fd_);
#else
        ::close(fd_);
#endif
        fd_ = -1;
        throw std::runtime_error("Invalid or empty PHUF file: " + path);
    }
    mmap_size_ = static_cast<size_t>(st.st_size);
    mmap_addr_ = map_readonly(fd_, mmap_size_);
    if (mmap_addr_ == nullptr) {
#ifdef _WIN32
        ::_close(fd_);
#else
        ::close(fd_);
#endif
        fd_ = -1;
        mmap_addr_ = nullptr;
        throw std::runtime_error("mmap failed for PHUF file: " + path);
    }

    const auto* begin = static_cast<const uint8_t*>(mmap_addr_);
    const uint8_t* cur = begin;
    const uint8_t* end = begin + mmap_size_;

    if (std::memcmp(cur, PHUF_MAGIC, 4) != 0) {
        close();
        throw std::runtime_error("Invalid magic in PHUF file (expected 'PHUF'): " + path);
    }
    cur += 4;
    uint32_t ver = read_pod<uint32_t>(cur, end);
    if (ver != PHUF_VERSION) {
        close();
        throw std::runtime_error("Unsupported PHUF version: " + std::to_string(ver));
    }
    primary_dtype_ = static_cast<DType>(read_pod<uint32_t>(cur, end));

    std::string cfg_json = read_str(cur, end);
    config_ = PhotonConfig::from_json(JsonValue::parse(cfg_json));

    uint32_t bos_id = read_pod<uint32_t>(cur, end);
    uint32_t eos_id = read_pod<uint32_t>(cur, end);
    uint32_t pad_id = read_pod<uint32_t>(cur, end);
    uint32_t vocab_len = read_pod<uint32_t>(cur, end);
    std::vector<std::string> vocab(vocab_len);
    for (uint32_t i = 0; i < vocab_len; ++i) {
        vocab[i] = read_str(cur, end);
    }
    uint32_t merges_len = read_pod<uint32_t>(cur, end);
    std::vector<std::pair<uint32_t, uint32_t>> merges(merges_len);
    for (uint32_t i = 0; i < merges_len; ++i) {
        uint32_t a = read_pod<uint32_t>(cur, end);
        uint32_t b = read_pod<uint32_t>(cur, end);
        merges[i] = {a, b};
    }
    tokenizer_.load_from_vocab_and_merges(std::move(vocab), std::move(merges), bos_id, eos_id, pad_id);

    uint32_t n_tensors = read_pod<uint32_t>(cur, end);
    for (uint32_t i = 0; i < n_tensors; ++i) {
        PhufTensorInfo info;
        info.name = read_str(cur, end);
        info.dtype = static_cast<DType>(read_pod<uint32_t>(cur, end));
        uint32_t ndim = read_pod<uint32_t>(cur, end);
        info.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            info.shape[d] = read_pod<uint64_t>(cur, end);
        }
        info.offset = read_pod<uint64_t>(cur, end);
        info.byte_length = read_pod<uint64_t>(cur, end);
        tensors_.emplace(info.name, std::move(info));
    }

    size_t header_bytes = static_cast<size_t>(cur - begin);
    size_t data_offset = align_up(header_bytes, PHUF_ALIGNMENT);
    if (data_offset > mmap_size_) {
        close();
        throw std::runtime_error("Corrupt PHUF data offset");
    }
    data_base_ = begin + data_offset;
    for (const auto& [name, t] : tensors_) {
        if (data_offset + t.offset + t.byte_length > mmap_size_) {
            close();
            throw std::runtime_error("Tensor '" + name + "' exceeds PHUF file size");
        }
    }
    path_ = path;
}

WeightView PhufFile::get_weight_2d(const std::string& name, size_t expected_rows, size_t expected_cols) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing required 2D tensor in PHUF: " + name);
    }
    const PhufTensorInfo& t = it->second;
    if (t.shape.size() != 2 || t.shape[0] != expected_rows || t.shape[1] != expected_cols) {
        throw std::runtime_error("Shape mismatch for tensor '" + name + "': expected [" +
                                 std::to_string(expected_rows) + ", " + std::to_string(expected_cols) + "]");
    }
    return WeightView{data_base_ + t.offset, expected_rows, expected_cols, t.dtype};
}

const float* PhufFile::get_f32_1d(const std::string& name, size_t expected_len) const {
    const float* p = get_optional_f32_1d(name, expected_len);
    if (p == nullptr) {
        throw std::runtime_error("Missing required 1D F32 tensor in PHUF: " + name);
    }
    return p;
}

const float* PhufFile::get_optional_f32_1d(const std::string& name, size_t expected_len) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return nullptr;
    const PhufTensorInfo& t = it->second;
    if (t.dtype != DType::F32 || t.shape.size() != 1 || t.shape[0] != expected_len) {
        throw std::runtime_error("Shape/dtype mismatch for 1D F32 tensor '" + name + "'");
    }
    return reinterpret_cast<const float*>(data_base_ + t.offset);
}

uint64_t PhufFile::total_parameter_count() const {
    uint64_t total = 0;
    for (const auto& [_, t] : tensors_) {
        uint64_t elems = 1;
        for (uint64_t d : t.shape) elems *= d;
        total += elems;
    }
    return total;
}

uint64_t PhufFile::total_weight_bytes() const {
    uint64_t total = 0;
    for (const auto& [_, t] : tensors_) total += t.byte_length;
    return total;
}

void write_phuf_file(const std::string& out_path,
                     const PhotonConfig& cfg,
                     const Tokenizer& tok,
                     const std::vector<RawTensorInput>& tensors,
                     DType weight_dtype) {
    struct EncodedBlob {
        PhufTensorInfo info;
        std::vector<uint8_t> bytes;
    };

    std::vector<EncodedBlob> encoded;
    encoded.reserve(tensors.size());
    uint64_t running_offset = 0;

    for (const auto& src : tensors) {
        EncodedBlob blob;
        blob.info.name = src.name;
        blob.info.shape = src.shape;

        DType chosen_dtype = DType::F32;
        if (src.quantizable_2d && src.shape.size() == 2) {
            if (weight_dtype == DType::Q8_0 && (src.shape[1] % Q8_BLOCK_SIZE != 0)) {
                chosen_dtype = DType::F16; // Fallback if cols not divisible by 32
            } else {
                chosen_dtype = weight_dtype;
            }
        }
        blob.info.dtype = chosen_dtype;

        if (src.shape.size() == 2) {
            blob.bytes = encode_weights(src.f32_data.data(), src.shape[0], src.shape[1], chosen_dtype);
        } else {
            blob.bytes.resize(src.f32_data.size() * sizeof(float));
            std::memcpy(blob.bytes.data(), src.f32_data.data(), blob.bytes.size());
        }

        running_offset = align_up(running_offset, PHUF_ALIGNMENT);
        blob.info.offset = running_offset;
        blob.info.byte_length = blob.bytes.size();
        running_offset += blob.bytes.size();
        encoded.push_back(std::move(blob));
    }

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open output PHUF path: " + out_path);

    ofs.write(PHUF_MAGIC, 4);
    write_pod(ofs, PHUF_VERSION);
    write_pod(ofs, static_cast<uint32_t>(weight_dtype));

    std::string cfg_str = JsonValue(cfg.to_json()).dump();
    write_str(ofs, cfg_str);

    write_pod(ofs, tok.bos_id());
    write_pod(ofs, tok.eos_id());
    write_pod(ofs, tok.pad_id());
    uint32_t vocab_len = static_cast<uint32_t>(tok.vocab().size());
    write_pod(ofs, vocab_len);
    for (const auto& s : tok.vocab()) {
        write_str(ofs, s);
    }
    uint32_t merges_len = static_cast<uint32_t>(tok.merges().size());
    write_pod(ofs, merges_len);
    for (const auto& [a, b] : tok.merges()) {
        write_pod(ofs, a);
        write_pod(ofs, b);
    }

    uint32_t n_tensors = static_cast<uint32_t>(encoded.size());
    write_pod(ofs, n_tensors);
    for (const auto& e : encoded) {
        write_str(ofs, e.info.name);
        write_pod(ofs, static_cast<uint32_t>(e.info.dtype));
        uint32_t ndim = static_cast<uint32_t>(e.info.shape.size());
        write_pod(ofs, ndim);
        for (uint64_t d : e.info.shape) {
            write_pod(ofs, d);
        }
        write_pod(ofs, e.info.offset);
        write_pod(ofs, e.info.byte_length);
    }

    size_t pos_after_header = static_cast<size_t>(ofs.tellp());
    size_t data_start = align_up(pos_after_header, PHUF_ALIGNMENT);
    if (data_start > pos_after_header) {
        std::vector<char> pad(data_start - pos_after_header, 0);
        ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }

    uint64_t cur_rel = 0;
    for (const auto& e : encoded) {
        if (e.info.offset > cur_rel) {
            std::vector<char> pad(e.info.offset - cur_rel, 0);
            ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            cur_rel = e.info.offset;
        }
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        cur_rel += e.bytes.size();
    }
}

void create_toy_phuf_model(const std::string& out_path,
                           DType weight_dtype,
                           uint32_t seed,
                           bool enforce_exact_bottleneck_identity) {
    Tokenizer tok;
    tok.init_byte_level_vocab();

    PhotonConfig cfg;
    cfg.model_name = "photon-toy-2level";
    cfg.vocab_size = static_cast<uint32_t>(tok.vocab_size()); // 320
    cfg.d_embed_0 = 32;

    // Level 1: C_1 = 4, concatenate chunker (4 * 32 = 128 == D_1), GQA (4 heads, 2 kv heads, head_dim = 32)
    PhotonLevelConfig lv1;
    lv1.chunk_size = 4;
    lv1.converter_tokens = 2;
    lv1.d_model = 128;
    lv1.d_ff = 256;
    lv1.n_heads = 4;
    lv1.n_kv_heads = 2;
    lv1.head_dim = 32;
    lv1.n_enc_layers = 2;
    lv1.n_dec_layers = 2;
    lv1.chunker_has_linear = false; // Exact match to Table 10-12 Enc (l=1) concatenate!

    // Level 2: C_2 = 4, linear chunker (4 * 128 = 512 -> 128 == D_2)
    PhotonLevelConfig lv2;
    lv2.chunk_size = 4;
    lv2.converter_tokens = 2;
    lv2.d_model = 128;
    lv2.d_ff = 256;
    lv2.n_heads = 4;
    lv2.n_kv_heads = 2;
    lv2.head_dim = 32;
    lv2.n_enc_layers = 2;
    lv2.n_dec_layers = 2;
    lv2.chunker_has_linear = true; // Exact match to Table 10-12 Enc (l=2) linear!

    cfg.levels = {lv1, lv2};

    std::mt19937 rng(seed);
    std::vector<RawTensorInput> tensors;

    auto add_2d = [&](const std::string& name, uint64_t rows, uint64_t cols, float scale_override = -1.0f) {
        RawTensorInput t;
        t.name = name;
        t.shape = {rows, cols};
        t.quantizable_2d = true;
        t.f32_data.resize(rows * cols);
        float std_dev = (scale_override >= 0.0f)
                            ? scale_override
                            : (1.0f / std::sqrt(static_cast<float>(cols)));
        if (std_dev == 0.0f) {
            std::fill(t.f32_data.begin(), t.f32_data.end(), 0.0f);
        } else {
            std::normal_distribution<float> dist(0.0f, std_dev);
            for (float& v : t.f32_data) v = dist(rng);
        }
        tensors.push_back(std::move(t));
    };

    auto add_1d_ones = [&](const std::string& name, uint64_t len) {
        RawTensorInput t;
        t.name = name;
        t.shape = {len};
        t.quantizable_2d = false;
        t.f32_data.assign(len, 1.0f);
        tensors.push_back(std::move(t));
    };

    auto add_1d_rand = [&](const std::string& name, uint64_t len, float std_dev) {
        RawTensorInput t;
        t.name = name;
        t.shape = {len};
        t.quantizable_2d = false;
        t.f32_data.resize(len);
        std::normal_distribution<float> dist(0.0f, std_dev);
        for (float& v : t.f32_data) v = dist(rng);
        tensors.push_back(std::move(t));
    };

    auto add_transformer_block = [&](const std::string& prefix, const PhotonLevelConfig& lv, float resid_scale) {
        uint64_t d = lv.d_model;
        uint64_t q_dim = static_cast<uint64_t>(lv.n_heads) * lv.head_dim;
        uint64_t kv_dim = static_cast<uint64_t>(lv.n_kv_heads) * lv.head_dim;
        add_1d_ones(prefix + ".attn_norm.weight", d);
        add_2d(prefix + ".wq.weight", q_dim, d);
        add_2d(prefix + ".wk.weight", kv_dim, d);
        add_2d(prefix + ".wv.weight", kv_dim, d);
        add_2d(prefix + ".wo.weight", d, q_dim, resid_scale);
        add_1d_ones(prefix + ".ffn_norm.weight", d);
        add_2d(prefix + ".w_gate.weight", lv.d_ff, d);
        add_2d(prefix + ".w_up.weight", lv.d_ff, d);
        add_2d(prefix + ".w_down.weight", d, lv.d_ff, resid_scale);
    };

    // Base encoder embedder: [vocab_size, d_embed_0]
    add_2d("embed_0.weight", cfg.vocab_size, cfg.d_embed_0, enforce_exact_bottleneck_identity ? 0.0f : 0.05f);

    // Encoders l = 1..L (1-indexed in tensor names: enc.1, enc.2)
    for (size_t idx = 0; idx < cfg.levels.size(); ++idx) {
        const auto& lv = cfg.levels[idx];
        uint32_t d_prev = (idx == 0) ? cfg.d_embed_0 : cfg.levels[idx - 1].d_model;
        std::string p = "enc." + std::to_string(idx + 1);
        if (lv.chunker_has_linear) {
            add_2d(p + ".chunker.weight", lv.d_model, static_cast<uint64_t>(lv.chunk_size) * d_prev);
        }
        float rscale = (enforce_exact_bottleneck_identity && idx == 0) ? 0.0f : -1.0f;
        for (uint32_t layer = 0; layer < lv.n_enc_layers; ++layer) {
            add_transformer_block(p + ".layers." + std::to_string(layer), lv, rscale);
        }
        add_1d_ones(p + ".norm.weight", lv.d_model);
    }

    // Decoders l = L..1 (dec.2, dec.1)
    for (size_t idx = cfg.levels.size(); idx-- > 0;) {
        const auto& lv = cfg.levels[idx];
        uint32_t d_target = (idx == 0) ? lv.d_model : cfg.levels[idx - 1].d_model;
        std::string p = "dec." + std::to_string(idx + 1);

        add_1d_rand(p + ".start_latent", lv.d_model, enforce_exact_bottleneck_identity ? 0.0f : 0.05f);
        // Converter expands D_l -> R_l * d_target
        add_2d(p + ".converter.weight",
               static_cast<uint64_t>(lv.converter_tokens) * d_target,
               lv.d_model,
               (enforce_exact_bottleneck_identity && idx == 1) ? 0.0f : -1.0f);

        PhotonLevelConfig dec_block_cfg = lv;
        dec_block_cfg.d_model = d_target;
        dec_block_cfg.head_dim = d_target / dec_block_cfg.n_heads;

        if (idx == 0) {
            add_2d("dec.1.token_embed.weight", cfg.vocab_size, d_target, 0.05f);
        } else if (idx > 0) {
            // Seed vector for step j=1 inside continuous latent decoder G^{(l)} (l >= 2)
            add_1d_rand(p + ".step_seed", d_target, enforce_exact_bottleneck_identity ? 0.0f : 0.05f);
        }

        float rscale = (enforce_exact_bottleneck_identity && idx == 1) ? 0.0f : -1.0f;
        for (uint32_t layer = 0; layer < lv.n_dec_layers; ++layer) {
            add_transformer_block(p + ".layers." + std::to_string(layer), dec_block_cfg, rscale);
        }
        add_1d_ones(p + ".norm.weight", d_target);
    }

    // Output LM head [vocab_size, D_1] (bias slightly toward printable ASCII in toy model)
    {
        RawTensorInput lm;
        lm.name = "lm_head.weight";
        lm.shape = {cfg.vocab_size, cfg.levels[0].d_model};
        lm.quantizable_2d = true;
        lm.f32_data.resize(lm.shape[0] * lm.shape[1]);
        std::normal_distribution<float> dist(0.0f, 0.08f);
        for (float& v : lm.f32_data) v = dist(rng);
        tensors.push_back(std::move(lm));
    }

    write_phuf_file(out_path, cfg, tok, tensors, weight_dtype);
}

void convert_safetensors_dir_to_phuf(const std::string& in_dir,
                                     const std::string& out_path,
                                     DType target_dtype) {
    std::string cfg_path = in_dir + "/config.json";
    std::string st_path = in_dir + "/model.safetensors";
    std::string tok_path = in_dir + "/tokenizer.json";

    if (!file_exists(cfg_path)) {
        throw std::runtime_error("Missing config.json in " + in_dir);
    }
    if (!file_exists(st_path)) {
        throw std::runtime_error("Missing model.safetensors in " + in_dir);
    }

    PhotonConfig cfg = PhotonConfig::from_json(JsonValue::parse(read_text_file(cfg_path)));
    Tokenizer tok;
    if (file_exists(tok_path)) {
        tok.load_hf_tokenizer_json(read_text_file(tok_path));
    } else {
        tok.init_byte_level_vocab();
    }

    // mmap SafeTensors file: [8-byte uint64 LE header_len][JSON header][raw tensor buffers]
#ifdef _WIN32
    int fd = ::_open(st_path.c_str(), _O_RDONLY | _O_BINARY);
#else
    int fd = ::open(st_path.c_str(), O_RDONLY);
#endif
    if (fd < 0) throw std::runtime_error("Failed to open " + st_path);
    PhollamaStat st {};
    if (phollama_fstat(fd, &st) != 0 || st.st_size < 8) {
#ifdef _WIN32
        ::_close(fd);
#else
        ::close(fd);
#endif
        throw std::runtime_error("Invalid safetensors file: " + st_path);
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    void* addr = map_readonly(fd, file_size);
    if (addr == nullptr) {
#ifdef _WIN32
        ::_close(fd);
#else
        ::close(fd);
#endif
        throw std::runtime_error("mmap failed on " + st_path);
    }

    std::vector<RawTensorInput> raw_tensors;
    try {
        const auto* bytes = static_cast<const uint8_t*>(addr);
        uint64_t header_len = 0;
        std::memcpy(&header_len, bytes, sizeof(uint64_t));
        if (8 + header_len > file_size) {
            throw std::runtime_error("Corrupt safetensors header length");
        }
        std::string_view header_sv(reinterpret_cast<const char*>(bytes + 8), header_len);
        JsonValue header_json = JsonValue::parse(header_sv);
        const uint8_t* body_base = bytes + 8 + header_len;
        size_t body_size = file_size - 8 - header_len;

        for (const auto& [tname, meta] : header_json.as_object()) {
            if (tname == "__metadata__") continue;
            std::string dt = meta.at_or_null("dtype").as_string();
            const auto& shape_arr = meta.at_or_null("shape").as_array();
            const auto& offsets = meta.at_or_null("data_offsets").as_array();
            if (offsets.size() != 2) throw std::runtime_error("Invalid data_offsets for " + tname);

            uint64_t off_begin = static_cast<uint64_t>(offsets[0].as_int(0));
            uint64_t off_end = static_cast<uint64_t>(offsets[1].as_int(0));
            if (off_end < off_begin || off_end > body_size) {
                throw std::runtime_error("Out-of-bounds safetensors slice for " + tname);
            }

            RawTensorInput rt;
            rt.name = tname;
            uint64_t elems = 1;
            for (const auto& d : shape_arr) {
                uint64_t dim = static_cast<uint64_t>(d.as_int(0));
                rt.shape.push_back(dim);
                elems *= dim;
            }
            rt.quantizable_2d = (rt.shape.size() == 2);
            rt.f32_data.resize(elems);

            const uint8_t* src_ptr = body_base + off_begin;
            if (dt == "F32") {
                if (off_end - off_begin != elems * 4) throw std::runtime_error("Size mismatch F32 " + tname);
                std::memcpy(rt.f32_data.data(), src_ptr, elems * 4);
            } else if (dt == "F16") {
                if (off_end - off_begin != elems * 2) throw std::runtime_error("Size mismatch F16 " + tname);
                const auto* h = reinterpret_cast<const uint16_t*>(src_ptr);
                for (uint64_t i = 0; i < elems; ++i) rt.f32_data[i] = fp16_to_fp32(h[i]);
            } else if (dt == "BF16") {
                if (off_end - off_begin != elems * 2) throw std::runtime_error("Size mismatch BF16 " + tname);
                const auto* b = reinterpret_cast<const uint16_t*>(src_ptr);
                for (uint64_t i = 0; i < elems; ++i) rt.f32_data[i] = bf16_to_fp32(b[i]);
            } else {
                throw std::runtime_error("Unsupported safetensors dtype '" + dt + "' on tensor " + tname);
            }
            raw_tensors.push_back(std::move(rt));
        }
    } catch (...) {
        unmap_file(addr, file_size);
#ifdef _WIN32
        ::_close(fd);
#else
        ::close(fd);
#endif
        throw;
    }

    unmap_file(addr, file_size);
#ifdef _WIN32
    ::_close(fd);
#else
    ::close(fd);
#endif

    write_phuf_file(out_path, cfg, tok, raw_tensors, target_dtype);
}

} // namespace phollama
