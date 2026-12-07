#pragma once

#include "phollama/json.hpp"
#include "phollama/tensor.hpp"
#include "phollama/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace phollama {

struct PhotonLevelConfig {
    uint32_t chunk_size = 4;        // C_l
    uint32_t converter_tokens = 2;  // R_l (conditioning prefix length from U^{(l)})
    uint32_t d_model = 128;         // D_l
    uint32_t d_ff = 256;            // SwiGLU intermediate size
    uint32_t n_heads = 4;
    uint32_t n_kv_heads = 4;
    uint32_t head_dim = 32;
    uint32_t n_enc_layers = 2;      // Context Encoder F^{(l)} layers
    uint32_t n_dec_layers = 2;      // Context Decoder G^{(l)} layers
    bool chunker_has_linear = true; // false => pure concatenation (requires C_l * D_{l-1} == D_l)
    float rope_theta = 0.0f;        // 0 => inherit global PhotonConfig::rope_theta
    float rope_scale = 1.0f;        // Linear position scaling factor (>= 1.0 extends long-context horizon)
};

struct PhotonConfig {
    std::string model_name = "photon-model";
    uint32_t vocab_size = 320;
    uint32_t d_embed_0 = 32; // Base token embedding dim D_0
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    uint32_t max_context_tokens = 32768;
    std::vector<PhotonLevelConfig> levels;

    uint32_t num_levels() const { return static_cast<uint32_t>(levels.size()); }

    // Meta-context length B = \prod_{l=1}^L C_l
    uint32_t meta_context_size() const {
        uint32_t b = 1;
        for (const auto& lv : levels) b *= lv.chunk_size;
        return b;
    }

    // Cumulative stride C_{\le l} = \prod_{k=1}^l C_k (with C_{\le 0} = 1)
    uint32_t cumulative_chunk_size(size_t level_1based) const {
        uint32_t prod = 1;
        for (size_t k = 0; k < level_1based && k < levels.size(); ++k) {
            prod *= levels[k].chunk_size;
        }
        return prod;
    }

    JsonObject to_json() const;
    static PhotonConfig from_json(const JsonValue& v);
};

struct PhufTensorInfo {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t byte_length = 0;
};

class PhufFile {
public:
    PhufFile() = default;
    ~PhufFile();

    PhufFile(const PhufFile&) = delete;
    PhufFile& operator=(const PhufFile&) = delete;
    PhufFile(PhufFile&& other) noexcept;
    PhufFile& operator=(PhufFile&& other) noexcept;

    void open(const std::string& path);
    void close();

    const PhotonConfig& config() const { return config_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }
    DType primary_dtype() const { return primary_dtype_; }
    const std::string& path() const { return path_; }
    const std::unordered_map<std::string, PhufTensorInfo>& tensors() const { return tensors_; }

    WeightView get_weight_2d(const std::string& name, size_t expected_rows, size_t expected_cols) const;
    const float* get_f32_1d(const std::string& name, size_t expected_len) const;
    const float* get_optional_f32_1d(const std::string& name, size_t expected_len) const;

    uint64_t total_parameter_count() const;
    uint64_t total_weight_bytes() const;

private:
    std::string path_;
    PhotonConfig config_;
    Tokenizer tokenizer_;
    DType primary_dtype_ = DType::F32;
    std::unordered_map<std::string, PhufTensorInfo> tensors_;

    int fd_ = -1;
    void* mmap_addr_ = nullptr;
    size_t mmap_size_ = 0;
    const uint8_t* data_base_ = nullptr;
};

struct RawTensorInput {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> f32_data;
    bool quantizable_2d = false;
};

void write_phuf_file(const std::string& out_path,
                     const PhotonConfig& cfg,
                     const Tokenizer& tok,
                     const std::vector<RawTensorInput>& tensors,
                     DType weight_dtype);

void create_toy_phuf_model(const std::string& out_path,
                           DType weight_dtype = DType::F32,
                           uint32_t seed = 42,
                           bool enforce_exact_bottleneck_identity = false);

void convert_safetensors_dir_to_phuf(const std::string& in_dir,
                                     const std::string& out_path,
                                     DType target_dtype);

} // namespace phollama
