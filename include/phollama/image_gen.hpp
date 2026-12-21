#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace phollama {

struct ImageGenConfig {
    std::string bin_path;
    std::string model_path;
    std::string output_dir;
    uint32_t default_steps = 8;
    float default_cfg = 1.0f;
    uint32_t timeout_ms = 120000;

    bool configured() const noexcept {
        return !bin_path.empty() && !model_path.empty();
    }
};

struct ImageGenRequest {
    std::string prompt;
    std::string negative_prompt;
    uint32_t width = 1024;
    uint32_t height = 1024;
    uint32_t n = 1;
    int64_t seed = -1;
    uint32_t steps = 0;      // 0 = use config default
    float cfg_scale = -1.0f; // < 0 = use config default
    std::string response_format = "b64_json"; // "b64_json" or "url"
};

struct GeneratedImageItem {
    std::string b64_json;
    std::string url;
    std::string filename;
    std::string revised_prompt;
    int64_t seed = 0;
};

struct ImageGenResult {
    bool ok = false;
    int http_status = 200;
    std::string error;
    int64_t created = 0;
    std::vector<GeneratedImageItem> data;
};

// Parse "WxH" size strings (e.g. "1024x1024"). Returns false on invalid input.
bool parse_image_size(const std::string& size_str, uint32_t& width_out, uint32_t& height_out);

// Standard RFC 4648 base64 encoder/decoder exposed for multimodal & image APIs.
std::string base64_encode(const uint8_t* data, size_t len);
bool base64_decode(const std::string& input, std::vector<uint8_t>& out);

// Validate artifact filename (strict basename, no path separators or traversal).
bool is_valid_artifact_filename(const std::string& name);

// Execute configured image generation binary safely via fork/execvp (no shell).
ImageGenResult generate_images_via_subprocess(const ImageGenConfig& cfg,
                                              const ImageGenRequest& req);

} // namespace phollama
