#pragma once

#include "phollama/engine.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace phollama {

struct PullProgress {
    std::string status; // "resolving", "downloading", "verifying", "success"
    std::string filename;
    uint64_t completed_bytes = 0;
    uint64_t total_bytes = 0;
};

struct PullOptions {
    std::string models_dir; // Empty = phollama::default_models_dir() (~/.phollama/models or $PHOLLAMA_MODELS)
    std::string output_path; // Optional explicit destination file path
    std::string hf_token;    // Optional; falls back to HF_TOKEN / HUGGING_FACE_HUB_TOKEN env vars
    bool allow_resume = true;
    bool verify_magic = true;
};

struct PullResult {
    std::string saved_path;
    std::string filename;
    std::string resolved_url;
    uint64_t total_bytes = 0;
    ModelFormat format = ModelFormat::Unknown;
};

struct ParsedPullSpec {
    bool is_direct_url = false;
    std::string direct_url;
    std::string hf_repo;
    std::string hf_filename;
    std::string quant_hint = "Q4_K_M";
    std::string revision = "main";
};

ParsedPullSpec parse_pull_spec(const std::string& spec);

PullResult pull_model(const std::string& spec,
                      const PullOptions& opts = {},
                      const std::function<bool(const PullProgress&)>& on_progress = nullptr);

bool has_pull_support();

} // namespace phollama
