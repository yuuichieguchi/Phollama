#pragma once

#include "phollama/catalog.hpp"
#include "phollama/engine.hpp"
#include "phollama/json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace phollama {

struct LaunchPlan {
    std::string model_input;
    std::string resolved_path_or_spec;
    std::string model_format;
    std::string architecture;
    std::string tier = "default";
    std::string provider = "auto";
    bool is_local = false;
    bool is_moe = false;
    bool needs_download = false;

    uint64_t weight_bytes = 0;
    uint64_t estimated_active_ram_bytes = 0;
    uint64_t estimated_kv_bytes = 0;
    uint64_t estimated_moe_cache_bytes = 0;
    uint64_t estimated_total_mem_bytes = 0;
    uint64_t available_ram_bytes = 0;
    uint64_t total_ram_bytes = 0;
    uint64_t free_disk_bytes = 0;

    uint32_t context_size = 0;
    uint32_t n_parallel = 1;
    std::string cache_type_k = "f16";
    std::string cache_type_v = "f16";
    std::string moe_quant = "none";
    std::string dense_quant = "none";
    std::string imatrix_path;
    std::string sensitivity_profile;
    float moe_target_bpw = 0.0f;
    std::string vision_mode = "auto";
    std::string split_mode = "layer";
    std::string layer_split_spec;
    bool cpu_moe = false;
    bool moe_cache_aware = false;
    float moe_cache_bias = 0.30f;
    bool moe_adapt_mid = false;
    bool io_uring_available = false;
    bool kv_streaming = false;
    int32_t kv_resident_layers = -1;
    bool kv_grow = false;
    uint32_t kv_grow_init = 0;
    int32_t kv_hadamard = -1;
    uint64_t estimated_kv_vram_bytes = 0;
    uint64_t estimated_kv_host_bytes = 0;
    uint64_t estimated_kv_stage_bytes = 0;
    std::string kv_virtual_mode = "auto";
    bool kv_virtual_active = false;
    uint64_t estimated_vkv_resident_bytes = 0;
    uint64_t estimated_vkv_nvme_bytes = 0;

    FitLevel fit = FitLevel::Tight;
    std::vector<std::string> compatibility_notes;
    std::vector<std::string> warnings;
};

LaunchPlan compute_launch_plan(const std::string& model_spec,
                               const EngineLoadOptions& opts,
                               const HardwareProfile& hw);

std::string format_launch_plan_text(const LaunchPlan& plan);
JsonValue launch_plan_to_json(const LaunchPlan& plan);

} // namespace phollama
