#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace phollama {

enum class ImatrixSourceKind {
    None,
    ExternalGguf,
    ExternalDat,
    ProfileJson,
    BuiltinProfile,
};

const char* imatrix_source_kind_name(ImatrixSourceKind kind);

struct ImatrixEntry {
    // Normalized E[a^2]: in_sum2 / count for GGUF, sums / ncall for legacy .dat.
    // Length is either n_cols (shared) or n_experts * n_cols (per-expert).
    std::vector<float> values;
    std::vector<float> activations; // optional normalized in_sum / count
    std::vector<float> stats;       // optional GGUF .stats vector
    int64_t n_counts = 0;
};

struct SensitivityProfile {
    std::string profile_id;
    std::string arch;
    uint32_t version = 1;
    uint32_t n_layers_ref = 0;
    // Normalized layer depth u in [0, 1] -> sensitivity multiplier, piecewise-linearly interpolated.
    std::vector<std::pair<float, float>> depth_knots;
    float full_attn_layer_mult = 1.15f;
    float down_proj_mult = 1.45f;
    float gate_proj_mult = 1.00f;
    float up_proj_mult = 0.90f;
    float gate_up_proj_mult = 1.00f;
    std::unordered_map<std::string, float> tensor_scores;
    std::string remote_url;
};

struct ImatrixBundle {
    ImatrixSourceKind source_kind = ImatrixSourceKind::None;
    std::string source_label = "none";
    std::vector<std::string> datasets;
    int32_t chunk_count = 0;
    int32_t chunk_size = 0;
    std::unordered_map<std::string, ImatrixEntry> entries;
    SensitivityProfile profile;
    bool has_profile = false;
    // Deterministic 64-bit FNV-1a fingerprint over source_kind, profile_id, entries, and tensor_scores.
    // Strictly 0 when disabled/empty.
    uint64_t fingerprint_u64 = 0;
};

struct ImatrixResolveOptions {
    std::string model_path;
    std::string arch;
    std::string model_name;
    // "" or "auto" = auto-discover sidecar/cache and attach built-in profile.
    // "none" = disable imatrix (and built-in profile unless sensitivity_profile is set).
    // Otherwise = explicit local file path or URL (http/https/hf/file).
    std::string imatrix_path;
    bool auto_fetch = false;
    std::string sensitivity_profile; // Optional built-in profile id or .phsp.json path.
};

enum class MoeProjRole {
    Down,
    Gate,
    Up,
    GateUp,
};

struct MoeTensorAllocSpec {
    std::string gguf_name;
    int32_t layer_idx = 0;
    int32_t n_layers = 1;
    MoeProjRole role = MoeProjRole::Gate;
    bool is_full_attn_layer = false;
    uint64_t n_elements = 0;
    size_t n_cols = 0;
    size_t n_rows_total = 0;
};

struct MoeMixedAllocResult {
    std::vector<uint32_t> assigned_ggml_types;
    std::vector<double> sensitivity_scores;
    uint64_t total_bytes = 0;
    uint64_t budget_bytes = 0;
    double effective_bpw = 0.0;
    double weighted_distortion = 0.0;
    std::map<uint32_t, size_t> type_counts;
};

// Load an external imatrix or sensitivity profile (.gguf, legacy .dat, or .phsp.json).
bool load_imatrix_file(const std::string& path, ImatrixBundle& out, std::string* err = nullptr);

// Lookup normalized imatrix slice for a tensor (and optional expert index).
// If no matching entry exists or dimensions do not align, returns nullptr.
const float* lookup_imatrix_tensor(const ImatrixBundle& bundle,
                                   const std::string& gguf_name,
                                   size_t n_cols,
                                   size_t n_experts,
                                   size_t expert_idx,
                                   std::vector<float>& scratch_out,
                                   bool* is_per_expert_out = nullptr);

// Data-free bounded column-RMS importance fallback when no calibrated imatrix exists.
void compute_weight_channel_imatrix(const float* f32_weights,
                                    size_t n_rows,
                                    size_t n_cols,
                                    std::vector<float>& out);

// Recompute deterministic 64-bit FNV-1a fingerprint on a bundle.
uint64_t compute_imatrix_fingerprint(const ImatrixBundle& bundle);

// Built-in sensitivity profiles for major MoE architectures.
SensitivityProfile get_builtin_sensitivity_profile(std::string_view arch,
                                                   std::string_view model_name,
                                                   std::string_view override_id = "");
std::vector<std::string> list_builtin_sensitivity_profiles();

// Resolve imatrix + sensitivity profile for a model load.
ImatrixBundle resolve_imatrix_for_model(const ImatrixResolveOptions& req);

// GSQ-RCO-equivalent convex rate-distortion mixed-precision allocator for MoE tensors.
MoeMixedAllocResult allocate_sensitivity_mixed_moe_types(
    const std::vector<MoeTensorAllocSpec>& specs,
    const ImatrixBundle& imatrix,
    double target_bpw = 3.25);

// Evaluate piecewise-linear depth multiplier at normalized depth u in [0, 1].
float eval_sensitivity_depth_mult(const SensitivityProfile& profile, float norm_depth);

} // namespace phollama
