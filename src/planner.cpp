#include "phollama/planner.hpp"

#include "phollama/moe_coactivation.hpp"
#include "phollama/safetensors_vision.hpp"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace phollama {

namespace {

double bytes_to_gib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0);
}

std::string fmt_gib(uint64_t b) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << bytes_to_gib(b) << " GiB";
    return oss.str();
}

double quant_bytes_per_param(const std::string& q) {
    if (q == "q2_0" || q == "q2_k" || q == "iq2_xxs" || q == "iq2_xs" || q == "iq2_s") return 0.35;
    if (q == "iq3_xxs" || q == "q3_k") return 0.45;
    if (q == "q4_0" || q == "q4_k" || q == "auto" || q == "mixed") return 0.56;
    if (q == "q8_0") return 1.06;
    return 0.0; // keep original weight size
}

double kv_dtype_bytes_per_elem(const std::string& dt) {
    if (dt == "q4_0" || dt == "hq4_0" || dt == "q4_0_h" || dt == "q4_1" || dt == "iq4_nl") return 0.56;
    if (dt == "q5_0" || dt == "q5_1") return 0.69;
    if (dt == "q8_0" || dt == "f8_e4m3") return 1.06;
    if (dt == "f32") return 4.0;
    return 2.0; // f16 / bf16
}

} // namespace

LaunchPlan compute_launch_plan(const std::string& model_spec,
                               const EngineLoadOptions& opts,
                               const HardwareProfile& hw) {
    LaunchPlan plan;
    plan.model_input = model_spec;
    plan.tier = opts.tier.empty() ? "default" : opts.tier;
    plan.provider = opts.provider.empty() ? "auto" : opts.provider;
    plan.available_ram_bytes = hw.available_ram_bytes;
    plan.total_ram_bytes = hw.total_ram_bytes;
    plan.free_disk_bytes = hw.free_disk_bytes;
    plan.n_parallel = std::max<uint32_t>(1u, opts.n_parallel);
    plan.cache_type_k = opts.cache_type_k;
    plan.cache_type_v = opts.cache_type_v;
    plan.moe_quant = opts.moe_quant;
    plan.dense_quant = opts.dense_quant;
    plan.imatrix_path = opts.imatrix_path;
    plan.sensitivity_profile = opts.sensitivity_profile;
    plan.moe_target_bpw = opts.moe_target_bpw;
    plan.vision_mode = opts.vision_mode;
    plan.split_mode = opts.split_mode;
    plan.layer_split_spec = opts.layer_split_spec;
    plan.cpu_moe = opts.cpu_moe;
    plan.moe_cache_aware = opts.moe_cache_aware;
    plan.moe_cache_bias = std::clamp(opts.moe_cache_bias, 0.0f, 5.0f);
    plan.moe_adapt_mid = opts.moe_adapt_mid;
    plan.io_uring_available = io_uring_backend_available();

    std::error_code ec;
    const bool path_exists = !model_spec.empty() && std::filesystem::exists(model_spec, ec);
    if (path_exists) {
        plan.is_local = true;
        plan.resolved_path_or_spec = model_spec;
        try {
            ModelMetadata meta = probe_model_metadata(model_spec, opts.model_alias);
            plan.model_format = meta.format;
            plan.architecture = meta.architecture;
            plan.weight_bytes = meta.weight_bytes;
            plan.context_size = (opts.context_size > 0) ? opts.context_size
                                                        : std::min<uint32_t>(meta.max_context_tokens > 0 ? meta.max_context_tokens : 4096u, 8192u);
            if (meta.extra_details.count("is_moe")) {
                plan.is_moe = meta.extra_details.at("is_moe").as_bool(false);
            }
            uint64_t param_count = meta.parameter_count;
            double mq_bpp = quant_bytes_per_param(opts.moe_quant);
            if (opts.moe_quant == "mixed" && opts.moe_target_bpw > 0.0f) {
                mq_bpp = static_cast<double>(opts.moe_target_bpw) / 8.0;
            }
            if (plan.is_moe && mq_bpp > 0.0 && param_count > 0) {
                uint64_t est = static_cast<uint64_t>(static_cast<double>(param_count) * mq_bpp);
                plan.estimated_active_ram_bytes = std::min<uint64_t>(plan.weight_bytes, est);
            } else {
                plan.estimated_active_ram_bytes = plan.weight_bytes;
            }
        } catch (const std::exception& e) {
            plan.warnings.push_back(std::string("Metadata probe warning: ") + e.what());
        }
    } else {
        plan.is_local = false;
        plan.needs_download = true;
        plan.resolved_path_or_spec = resolve_model_alias_for_provider(model_spec, plan.provider);
        plan.model_format = "remote";
        plan.context_size = (opts.context_size > 0) ? opts.context_size : 8192u;
        for (const auto& entry : curated_catalog()) {
            if (entry.alias == model_spec || entry.repo_spec == plan.resolved_path_or_spec) {
                plan.architecture = entry.family;
                plan.is_moe = entry.is_moe;
                plan.weight_bytes = static_cast<uint64_t>(entry.disk_gib * 1024.0 * 1024.0 * 1024.0);
                plan.estimated_active_ram_bytes =
                    static_cast<uint64_t>(entry.min_ram_gib * 1024.0 * 1024.0 * 1024.0);
                break;
            }
        }
    }

    // Estimate KV cache footprint (conservative baseline when layer count unknown).
    const double kv_bpp = 0.5 * (kv_dtype_bytes_per_elem(opts.cache_type_k) +
                                 kv_dtype_bytes_per_elem(opts.cache_type_v));
    const double kv_elems_per_tok = plan.is_moe ? 65536.0 : 131072.0;
    plan.estimated_kv_bytes = static_cast<uint64_t>(
        static_cast<double>(plan.context_size) *
        static_cast<double>(plan.n_parallel) *
        kv_elems_per_tok * kv_bpp * 0.25);

    plan.kv_streaming = opts.kv_streaming;
    plan.kv_resident_layers = opts.kv_resident_layers;
    plan.kv_grow = opts.kv_grow;
    plan.kv_grow_init = opts.kv_grow_init;
    plan.kv_hadamard = opts.kv_hadamard;
    const int32_t est_layers = plan.is_moe ? 32 : 32;
    const auto kv_plan = compute_kv_streaming_plan(
        opts.kv_streaming, opts.kv_resident_layers, est_layers, plan.estimated_kv_bytes);
    plan.estimated_kv_vram_bytes = kv_plan.vram_kv_bytes + kv_plan.stage_kv_bytes;
    plan.estimated_kv_host_bytes = kv_plan.host_kv_bytes;
    plan.estimated_kv_stage_bytes = kv_plan.stage_kv_bytes;
    plan.kv_virtual_mode = opts.kv_virtual_mode;
    {
        const bool vkv_on = (opts.kv_virtual_mode == "on" || opts.kv_virtual_mode == "1") ||
                            (opts.kv_virtual_mode == "auto" && plan.context_size >= 65536u);
        plan.kv_virtual_active = vkv_on;
        if (vkv_on) {
            const uint64_t hot_toks = std::max<uint64_t>(512u, opts.kv_virtual_hot_tokens) + 8192u;
            const double ratio = (plan.context_size > 0)
                                     ? std::min(1.0, static_cast<double>(hot_toks) / static_cast<double>(plan.context_size))
                                     : 1.0;
            plan.estimated_vkv_resident_bytes = static_cast<uint64_t>(static_cast<double>(plan.estimated_kv_bytes) * ratio);
            const uint64_t cold_est = (plan.estimated_kv_bytes > plan.estimated_vkv_resident_bytes)
                                          ? (plan.estimated_kv_bytes - plan.estimated_vkv_resident_bytes)
                                          : 0ULL;
            const double qscale = (opts.kv_virtual_quant == "q8_0") ? 0.53 : ((opts.kv_virtual_quant == "asym") ? 0.41 : 0.29);
            plan.estimated_vkv_nvme_bytes = static_cast<uint64_t>(static_cast<double>(cold_est) * qscale);
        }
    }

    if (opts.moe_cache_mib > 0) {
        plan.estimated_moe_cache_bytes = static_cast<uint64_t>(opts.moe_cache_mib) * 1024ULL * 1024ULL;
    } else if (plan.is_moe && opts.cpu_moe) {
        if (!hw.is_unified_memory && hw.gpu_vram_bytes > 0) {
            plan.estimated_moe_cache_bytes = std::min<uint64_t>(
                4ULL * 1024 * 1024 * 1024,
                hw.gpu_vram_bytes / 4);
        } else {
            plan.estimated_moe_cache_bytes = std::min<uint64_t>(
                4ULL * 1024 * 1024 * 1024,
                hw.total_ram_bytes / 8);
        }
    }

    // For very large SSD-streamed MoE models (>64 GiB), active RAM is capped to working set + cache.
    if (plan.is_moe && plan.weight_bytes > 64ULL * 1024 * 1024 * 1024) {
        const uint64_t trunk_est = 6ULL * 1024 * 1024 * 1024;
        plan.estimated_active_ram_bytes = trunk_est + plan.estimated_moe_cache_bytes;
        plan.compatibility_notes.push_back("Large MoE detected: SSD Direct-I/O streaming recommended.");
    }

    plan.estimated_total_mem_bytes =
        plan.estimated_active_ram_bytes + plan.estimated_kv_bytes + (512ULL << 20);

    const uint64_t fit_capacity_bytes =
        (!hw.is_unified_memory && !opts.cpu_moe && hw.gpu_vram_bytes > hw.total_ram_bytes)
            ? hw.gpu_vram_bytes
            : hw.total_ram_bytes;
    if (fit_capacity_bytes == 0 || plan.estimated_total_mem_bytes <= (fit_capacity_bytes * 7) / 10) {
        plan.fit = FitLevel::Optimal;
    } else if (plan.estimated_total_mem_bytes <= (fit_capacity_bytes * 92) / 100) {
        plan.fit = FitLevel::Tight;
        plan.warnings.push_back("Memory footprint is tight; consider --tier compact or quantized KV cache.");
    } else {
        plan.fit = FitLevel::TooLarge;
        plan.warnings.push_back("Estimated footprint exceeds system RAM; enable --cpu-moe and --moe-quant q2_k.");
    }

    if (plan.needs_download && plan.weight_bytes > 0 && hw.free_disk_bytes > 0 &&
        plan.weight_bytes > hw.free_disk_bytes) {
        plan.warnings.push_back("Insufficient free disk space for download.");
    }

    if (hw.has_metal) plan.compatibility_notes.push_back("Apple Metal backend available.");
    if (hw.has_cuda) plan.compatibility_notes.push_back("NVIDIA CUDA backend available.");
    if (hw.has_hip) plan.compatibility_notes.push_back("AMD ROCm/HIP backend available.");
    if (hw.has_sycl) plan.compatibility_notes.push_back("Intel Arc SYCL backend available.");
    if (hw.has_vulkan) plan.compatibility_notes.push_back("Vulkan backend available.");
    if (plan.io_uring_available) plan.compatibility_notes.push_back("Linux io_uring async I/O enabled.");
    if (plan.kv_streaming) {
        plan.compatibility_notes.push_back(
            "Live KV streaming enabled (resident_layers=" +
            std::to_string(plan.kv_resident_layers < 0 ? 0 : plan.kv_resident_layers) + ").");
    }
    if (plan.kv_grow) {
        plan.compatibility_notes.push_back(
            "Dynamic KV growth enabled (init=" +
            (plan.kv_grow_init > 0 ? std::to_string(plan.kv_grow_init) : std::string("auto")) + ").");
    }
    if (plan.kv_hadamard > 0) {
        plan.compatibility_notes.push_back("Hadamard KV rotation forced on.");
    } else if (plan.kv_hadamard == 0) {
        plan.compatibility_notes.push_back("Hadamard KV rotation disabled.");
    }
    if (plan.kv_virtual_active) {
        plan.compatibility_notes.push_back(
            "Tiered Virtual KV (NVMe-VKV) enabled: mode=" + plan.kv_virtual_mode +
            ", quant=" + opts.kv_virtual_quant +
            ", resident=" + fmt_gib(plan.estimated_vkv_resident_bytes) +
            ", nvme=" + fmt_gib(plan.estimated_vkv_nvme_bytes) + ".");
    }
    if (!opts.layer_split_spec.empty()) {
        plan.compatibility_notes.push_back("Multi-GPU layer split requested: " + opts.layer_split_spec);
    }
    if (opts.vision_mode != "off") {
        std::string note = "Vision mode: " + opts.vision_mode;
        if (plan.is_local && (plan.model_format == "safetensors" || plan.model_format == "ollama")) {
            const auto vprobe = probe_embedded_safetensors_vision(plan.resolved_path_or_spec);
            if (vprobe.has_vision) {
                note += " (embedded SafeTensors: " + vprobe.projector_type +
                        ", " + std::to_string(vprobe.vision_tensor_count) + " tensors)";
            } else if (!vprobe.reason_if_unsupported.empty()) {
                note += " (embedded vision unsupported: " + vprobe.reason_if_unsupported + ")";
            }
        }
        plan.compatibility_notes.push_back(std::move(note));
    }
    return plan;
}

std::string format_launch_plan_text(const LaunchPlan& p) {
    std::ostringstream oss;
    oss << "=== Phollama Launch Plan (Dry Run) ===\n"
        << "Model Input        : " << p.model_input << "\n"
        << "Resolved Target    : " << p.resolved_path_or_spec << "\n"
        << "Location / Format  : " << (p.is_local ? "local" : "remote (download needed)")
        << " / " << p.model_format
        << (p.architecture.empty() ? "" : (" (" + p.architecture + ")")) << "\n"
        << "Tier / Provider    : " << p.tier << " / " << p.provider << "\n"
        << "MoE Model          : " << (p.is_moe ? "yes" : "no") << "\n"
        << "Context / Parallel : " << p.context_size << " / " << p.n_parallel << "\n"
        << "KV Cache DType     : K=" << p.cache_type_k << ", V=" << p.cache_type_v << "\n"
        << "Quantization       : moe=" << p.moe_quant << ", dense=" << p.dense_quant;
    if (p.moe_target_bpw > 0.0f) {
        oss << " (target " << std::fixed << std::setprecision(2) << p.moe_target_bpw << " bpw)";
    }
    if (!p.imatrix_path.empty() || !p.sensitivity_profile.empty()) {
        oss << ", imatrix=" << (p.imatrix_path.empty() ? "auto" : p.imatrix_path);
        if (!p.sensitivity_profile.empty()) oss << ", profile=" << p.sensitivity_profile;
    }
    oss << "\n"
        << "Est. Model Size    : " << fmt_gib(p.weight_bytes) << "\n"
        << "Est. Active RAM    : " << fmt_gib(p.estimated_active_ram_bytes) << "\n"
        << "Est. KV Cache      : " << fmt_gib(p.estimated_kv_bytes)
        << (p.kv_streaming ? (" (VRAM " + fmt_gib(p.estimated_kv_vram_bytes) + ", host " + fmt_gib(p.estimated_kv_host_bytes) + ")") : "") << "\n"
        << "KV Controls        : streaming=" << (p.kv_streaming ? "on" : "off")
        << ", grow=" << (p.kv_grow ? "on" : "off")
        << ", hadamard=" << (p.kv_hadamard > 0 ? "on" : (p.kv_hadamard == 0 ? "off" : "auto"))
        << ", virtual=" << (p.kv_virtual_active ? ("on(" + fmt_gib(p.estimated_vkv_resident_bytes) + " gpu / " + fmt_gib(p.estimated_vkv_nvme_bytes) + " nvme)") : p.kv_virtual_mode) << "\n"
        << "Est. MoE Cache     : " << fmt_gib(p.estimated_moe_cache_bytes) << "\n"
        << "Est. Total Memory  : " << fmt_gib(p.estimated_total_mem_bytes)
        << " / " << fmt_gib(p.total_ram_bytes) << " RAM\n"
        << "Fit Verdict        : " << fit_level_to_string(p.fit) << "\n";
    if (!p.compatibility_notes.empty()) {
        oss << "Notes:\n";
        for (const auto& n : p.compatibility_notes) oss << "  - " << n << "\n";
    }
    if (!p.warnings.empty()) {
        oss << "Warnings:\n";
        for (const auto& w : p.warnings) oss << "  ! " << w << "\n";
    }
    return oss.str();
}

JsonValue launch_plan_to_json(const LaunchPlan& p) {
    JsonObject o;
    o["model_input"] = p.model_input;
    o["resolved_path_or_spec"] = p.resolved_path_or_spec;
    o["model_format"] = p.model_format;
    o["architecture"] = p.architecture;
    o["tier"] = p.tier;
    o["provider"] = p.provider;
    o["is_local"] = p.is_local;
    o["is_moe"] = p.is_moe;
    o["needs_download"] = p.needs_download;
    o["weight_bytes"] = static_cast<int64_t>(p.weight_bytes);
    o["estimated_active_ram_bytes"] = static_cast<int64_t>(p.estimated_active_ram_bytes);
    o["estimated_kv_bytes"] = static_cast<int64_t>(p.estimated_kv_bytes);
    o["estimated_moe_cache_bytes"] = static_cast<int64_t>(p.estimated_moe_cache_bytes);
    o["estimated_total_mem_bytes"] = static_cast<int64_t>(p.estimated_total_mem_bytes);
    o["available_ram_bytes"] = static_cast<int64_t>(p.available_ram_bytes);
    o["total_ram_bytes"] = static_cast<int64_t>(p.total_ram_bytes);
    o["free_disk_bytes"] = static_cast<int64_t>(p.free_disk_bytes);
    o["context_size"] = static_cast<int64_t>(p.context_size);
    o["n_parallel"] = static_cast<int64_t>(p.n_parallel);
    o["cache_type_k"] = p.cache_type_k;
    o["cache_type_v"] = p.cache_type_v;
    o["moe_quant"] = p.moe_quant;
    o["dense_quant"] = p.dense_quant;
    o["imatrix_path"] = p.imatrix_path;
    o["sensitivity_profile"] = p.sensitivity_profile;
    o["moe_target_bpw"] = static_cast<double>(p.moe_target_bpw);
    o["vision_mode"] = p.vision_mode;
    o["split_mode"] = p.split_mode;
    o["layer_split_spec"] = p.layer_split_spec;
    o["cpu_moe"] = p.cpu_moe;
    o["moe_cache_aware"] = p.moe_cache_aware;
    o["moe_cache_bias"] = static_cast<double>(p.moe_cache_bias);
    o["moe_adapt_mid"] = p.moe_adapt_mid;
    o["io_uring_available"] = p.io_uring_available;
    o["kv_streaming"] = p.kv_streaming;
    o["kv_resident_layers"] = static_cast<int64_t>(p.kv_resident_layers);
    o["kv_grow"] = p.kv_grow;
    o["kv_grow_init"] = static_cast<int64_t>(p.kv_grow_init);
    o["kv_hadamard"] = static_cast<int64_t>(p.kv_hadamard);
    o["estimated_kv_vram_bytes"] = static_cast<int64_t>(p.estimated_kv_vram_bytes);
    o["estimated_kv_host_bytes"] = static_cast<int64_t>(p.estimated_kv_host_bytes);
    o["estimated_kv_stage_bytes"] = static_cast<int64_t>(p.estimated_kv_stage_bytes);
    o["kv_virtual_mode"] = p.kv_virtual_mode;
    o["kv_virtual_active"] = p.kv_virtual_active;
    o["estimated_vkv_resident_bytes"] = static_cast<int64_t>(p.estimated_vkv_resident_bytes);
    o["estimated_vkv_nvme_bytes"] = static_cast<int64_t>(p.estimated_vkv_nvme_bytes);
    o["fit"] = fit_level_to_string(p.fit);
    JsonArray notes;
    for (const auto& n : p.compatibility_notes) notes.emplace_back(n);
    o["compatibility_notes"] = std::move(notes);
    JsonArray warns;
    for (const auto& w : p.warnings) warns.emplace_back(w);
    o["warnings"] = std::move(warns);
    return JsonValue(std::move(o));
}

} // namespace phollama
