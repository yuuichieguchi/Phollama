#include "phollama/catalog.hpp"
#include "phollama/engine.hpp"
#include "phollama/safetensors_gguf.hpp"
#include "phollama/storage_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <thread>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace phollama {
namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

double bytes_to_gib(uint64_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

std::string fmt_gib(double gib) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(1) << gib << " GiB";
  return oss.str();
}

#if defined(__APPLE__)
std::string sysctl_string(const char* name) {
  size_t size = 0;
  if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) {
    return "";
  }
  std::string out(size, '\0');
  if (sysctlbyname(name, out.data(), &size, nullptr, 0) != 0) {
    return "";
  }
  while (!out.empty() && out.back() == '\0') out.pop_back();
  return out;
}

uint64_t sysctl_u64(const char* name) {
  uint64_t val = 0;
  size_t size = sizeof(val);
  if (sysctlbyname(name, &val, &size, nullptr, 0) != 0) {
    return 0;
  }
  return val;
}
#endif

}  // namespace

std::string default_models_dir() {
  if (const char* env_dir = std::getenv("PHOLLAMA_MODELS_DIR")) {
    if (*env_dir != '\0') return std::string(env_dir);
  }
  if (const char* env_dir = std::getenv("PHOLLAMA_MODELS")) {
    if (*env_dir != '\0') return std::string(env_dir);
  }
  {
    const AppStorageConfig cfg = load_app_storage_config();
    if (!cfg.models_dir.empty()) return cfg.models_dir;
  }
#if defined(_WIN32)
  const char* home = std::getenv("USERPROFILE");
#else
  const char* home = std::getenv("HOME");
#endif
  if (home && *home != '\0') {
    return (std::filesystem::path(home) / ".phollama" / "models").string();
  }
  return ".phollama/models";
}

HardwareProfile detect_hardware(const std::string& models_dir) {
  HardwareProfile hw;
  hw.cpu_cores = std::max(1u, std::thread::hardware_concurrency());
  hw.models_dir = models_dir.empty() ? default_models_dir() : models_dir;

#if defined(__aarch64__) || defined(_M_ARM64)
  hw.arch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
  hw.arch = "x86_64";
#else
  hw.arch = "unknown";
#endif

#if defined(__APPLE__)
  hw.os_name = "macOS";
  hw.cpu_brand = sysctl_string("machdep.cpu.brand_string");
  if (hw.cpu_brand.empty()) {
    hw.cpu_brand = (hw.arch == "arm64") ? "Apple Silicon" : "Apple x86_64";
  }
  hw.total_ram_bytes = sysctl_u64("hw.memsize");

  vm_size_t page_size = 4096;
  host_page_size(mach_host_self(), &page_size);
  vm_statistics64_data_t vm_stat{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                        reinterpret_cast<host_info64_t>(&vm_stat),
                        &count) == KERN_SUCCESS) {
    const uint64_t avail_pages = static_cast<uint64_t>(vm_stat.free_count) +
                                 static_cast<uint64_t>(vm_stat.inactive_count) +
                                 static_cast<uint64_t>(vm_stat.purgeable_count);
    hw.available_ram_bytes = avail_pages * static_cast<uint64_t>(page_size);
  } else {
    hw.available_ram_bytes = hw.total_ram_bytes / 2;
  }

  hw.has_metal = true;
  if (hw.arch == "arm64") {
    hw.is_unified_memory = true;
    hw.gpu_name = hw.cpu_brand + " (Metal Unified)";
    // macOS allocates roughly 75% of unified memory as recommended working set.
    hw.gpu_vram_bytes = (hw.total_ram_bytes * 3) / 4;
  } else {
    hw.gpu_name = "Apple Metal GPU";
    hw.gpu_vram_bytes = hw.total_ram_bytes / 2;
  }
#elif defined(__linux__)
  hw.os_name = "Linux";
  struct sysinfo info {};
  if (sysinfo(&info) == 0) {
    hw.total_ram_bytes =
        static_cast<uint64_t>(info.totalram) * static_cast<uint64_t>(info.mem_unit);
    hw.available_ram_bytes =
        static_cast<uint64_t>(info.freeram + info.bufferram) *
        static_cast<uint64_t>(info.mem_unit);
  }
  // Parse /proc/meminfo for MemAvailable and /proc/cpuinfo for model name.
  {
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
      if (line.rfind("MemAvailable:", 0) == 0) {
        std::istringstream iss(line.substr(13));
        uint64_t kb = 0;
        if (iss >> kb) hw.available_ram_bytes = kb * 1024ULL;
        break;
      }
    }
  }
  {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
      if (line.rfind("model name", 0) == 0) {
        auto pos = line.find(':');
        if (pos != std::string::npos) {
          std::string val = line.substr(pos + 1);
          while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
            val.erase(val.begin());
          }
          hw.cpu_brand = val;
          break;
        }
      }
    }
  }
  if (hw.cpu_brand.empty()) hw.cpu_brand = "Linux CPU (" + hw.arch + ")";
  if (std::filesystem::exists("/dev/nvidia0")) {
    hw.has_cuda = true;
    hw.gpu_name = "NVIDIA CUDA GPU";
  }
  if (std::filesystem::exists("/dev/kfd")) {
    hw.has_hip = true;
    if (hw.gpu_name.empty()) hw.gpu_name = "AMD ROCm/HIP GPU";
  }
  // Probe Intel GPU vendor (0x8086) under DRM sysfs for Arc / SYCL.
  {
    std::error_code dec;
    for (const auto& entry : std::filesystem::directory_iterator("/sys/class/drm", dec)) {
      if (dec) break;
      std::string bn = entry.path().filename().string();
      if (bn.rfind("card", 0) != 0 || bn.find('-') != std::string::npos) continue;
      std::ifstream vf(entry.path() / "device" / "vendor");
      std::string vid;
      if (vf >> vid && to_lower_ascii(vid) == "0x8086") {
        hw.has_sycl = true;
        if (hw.gpu_name.empty()) hw.gpu_name = "Intel Arc/Xe GPU (SYCL)";
        break;
      }
    }
  }
  if (std::filesystem::exists("/dev/dri/renderD128")) {
    hw.has_vulkan = true;
    if (hw.gpu_name.empty()) hw.gpu_name = "Vulkan/DRM GPU";
  }
  std::string cpu_low = to_lower_ascii(hw.cpu_brand);
  if (cpu_low.find("ryzen ai max") != std::string::npos ||
      cpu_low.find("strix halo") != std::string::npos) {
    hw.is_apu_uma = true;
    hw.is_unified_memory = true;
    hw.gpu_vram_bytes = (hw.total_ram_bytes * 3) / 4;
  }
#elif defined(_WIN32)
  hw.os_name = "Windows";
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) {
    hw.total_ram_bytes = static_cast<uint64_t>(st.ullTotalPhys);
    hw.available_ram_bytes = static_cast<uint64_t>(st.ullAvailPhys);
  }
  hw.cpu_brand = "Windows CPU (" + hw.arch + ")";
#else
  hw.os_name = "Unknown";
  hw.cpu_brand = "Generic CPU";
#endif

#if !defined(__APPLE__)
#if defined(__linux__)
  const bool should_probe_discrete_gpu =
      !hw.is_unified_memory && (hw.has_cuda || hw.has_hip || hw.has_sycl || hw.has_vulkan);
#else
  const bool should_probe_discrete_gpu = !hw.is_unified_memory;
#endif
  if (should_probe_discrete_gpu) {
    const DiscreteGpuMemoryInfo gpu_mem = query_discrete_gpu_memory();
    if (gpu_mem.has_discrete_gpu) {
      hw.gpu_vram_bytes = gpu_mem.total_vram_bytes;
      if (!gpu_mem.primary_device_name.empty() &&
          (hw.gpu_name.empty() || hw.gpu_name == "NVIDIA CUDA GPU" ||
           hw.gpu_name == "AMD ROCm/HIP GPU" || hw.gpu_name == "Vulkan/DRM GPU")) {
        hw.gpu_name = gpu_mem.primary_device_name;
      }
      const std::string bname = to_lower_ascii(gpu_mem.primary_backend_name);
      if (bname.rfind("cuda", 0) == 0) {
        hw.has_cuda = true;
      } else if (bname.rfind("rocm", 0) == 0 || bname.rfind("hip", 0) == 0) {
        hw.has_hip = true;
      } else if (bname.rfind("vulkan", 0) == 0) {
        hw.has_vulkan = true;
      } else if (bname.rfind("sycl", 0) == 0) {
        hw.has_sycl = true;
      }
    }
  }
#endif

  std::error_code ec;
  std::filesystem::path probe_path = hw.models_dir;
  while (!probe_path.empty() && !std::filesystem::exists(probe_path, ec)) {
    auto parent = probe_path.parent_path();
    if (parent == probe_path) break;
    probe_path = parent;
  }
  if (probe_path.empty()) probe_path = std::filesystem::current_path(ec);
  auto sp = std::filesystem::space(probe_path, ec);
  if (!ec) {
    hw.free_disk_bytes = static_cast<uint64_t>(sp.available);
  }

  return hw;
}

const std::vector<CatalogEntry>& curated_catalog() {
  static const std::vector<CatalogEntry> kCatalog = {
      {
          "qwen2.5-coder:0.5b",
          {"qwen-coder-0.5b", "coder-0.5b", "qwen0.5b"},
          "hf:Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF:Q4_K_M",
          "Qwen2.5-Coder 0.5B Instruct",
          "Qwen2.5-Coder",
          "Fast",
          0.4,
          1.5,
          2.0,
          false,
          false,
          "Ultra-fast code autocomplete & CI smoke-test model (227 tok/s CPU).",
      },
      {
          "qwen2.5-coder:1.5b",
          {"qwen-coder-1.5b", "coder-1.5b", "qwen1.5b"},
          "hf:Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M",
          "Qwen2.5-Coder 1.5B Instruct",
          "Qwen2.5-Coder",
          "Coding",
          1.1,
          2.5,
          4.0,
          false,
          false,
          "Snappy local coding assistant with N-gram speculative acceleration.",
      },
      {
          "qwen3.5:4b",
          {"qwen35-4b", "qwen4b"},
          "hf:unsloth/Qwen3.5-4B-GGUF:Q4_K_M",
          "Qwen 3.5 4B",
          "Qwen3.5",
          "General",
          2.8,
          5.0,
          8.0,
          false,
          false,
          "Balanced 4B everyday model for 8-16 GiB laptops.",
      },
      {
          "qwen2.5-coder:7b",
          {"qwen-coder-7b", "coder-7b"},
          "hf:Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M",
          "Qwen2.5-Coder 7B Instruct",
          "Qwen2.5-Coder",
          "Coding",
          4.7,
          8.0,
          12.0,
          false,
          false,
          "Strong single-file and multi-file coding model for 16 GiB machines.",
      },
      {
          "deepseek-r1:8b",
          {"r1:8b", "deepseek-r1-8b"},
          "hf:unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF:Q4_K_M",
          "DeepSeek-R1 Distill 8B",
          "DeepSeek-R1",
          "Reasoning",
          4.9,
          8.0,
          16.0,
          false,
          false,
          "Compact chain-of-thought reasoning with <think> blocks.",
      },
      {
          "gemma4:12b",
          {"gemma3:12b", "gemma-12b", "gemma12b"},
          "hf:google/gemma-3-12b-it-qat-q4_0-gguf:q4_0",
          "Gemma 12B Instruct",
          "Gemma",
          "General",
          7.3,
          12.0,
          16.0,
          false,
          false,
          "High-quality multilingual writing & reasoning for 16-24 GiB RAM.",
      },
      {
          "qwen4:35b-a3b",
          {"qwen3.5:35b-a3b", "qwen3.5:35b", "qwen35b", "qwen4-35b"},
          "hf:unsloth/Qwen3.5-35B-A3B-GGUF:Q4_K_M",
          "Qwen 3.5 35B-A3B MoE",
          "Qwen3.5-MoE",
          "MoE",
          17.3,
          16.0,
          32.0,
          true,
          true,
          "Flagship MoE with disk-streamed experts, MTP speculative decode & disk KV cache.",
      },
      {
          "qwen3-coder:30b-a3b",
          {"qwen3-coder-30b", "coder-30b"},
          "hf:unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M",
          "Qwen3-Coder 30B-A3B MoE",
          "Qwen3-MoE",
          "Coding",
          18.5,
          16.0,
          32.0,
          true,
          false,
          "Agentic coding MoE ideal for Claude Code, Codex, Cursor & OpenCode.",
      },
      {
          "deepseek-r1:32b",
          {"r1:32b", "deepseek-r1-32b"},
          "hf:unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF:Q4_K_M",
          "DeepSeek-R1 Distill 32B",
          "DeepSeek-R1",
          "Reasoning",
          19.8,
          24.0,
          48.0,
          false,
          false,
          "Deep reasoning 32B dense model for 32-64 GiB workstations.",
      },
      {
          "deepseek-v4.1-flash",
          {"deepseek-v4.1", "dsv41", "deepseek-ai/DeepSeek-V4.1-Flash-1214"},
          "hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:safetensors",
          "DeepSeek-V4.1-Flash (Native SafeTensors)",
          "DeepSeek-V4.1",
          "MoE",
          475.3,
          24.0,
          64.0,
          true,
          false,
          "Zero-conversion MXFP4 MoE + Engram SSD-streamed via Direct-I/O (use external SSD via PHOLLAMA_MODELS).",
      },
      {
          "deepseek-v4.1-flash:iq2_xxs",
          {"dsv41:iq2_xxs", "deepseek-v4.1:iq2_xxs"},
          "hf:unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ2_XXS",
          "DeepSeek-V4.1-Flash UD-IQ2_XXS (Split GGUF)",
          "DeepSeek-V4.1",
          "MoE",
          279.8,
          24.0,
          64.0,
          true,
          false,
          "Multi-shard IQ2_XXS GGUF (~280 GiB SSD); auto-tunes --cpu-moe and Metal MoE LRU cache on 32 GB Mac.",
          {{"unsloth", "hf:unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ2_XXS"},
           {"official", "hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:safetensors"}},
      },
      {
          "qwen3.8-flash-next",
          {"qwen38-flash", "qwen3.8-flash"},
          "hf:unsloth/Qwen3.8-Flash-Next-GGUF:Q4_K_M",
          "Qwen3.8-Flash-Next MoE",
          "Qwen3.8-Flash-Next",
          "MoE",
          48.0,
          24.0,
          64.0,
          true,
          true,
          "Large sparse MoE model with tiered RAM/SSD expert offloading.",
          {{"unsloth", "hf:unsloth/Qwen3.8-Flash-Next-GGUF:Q4_K_M"},
           {"official", "hf:Qwen/Qwen3.8-Flash-Next:safetensors"}},
      },
      {
          "qwen3.6:35b-a3b",
          {"qwen36-35b", "qwen3.6-35b-a3b"},
          "hf:unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M",
          "Qwen3.6 35B-A3B MoE",
          "Qwen3.6-MoE",
          "MoE",
          19.5,
          16.0,
          32.0,
          true,
          true,
          "Compact 35B-A3B hybrid MoE suited for 16-32 GiB systems.",
          {{"unsloth", "hf:unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M"},
           {"official", "hf:Qwen/Qwen3.6-35B-A3B:safetensors"}},
      },
      {
          "ornith-1.5:35b-a3b",
          {"ornith-1.5", "ornith35b"},
          "hf:unsloth/Ornith-1.5-35B-A3B-GGUF:Q4_K_M",
          "Ornith-1.5 35B-A3B MoE",
          "Ornith-MoE",
          "MoE",
          19.5,
          16.0,
          32.0,
          true,
          false,
          "35B-A3B MoE variant compatible with qwen35moe runtime.",
          {},
      },
      {
          "mistral-5-nano",
          {"nemochonk-nano", "mistral5-nano", "mistral-5-nano:95b", "nemochonk-nano:95b-a7b", "mistral-5-nano:iq2_xxs", "mistral-5-nano:iq2_xss"},
          "hf:magnitudedev/NemoChonk-Nano-95B-A7B-Preview-GGUF:IQ2_XXS",
          "Mistral 5 Nano 95B-A7B (IQ2_XXS)",
          "NemoChonk",
          "MoE",
          27.7,
          16.0,
          32.0,
          true,
          true,
          "95.2B-A7B hybrid Gated DeltaProduct + Sparse MQA MoE with 1M context; native MXFP8 UE8M0 + Metal MoE LRU cache.",
          {{"magnitudedev", "hf:magnitudedev/NemoChonk-Nano-95B-A7B-Preview-GGUF:IQ2_XXS"},
           {"unsloth", "hf:unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS"},
           {"official", "hf:mistralai/NemoChonk-Nano-95B-A7B-Preview:safetensors"}},
      },
      {
          "hy4-flash",
          {"tencent-hy4-flash", "hunyuan4-flash"},
          "hf:unsloth/Tencent-Hy4-Flash-GGUF:Q4_K_M",
          "Tencent Hy4-Flash MoE",
          "HunYuan-MoE",
          "MoE",
          36.0,
          24.0,
          48.0,
          true,
          false,
          "High-throughput HunYuan MoE family with shared expert support.",
          {},
      },
      {
          "inkling-2-mini",
          {"inkling2-mini", "inkling2"},
          "hf:unsloth/Inkling-2-Mini-GGUF:Q4_K_M",
          "Inkling-2-Mini MoE",
          "Inkling2",
          "MoE",
          16.0,
          12.0,
          24.0,
          true,
          false,
          "Compact reasoning MoE family supported via inkling2 profile.",
          {},
      },
      {
          "ling-3.2-air",
          {"ling32-air", "bailing-3.2-air"},
          "hf:unsloth/Ling-3.2-Air-GGUF:Q4_K_M",
          "Ling-3.2-Air MoE",
          "BailingMoe3",
          "MoE",
          28.0,
          16.0,
          32.0,
          true,
          false,
          "BailingMoe v3 architecture with shared expert routing.",
          {},
      },
  };
  return kCatalog;
}

std::string resolve_model_alias(std::string_view input) {
  return resolve_model_alias_for_provider(input, "auto");
}

std::string resolve_model_alias_for_provider(std::string_view input, std::string_view provider) {
  if (input.empty()) return "";
  const std::string lower = to_lower_ascii(input);
  const std::string prov_low = to_lower_ascii(provider);
  for (const auto& entry : curated_catalog()) {
    bool matched = (to_lower_ascii(entry.alias) == lower);
    if (!matched) {
      for (const auto& alt : entry.aliases) {
        if (to_lower_ascii(alt) == lower) { matched = true; break; }
      }
    }
    if (!matched) continue;
    if (!prov_low.empty() && prov_low != "auto") {
      for (const auto& [pname, pspec] : entry.provider_specs) {
        if (to_lower_ascii(pname) == prov_low) return pspec;
      }
    }
    return entry.repo_spec;
  }
  return std::string(input);
}

FitLevel evaluate_fit(const CatalogEntry& entry, const HardwareProfile& hw) {
  const double total_gib = bytes_to_gib(hw.total_ram_bytes);
  if (total_gib <= 0.1) {
    return FitLevel::Tight;
  }
  if (total_gib >= entry.recommended_ram_gib) {
    return FitLevel::Optimal;
  }
  if (total_gib >= entry.min_ram_gib) {
    return FitLevel::Tight;
  }
  return FitLevel::TooLarge;
}

std::vector<ModelRecommendation> recommend_models(const HardwareProfile& hw) {
  std::vector<ModelRecommendation> out;
  const auto& cat = curated_catalog();
  out.reserve(cat.size());

  const double total_gib = bytes_to_gib(hw.total_ram_bytes);

  for (const auto& entry : cat) {
    ModelRecommendation rec;
    rec.entry = entry;
    rec.fit = evaluate_fit(entry, hw);

    const bool is_ultra_ssd_moe = (entry.is_moe && entry.disk_gib > 64.0);
    if (rec.fit == FitLevel::Optimal) {
      rec.reason = "Fits comfortably in " + fmt_gib(total_gib) + " RAM";
    } else if (rec.fit == FitLevel::Tight) {
      if (is_ultra_ssd_moe) {
        rec.reason = "Streams via SSD Direct-I/O + GPU MoE cache (needs >=" +
                     std::to_string(static_cast<int>(entry.disk_gib)) + " GiB SSD)";
      } else {
        rec.reason = entry.is_moe
                         ? "Runs with Phollama MoE SSD streaming (--moe-cache-mib)"
                         : "Tight fit; close heavy apps or use smaller context";
      }
    } else {
      rec.reason = "Requires at least " + fmt_gib(entry.min_ram_gib) + " RAM";
    }

    std::ostringstream flags;
    if (is_ultra_ssd_moe) {
      const size_t total_ram_mib = static_cast<size_t>(hw.total_ram_bytes / (1024ULL * 1024ULL));
      const size_t auto_cache_mib = std::clamp<size_t>((total_ram_mib * 5u) / 16u, 2048u, 10240u);
      flags << "--cpu-moe --moe-cache-mib " << auto_cache_mib
            << " --moe-cache-aware --lazy-mode on --batch-size 256";
      if (entry.alias == "deepseek-v4.1-flash" && total_gib <= 40.0) {
        flags << " --dense-quant q4_k";
      }
    } else if (entry.is_moe) {
      if (total_gib >= 30.0) {
        flags << "--moe-cache-mib 4096";
      } else {
        flags << "--moe-cache-mib 2048 --moe-quant q2_k";
      }
      if (entry.supports_mtp) {
        flags << " --fast";
      }
    } else {
      flags << "--ctx 8192";
    }
    rec.suggested_flags = flags.str();
    out.push_back(std::move(rec));
  }
  return out;
}

std::vector<LocalModelInfo> discover_local_models(const std::string& models_dir) {
  std::vector<LocalModelInfo> out;
  if (models_dir.empty()) return out;

  std::error_code ec;
  if (!std::filesystem::exists(models_dir, ec)) return out;

  auto is_hf_st_dir = [&](const std::filesystem::path& dir) -> bool {
    std::error_code dec;
    const bool has_cfg = std::filesystem::exists(dir / "config.json", dec);
    const bool has_params = !has_cfg && std::filesystem::exists(dir / "params.json", dec);
    if (!has_cfg && !has_params) return false;
    for (auto dit = std::filesystem::directory_iterator(
             dir, std::filesystem::directory_options::skip_permission_denied, dec);
         !dec && dit != std::filesystem::directory_iterator();
         dit.increment(dec)) {
      if (dit->is_regular_file(dec) &&
          to_lower_ascii(dit->path().extension().string()) == ".safetensors") {
        return true;
      }
    }
    return false;
  };

  auto parse_split_gguf = [&](const std::filesystem::path& p,
                              std::string& key_out,
                              uint32_t& idx_out,
                              uint32_t& tot_out) -> bool {
    std::string s = p.filename().string();
    if (to_lower_ascii(p.extension().string()) != ".gguf" || s.size() < 20) return false;
    std::string stem = s.substr(0, s.size() - 5);
    if (stem.size() < 15 || stem.compare(stem.size() - 9, 4, "-of-") != 0) return false;
    if (stem[stem.size() - 15] != '-') return false;
    auto is_5 = [](const std::string& v) {
      if (v.size() != 5) return false;
      for (char c : v) if (c < '0' || c > '9') return false;
      return true;
    };
    std::string s_idx = stem.substr(stem.size() - 14, 5);
    std::string s_tot = stem.substr(stem.size() - 5, 5);
    if (!is_5(s_idx) || !is_5(s_tot)) return false;
    idx_out = static_cast<uint32_t>(std::stoul(s_idx));
    tot_out = static_cast<uint32_t>(std::stoul(s_tot));
    if (tot_out <= 1) return false;
    key_out = (p.parent_path() / (stem.substr(0, stem.size() - 15) + "-of-" + s_tot)).string();
    return true;
  };

  struct SplitGroup {
    std::string primary_path;
    uint32_t best_idx = std::numeric_limits<uint32_t>::max();
    uint32_t expected_total = 0;
    uint64_t total_bytes = 0;
  };
  std::map<std::string, SplitGroup> split_groups;

  auto is_auxiliary_model_path = [&](const std::string& p) -> bool {
    try {
      const ModelMetadata meta = probe_model_metadata(p);
      return meta.architecture == "dflash" || meta.architecture == "clip";
    } catch (...) {
      return false;
    }
  };

  const bool is_ollama_root =
      std::filesystem::is_directory(std::filesystem::path(models_dir) / "manifests", ec) &&
      std::filesystem::is_directory(std::filesystem::path(models_dir) / "blobs", ec);
  ec.clear();

  for (auto it = std::filesystem::recursive_directory_iterator(
           models_dir, std::filesystem::directory_options::skip_permission_denied, ec);
       !ec && it != std::filesystem::recursive_directory_iterator();
       it.increment(ec)) {
    if (it->is_directory(ec)) {
      const std::string fname = it->path().filename().string();
      if (!fname.empty() && fname[0] == '.') {
        it.disable_recursion_pending();
        continue;
      }
      if (it.depth() == 0 && is_ollama_root &&
          (fname == "blobs" || fname == "manifests" || fname == "manifests-v2" || fname == "metadata")) {
        it.disable_recursion_pending();
        continue;
      }
      if (is_hf_st_dir(it->path())) {
        if (is_auxiliary_model_path(it->path().string())) {
          it.disable_recursion_pending();
          continue;
        }
        uint64_t sum_bytes = 0;
        std::error_code dec;
        for (auto dit = std::filesystem::directory_iterator(
                 it->path(), std::filesystem::directory_options::skip_permission_denied, dec);
             !dec && dit != std::filesystem::directory_iterator();
             dit.increment(dec)) {
          if (dit->is_regular_file(dec) &&
              to_lower_ascii(dit->path().extension().string()) == ".safetensors") {
            sum_bytes += dit->file_size(dec);
          }
        }
        LocalModelInfo info;
        info.name = it->path().filename().string();
        info.path = it->path().string();
        info.size_bytes = sum_bytes;
        info.format = "safetensors";
        out.push_back(std::move(info));
        it.disable_recursion_pending();
      }
      continue;
    }
    if (!it->is_regular_file(ec)) continue;
    const auto ext = to_lower_ascii(it->path().extension().string());
    if (ext == ".gguf" || ext == ".phuf") {
      std::string gkey;
      uint32_t gidx = 0, gtot = 0;
      if (ext == ".gguf" && parse_split_gguf(it->path(), gkey, gidx, gtot)) {
        auto& grp = split_groups[gkey];
        grp.expected_total = gtot;
        grp.total_bytes += it->file_size(ec);
        if (gidx < grp.best_idx) {
          grp.best_idx = gidx;
          grp.primary_path = it->path().string();
        }
        continue;
      }
      if (is_auxiliary_model_path(it->path().string())) {
        continue;
      }
      LocalModelInfo info;
      info.name = it->path().filename().string();
      info.path = it->path().string();
      info.size_bytes = it->file_size(ec);
      info.format = ext.substr(1);
      out.push_back(std::move(info));
    }
  }

  for (auto& [gkey, grp] : split_groups) {
    (void)gkey;
    if (grp.primary_path.empty()) continue;
    if (is_auxiliary_model_path(grp.primary_path)) continue;
    LocalModelInfo info;
    info.name = std::filesystem::path(grp.primary_path).filename().string();
    info.path = std::move(grp.primary_path);
    info.size_bytes = grp.total_bytes;
    info.format = "gguf";
    out.push_back(std::move(info));
  }

  std::sort(out.begin(), out.end(),
            [](const LocalModelInfo& a, const LocalModelInfo& b) {
              return a.size_bytes > b.size_bytes;
            });
  return out;
}

std::string fit_level_to_string(FitLevel fit) {
  switch (fit) {
    case FitLevel::Optimal: return "Optimal";
    case FitLevel::Tight: return "Tight";
    case FitLevel::TooLarge: return "TooLarge";
  }
  return "Unknown";
}

std::string format_doctor_report(
    const HardwareProfile& hw,
    const std::vector<ModelRecommendation>& recs,
    const std::vector<LocalModelInfo>& local_models,
    bool json_output) {
  std::ostringstream oss;

  if (json_output) {
    oss << "{\n";
    oss << "  \"hardware\": {\n";
    oss << "    \"os\": \"" << json_escape(hw.os_name) << "\",\n";
    oss << "    \"arch\": \"" << json_escape(hw.arch) << "\",\n";
    oss << "    \"cpu_brand\": \"" << json_escape(hw.cpu_brand) << "\",\n";
    oss << "    \"cpu_cores\": " << hw.cpu_cores << ",\n";
    oss << "    \"total_ram_bytes\": " << hw.total_ram_bytes << ",\n";
    oss << "    \"available_ram_bytes\": " << hw.available_ram_bytes << ",\n";
    oss << "    \"has_metal\": " << (hw.has_metal ? "true" : "false") << ",\n";
    oss << "    \"has_cuda\": " << (hw.has_cuda ? "true" : "false") << ",\n";
    oss << "    \"has_vulkan\": " << (hw.has_vulkan ? "true" : "false") << ",\n";
    oss << "    \"is_unified_memory\": " << (hw.is_unified_memory ? "true" : "false") << ",\n";
    oss << "    \"gpu_name\": \"" << json_escape(hw.gpu_name) << "\",\n";
    oss << "    \"gpu_vram_bytes\": " << hw.gpu_vram_bytes << ",\n";
    oss << "    \"free_disk_bytes\": " << hw.free_disk_bytes << ",\n";
    oss << "    \"models_dir\": \"" << json_escape(hw.models_dir) << "\"\n";
    oss << "  },\n";
    oss << "  \"local_models\": [\n";
    for (size_t i = 0; i < local_models.size(); ++i) {
      const auto& m = local_models[i];
      oss << "    {\"name\": \"" << json_escape(m.name)
          << "\", \"path\": \"" << json_escape(m.path)
          << "\", \"format\": \"" << json_escape(m.format)
          << "\", \"size_bytes\": " << m.size_bytes << "}"
          << (i + 1 < local_models.size() ? "," : "") << "\n";
    }
    oss << "  ],\n";
    oss << "  \"recommendations\": [\n";
    for (size_t i = 0; i < recs.size(); ++i) {
      const auto& r = recs[i];
      oss << "    {\"alias\": \"" << json_escape(r.entry.alias)
          << "\", \"display_name\": \"" << json_escape(r.entry.display_name)
          << "\", \"repo_spec\": \"" << json_escape(r.entry.repo_spec)
          << "\", \"category\": \"" << json_escape(r.entry.category)
          << "\", \"disk_gib\": " << std::fixed << std::setprecision(1) << r.entry.disk_gib
          << ", \"fit\": \"" << fit_level_to_string(r.fit)
          << "\", \"reason\": \"" << json_escape(r.reason)
          << "\", \"description\": \"" << json_escape(r.entry.notes)
          << "\", \"suggested_flags\": \"" << json_escape(r.suggested_flags) << "\"}"
          << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
  }

  oss << "Phollama Doctor — Hardware & Model Readiness\n";
  oss << "============================================\n";
  oss << "OS / Arch     : " << hw.os_name << " (" << hw.arch << ")\n";
  oss << "CPU           : " << hw.cpu_brand << " (" << hw.cpu_cores << " cores)\n";
  oss << "Memory        : " << fmt_gib(bytes_to_gib(hw.total_ram_bytes))
      << " total / " << fmt_gib(bytes_to_gib(hw.available_ram_bytes)) << " available";
  if (hw.is_unified_memory) oss << " (Unified)";
  oss << "\n";
  oss << "Accelerator   : "
      << (hw.gpu_name.empty() ? "CPU only" : hw.gpu_name);
  if (hw.gpu_vram_bytes > 0) {
    oss << " (~" << fmt_gib(bytes_to_gib(hw.gpu_vram_bytes)) << " working set)";
  }
  oss << "\n";
  oss << "Models Dir    : " << hw.models_dir
      << " (" << fmt_gib(bytes_to_gib(hw.free_disk_bytes)) << " free)\n\n";

  oss << "Local Models (" << local_models.size() << " found):\n";
  if (local_models.empty()) {
    oss << "  (none yet — run `Phollama pull qwen4:35b-a3b` or `Phollama pull qwen2.5-coder:1.5b`)\n";
  } else {
    const size_t limit = std::min<size_t>(local_models.size(), 10);
    for (size_t i = 0; i < limit; ++i) {
      const auto& m = local_models[i];
      oss << "  - " << m.name << " [" << m.format << ", "
          << fmt_gib(bytes_to_gib(m.size_bytes)) << "]\n";
    }
    if (local_models.size() > limit) {
      oss << "  ... and " << (local_models.size() - limit) << " more\n";
    }
  }

  oss << "\nRecommended Curated Models:\n";
  oss << "  " << std::left << std::setw(29) << "ALIAS"
      << std::setw(11) << "CATEGORY"
      << std::setw(10) << "DISK"
      << std::setw(10) << "FIT"
      << "SUGGESTED COMMAND / FLAGS\n";
  oss << "  " << std::string(85, '-') << "\n";

  for (const auto& r : recs) {
    std::ostringstream disk;
    disk << std::fixed << std::setprecision(1) << r.entry.disk_gib << " GiB";
    oss << "  " << std::left << std::setw(29) << r.entry.alias
        << std::setw(11) << r.entry.category
        << std::setw(10) << disk.str()
        << std::setw(10) << fit_level_to_string(r.fit)
        << r.suggested_flags << "\n";
  }

  oss << "\nNext Steps:\n";
  oss << "  1. Pull a model   : Phollama pull qwen4:35b-a3b\n";
  oss << "  2. Launch server  : Phollama serve --port 11435\n";
  oss << "  3. Open Web UI    : http://127.0.0.1:11435/\n";
  oss << "  4. Connect agents : Phollama connect\n";
  return oss.str();
}

int run_doctor_cli(int argc, char** argv) {
  bool json_output = false;
  std::string models_dir;

  for (int i = 0; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "--json") {
      json_output = true;
    } else if (arg == "--models-dir" && i + 1 < argc) {
      models_dir = argv[++i];
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: Phollama doctor [--json] [--models-dir <dir>]\n\n"
                << "Inspect local hardware (CPU, RAM, Metal/CUDA/Vulkan, disk),\n"
                << "discover local models, and rank curated models by fit.\n";
      return 0;
    }
  }

  const HardwareProfile hw = detect_hardware(models_dir);
  const auto recs = recommend_models(hw);
  const auto local_models = discover_local_models(hw.models_dir);
  std::cout << format_doctor_report(hw, recs, local_models, json_output);
  return 0;
}

}  // namespace phollama
