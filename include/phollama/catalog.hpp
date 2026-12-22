#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

struct HardwareProfile {
  std::string os_name;
  std::string arch;
  std::string cpu_brand;
  uint32_t cpu_cores = 1;
  uint64_t total_ram_bytes = 0;
  uint64_t available_ram_bytes = 0;
  bool has_metal = false;
  bool has_cuda = false;
  bool has_hip = false;
  bool has_sycl = false;
  bool has_vulkan = false;
  bool is_unified_memory = false;
  bool is_apu_uma = false;
  std::string gpu_name;
  uint64_t gpu_vram_bytes = 0;
  uint64_t free_disk_bytes = 0;
  std::string models_dir;
};

enum class FitLevel {
  Optimal,
  Tight,
  TooLarge,
};

struct CatalogEntry {
  std::string alias;
  std::vector<std::string> aliases;
  std::string repo_spec;
  std::string display_name;
  std::string family;
  std::string category;
  double disk_gib = 0.0;
  double min_ram_gib = 0.0;
  double recommended_ram_gib = 0.0;
  bool is_moe = false;
  bool supports_mtp = false;
  std::string notes;
  std::vector<std::pair<std::string, std::string>> provider_specs;
};

struct ModelRecommendation {
  CatalogEntry entry;
  FitLevel fit = FitLevel::TooLarge;
  std::string reason;
  std::string suggested_flags;
};

struct LocalModelInfo {
  std::string name;
  std::string path;
  uint64_t size_bytes = 0;
  std::string format;
};

std::string default_models_dir();
HardwareProfile detect_hardware(const std::string& models_dir = "");
const std::vector<CatalogEntry>& curated_catalog();
std::string resolve_model_alias(std::string_view input);
std::string resolve_model_alias_for_provider(std::string_view input, std::string_view provider);
FitLevel evaluate_fit(const CatalogEntry& entry, const HardwareProfile& hw);
std::vector<ModelRecommendation> recommend_models(const HardwareProfile& hw);
std::vector<LocalModelInfo> discover_local_models(const std::string& models_dir);
std::string fit_level_to_string(FitLevel fit);
std::string format_doctor_report(
    const HardwareProfile& hw,
    const std::vector<ModelRecommendation>& recs,
    const std::vector<LocalModelInfo>& local_models,
    bool json_output = false);
int run_doctor_cli(int argc, char** argv);

}  // namespace phollama
