#pragma once

#include "phollama/model_convert_profile.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

std::string convert_ascii_lower(std::string_view s);

int64_t convert_hparam_int(const JsonValue* cfg,
                           const JsonValue* tcfg,
                           std::initializer_list<const char*> keys,
                           int64_t def = 0);

double convert_hparam_double(const JsonValue* cfg,
                             const JsonValue* tcfg,
                             std::initializer_list<const char*> keys,
                             double def = 0.0);

bool convert_hparam_bool(const JsonValue* cfg,
                         const JsonValue* tcfg,
                         std::initializer_list<const char*> keys,
                         bool def = false);

std::vector<uint32_t> convert_hparam_u32_array(const JsonValue* cfg,
                                               const JsonValue* tcfg,
                                               const char* key);

const ModelConvertProfile& get_deepseek41_convert_profile();
const ModelConvertProfile& get_qwen4exp_convert_profile();
const ModelConvertProfile& get_qwen35_convert_profile(bool is_moe);
const ModelConvertProfile& get_qwen3moe_convert_profile();
const ModelConvertProfile& get_qwen_legacy_convert_profile();
const ModelConvertProfile& get_gemma4_convert_profile();
const ModelConvertProfile& get_gemma23_convert_profile();
const ModelConvertProfile& get_nemochonk_convert_profile();
const ModelConvertProfile& get_nemotron_h_convert_profile(bool is_moe);
const ModelConvertProfile& get_muse_glimmer_convert_profile();
const ModelConvertProfile& get_qwen3next_convert_profile();
const ModelConvertProfile& get_hunyuan_moe_convert_profile();
const ModelConvertProfile& get_inkling2_convert_profile();
const ModelConvertProfile& get_bailingmoe_convert_profile(bool v3);

} // namespace phollama
