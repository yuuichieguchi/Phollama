#include "phollama/llama_engine.hpp"
#include "phollama/disk_cache_guard.hpp"
#include "phollama/fusion.hpp"
#include "phollama/model_chat_profile.hpp"
#include "phollama/moe_coactivation.hpp"
#include "phollama/nvme_kv_store.hpp"
#include "phollama/safetensors_gguf.hpp"
#include "phollama/safetensors_vision.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include "posix_compat.hpp"
#include <thread>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

// C++ linkage helper defined in llama-model.cpp (declared in src/llama-ext.h).
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model,
                                                 const llama_token * tokens,
                                                 uint32_t n_tokens,
                                                 float * out);
#endif
#if defined(PHOLLAMA_HAS_MTMD)
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

namespace phollama {

#if defined(PHOLLAMA_HAS_LLAMACPP)

namespace {

std::atomic<bool> g_llama_verbose{false};
std::atomic<bool> g_gpu_backend_unavailable{false};
std::atomic<int> g_quiet_gpu_probe_depth{0};
std::once_flag g_llama_backend_once;

constexpr const char* kMoeExpsRegex = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";

bool is_quiet_log() {
    static const bool q = []() {
        const char* env = std::getenv("PHOLLAMA_QUIET");
        return env != nullptr && env[0] == '1';
    }();
    return q;
}

void phollama_llama_log_cb(enum ggml_log_level level, const char* text, void* /*user_data*/) {
    if (!text) return;
    const bool verbose = g_llama_verbose.load(std::memory_order_relaxed);
    if (!verbose && g_quiet_gpu_probe_depth.load(std::memory_order_relaxed) > 0) {
        return;
    }
    if (!verbose) {
        if (std::strstr(text, "failed to create command queue") != nullptr) {
            g_gpu_backend_unavailable.store(true, std::memory_order_relaxed);
            return;
        }
        if (g_gpu_backend_unavailable.load(std::memory_order_relaxed) &&
            (std::strstr(text, "ggml_backend_metal_device_init_backend") != nullptr ||
             std::strstr(text, "failed to initialize the context: failed to initialize") != nullptr)) {
            return;
        }
    }
    // Never write to stdout (breaks `--stdio` HTTP transport).
    const bool is_disk_alert = (std::strstr(text, "[Disk Cache Alert]") != nullptr);
    if (level == GGML_LOG_LEVEL_ERROR || is_disk_alert || verbose) {
        if (is_log_capture_enabled()) {
            push_engine_log(text);
        } else {
            std::fputs(text, stderr);
        }
    }
}

bool phmc_guard_confirm_create(const char* target_dir,
                               const char* filename,
                               uint64_t estimated_bytes,
                               bool is_auto_tier,
                               uint64_t* out_allowed_bytes,
                               void* /*user_data*/) {
    if (!target_dir || !filename) return false;
    CacheWriteRequest req;
    req.cache_kind = "MoE expert disk cache (.phmc)";
    req.target_dir = target_dir;
    req.target_filename = filename;
    req.estimated_bytes = estimated_bytes;
    req.is_auto_tier_or_fallback = is_auto_tier;
    req.skip_hint = is_auto_tier
        ? "Do not use system drive; fall back to model drive or stream without .phmc cache."
        : "Skip .phmc disk cache and stream experts directly from the model files.";
    const CacheWriteDecision dec = evaluate_disk_cache_write(req);
    if (dec.verdict != CacheWriteVerdict::Allow) {
        return false;
    }
    if (out_allowed_bytes) {
        *out_allowed_bytes = dec.allowed_budget_bytes > 0 ? dec.allowed_budget_bytes : estimated_bytes;
    }
    return true;
}

bool phmc_guard_check_runtime_floor(const char* target_dir,
                                    uint64_t additional_bytes,
                                    uint64_t* out_free_bytes,
                                    uint64_t* out_reserve_bytes,
                                    void* /*user_data*/) {
    if (!target_dir) return false;
    return check_runtime_disk_floor(target_dir, additional_bytes, out_free_bytes, out_reserve_bytes);
}

void phmc_guard_get_limits(const char* target_dir,
                           uint64_t* out_reserve_bytes,
                           uint64_t* out_file_cap_bytes,
                           void* /*user_data*/) {
    const DiskCachePolicy pol = effective_disk_cache_policy();
    if (out_reserve_bytes) {
        *out_reserve_bytes = reserve_bytes_for_path(target_dir ? std::string(target_dir) : std::string(), pol);
    }
    if (out_file_cap_bytes) {
        *out_file_cap_bytes = pol.moe_file_max_bytes;
    }
}

void ensure_llama_backend(bool verbose) {
    if (verbose) {
        g_llama_verbose.store(true, std::memory_order_relaxed);
    }
    std::call_once(g_llama_backend_once, []() {
        llama_log_set(phollama_llama_log_cb, nullptr);
        llama_phmc_disk_guard guard{};
        guard.confirm_create = phmc_guard_confirm_create;
        guard.check_runtime_floor = phmc_guard_check_runtime_floor;
        guard.get_limits = phmc_guard_get_limits;
        guard.user_data = nullptr;
        llama_set_phmc_disk_guard(&guard);
        llama_backend_init();
    });
}

uint32_t detect_optimal_cpu_threads() {
#if defined(__APPLE__)
    int32_t p_cores = 0;
    size_t sz = sizeof(p_cores);
    if (::sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, nullptr, 0) == 0 && p_cores > 0) {
        // Keep threads strictly on Apple Silicon Performance cores and leave 2 P-cores
        // headroom on >=6 P-core chips to eliminate Efficiency-core barrier stalls.
        if (p_cores >= 6) {
            return static_cast<uint32_t>(p_cores - 2);
        }
        return static_cast<uint32_t>(p_cores);
    }
    int32_t phys_cores = 0;
    sz = sizeof(phys_cores);
    if (::sysctlbyname("hw.physicalcpu", &phys_cores, &sz, nullptr, 0) == 0 && phys_cores > 0) {
        return std::max<uint32_t>(1u, std::min<uint32_t>(8u, static_cast<uint32_t>(phys_cores)));
    }
#endif
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    return std::max<uint32_t>(1u, std::min<uint32_t>(8u, hw));
}

std::string ascii_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

ggml_type parse_kv_ggml_type(std::string_view name) {
    std::string s = ascii_lower(name);
    if (s.empty() || s == "f16" || s == "fp16") return GGML_TYPE_F16;
    if (s == "f32" || s == "fp32") return GGML_TYPE_F32;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0" || s == "q8") return GGML_TYPE_Q8_0;
    if (s == "q5_1") return GGML_TYPE_Q5_1;
    if (s == "q5_0") return GGML_TYPE_Q5_0;
    if (s == "q4_1") return GGML_TYPE_Q4_1;
    if (s == "q4_0" || s == "q4" || s == "hq4_0" || s == "q4_0_h") return GGML_TYPE_Q4_0;
    if (s == "iq4_nl") return GGML_TYPE_IQ4_NL;
    if (s == "f8_e4m3" || s == "fp8") return GGML_TYPE_F8_E4M3;
    throw std::runtime_error("Unsupported KV cache type '" + std::string(name) +
                             "' (expected f16, f32, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, hq4_0, iq4_nl, or f8_e4m3)");
}

llama_load_mode parse_llama_load_mode(std::string_view mode_str, bool use_mmap) {
    std::string s = ascii_lower(mode_str);
    if (s.empty() || s == "auto") {
        return use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    }
    if (s == "mmap") return LLAMA_LOAD_MODE_MMAP;
    if (s == "mlock") return LLAMA_LOAD_MODE_MLOCK;
    if (s == "mmap+mlock" || s == "mmap_mlock") return LLAMA_LOAD_MODE_MMAP_MLOCK;
    if (s == "dio" || s == "direct_io" || s == "direct-io") return LLAMA_LOAD_MODE_DIRECT_IO;
    if (s == "none") return LLAMA_LOAD_MODE_NONE;
    throw std::runtime_error("Unsupported load mode '" + std::string(mode_str) +
                             "' (expected auto, mmap, mlock, mmap+mlock, dio, or none)");
}

llama_lazy_mode parse_llama_lazy_mode(std::string_view mode_str) {
    std::string s = ascii_lower(mode_str);
    if (s.empty() || s == "auto") return LLAMA_LAZY_MODE_AUTO;
    if (s == "on" || s == "true" || s == "1") return LLAMA_LAZY_MODE_ON;
    if (s == "off" || s == "false" || s == "0") return LLAMA_LAZY_MODE_OFF;
    throw std::runtime_error("Unsupported lazy mode '" + std::string(mode_str) +
                             "' (expected auto, on, or off)");
}

ggml_backend_buffer_type_t resolve_buffer_type_by_name(const std::string& raw_name) {
    std::string target = ascii_lower(raw_name);
    if (target == "cpu" || target == "host") {
        return ggml_backend_cpu_buffer_type();
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        if (!buft) continue;
        const char* bname = ggml_backend_buft_name(buft);
        const char* dname = ggml_backend_dev_name(dev);
        if ((bname && ascii_lower(bname) == target) ||
            (dname && ascii_lower(dname) == target)) {
            return buft;
        }
    }
    throw std::runtime_error("Unknown backend buffer type in tensor override: '" + raw_name + "'");
}

struct BatchExtGuard {
    llama_batch_ext* batch = nullptr;
    explicit BatchExtGuard(llama_context* ctx) : batch(ctx ? llama_batch_ext_init(ctx) : nullptr) {}
    ~BatchExtGuard() {
        if (batch) llama_batch_ext_free(batch);
    }
    BatchExtGuard(const BatchExtGuard&) = delete;
    BatchExtGuard& operator=(const BatchExtGuard&) = delete;
};

std::string get_meta_str(const llama_model* model, const char* key) {
    char buf[4096];
    int32_t n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    if (n <= 0) return "";
    if (static_cast<size_t>(n) < sizeof(buf)) {
        return std::string(buf, static_cast<size_t>(n));
    }
    std::string big(static_cast<size_t>(n) + 1, '\0');
    int32_t n2 = llama_model_meta_val_str(model, key, big.data(), big.size());
    if (n2 <= 0) return "";
    big.resize(static_cast<size_t>(n2));
    return big;
}

std::string filename_stem(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) return base.substr(0, dot);
    return base;
}

uint64_t get_file_size_bytes(const std::string& path) {
    PhollamaStat st {};
    if (phollama_stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    return static_cast<uint64_t>(st.st_size);
}

size_t utf8_safe_prefix_len(const std::string& s, size_t max_len) {
    const size_t limit = std::min(max_len, s.size());
    if (limit == 0) return 0;
    size_t pos = limit;
    size_t back = 0;
    while (pos > 0 && back < 4) {
        --pos;
        ++back;
        const uint8_t b = static_cast<uint8_t>(s[pos]);
        if ((b & 0xC0) != 0x80) {
            size_t need = 1;
            if (b < 0x80) need = 1;
            else if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            else return pos;
            return (pos + need <= limit) ? limit : pos;
        }
    }
    return pos;
}

size_t longest_common_prefix(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

struct CondSuppressCtx {
    llama_token suppress_id = LLAMA_TOKEN_NULL;
    const bool* active_flag = nullptr;
};

const char* cond_suppress_name(const llama_sampler*) {
    return "phollama_cond_suppress";
}

void cond_suppress_apply(llama_sampler* smpl, llama_token_data_array* cur_p) {
    const auto* ctx = static_cast<const CondSuppressCtx*>(smpl ? smpl->ctx : nullptr);
    if (!ctx || !ctx->active_flag || !(*ctx->active_flag) ||
        ctx->suppress_id == LLAMA_TOKEN_NULL || !cur_p || cur_p->size == 0) {
        return;
    }
    if (!cur_p->sorted &&
        ctx->suppress_id >= 0 &&
        static_cast<size_t>(ctx->suppress_id) < cur_p->size &&
        cur_p->data[ctx->suppress_id].id == ctx->suppress_id) {
        cur_p->data[ctx->suppress_id].logit = -std::numeric_limits<float>::infinity();
        return;
    }
    for (size_t i = 0; i < cur_p->size; ++i) {
        if (cur_p->data[i].id == ctx->suppress_id) {
            cur_p->data[i].logit = -std::numeric_limits<float>::infinity();
        }
    }
}

llama_sampler* cond_suppress_clone(const llama_sampler* smpl);

void cond_suppress_free(llama_sampler* smpl) {
    delete static_cast<CondSuppressCtx*>(smpl ? smpl->ctx : nullptr);
}

llama_sampler_i g_cond_suppress_iface = []() {
    llama_sampler_i iface{};
    iface.name = cond_suppress_name;
    iface.apply = cond_suppress_apply;
    iface.clone = cond_suppress_clone;
    iface.free = cond_suppress_free;
    return iface;
}();

llama_sampler* create_conditional_suppress_sampler(llama_token suppress_id, const bool* active_flag) {
    auto* ctx = new CondSuppressCtx{suppress_id, active_flag};
    return llama_sampler_init(&g_cond_suppress_iface, ctx);
}

llama_sampler* cond_suppress_clone(const llama_sampler* smpl) {
    const auto* ctx = static_cast<const CondSuppressCtx*>(smpl ? smpl->ctx : nullptr);
    if (!ctx) {
        return create_conditional_suppress_sampler(LLAMA_TOKEN_NULL, nullptr);
    }
    return create_conditional_suppress_sampler(ctx->suppress_id, ctx->active_flag);
}

// ---------------------------------------------------------------------------
// F2: entity-grounded constrained decoding sampler (suffix automaton over real file content)
// ---------------------------------------------------------------------------
std::string token_to_piece_str(const llama_vocab* vocab, llama_token tok_id);

struct EntityVocabTables {
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_eog;
};

std::mutex g_entity_vocab_mu;
std::map<const llama_vocab*, std::shared_ptr<const EntityVocabTables>>& entity_vocab_cache() {
    static std::map<const llama_vocab*, std::shared_ptr<const EntityVocabTables>> cache;
    return cache;
}

std::shared_ptr<const EntityVocabTables> entity_vocab_tables(const llama_vocab* vocab) {
    if (!vocab) return nullptr;
    {
        std::lock_guard<std::mutex> lk(g_entity_vocab_mu);
        auto it = entity_vocab_cache().find(vocab);
        if (it != entity_vocab_cache().end()) return it->second;
    }
    auto t = std::make_shared<EntityVocabTables>();
    const int32_t n = std::max<int32_t>(0, llama_vocab_n_tokens(vocab));
    t->pieces.resize(static_cast<size_t>(n));
    t->is_eog.assign(static_cast<size_t>(n), 0);
    for (int32_t i = 0; i < n; ++i) {
        t->pieces[static_cast<size_t>(i)] = token_to_piece_str(vocab, static_cast<llama_token>(i));
        t->is_eog[static_cast<size_t>(i)] = llama_vocab_is_eog(vocab, static_cast<llama_token>(i)) ? 1 : 0;
    }
    std::lock_guard<std::mutex> lk(g_entity_vocab_mu);
    auto& slot = entity_vocab_cache()[vocab];
    if (!slot) slot = std::move(t);
    return slot;
}

void entity_vocab_tables_release(const llama_vocab* vocab) {
    std::lock_guard<std::mutex> lk(g_entity_vocab_mu);
    entity_vocab_cache().erase(vocab);
}

struct EntityGroundingCtx {
    EntityGroundingOptions opts;
    EntityGroundingTracker tracker;
    std::shared_ptr<const EntityVocabTables> tables;
    std::vector<uint8_t> keep;
};

const char* entity_grounding_name(const llama_sampler*) {
    return "phollama_entity_grounding";
}

void entity_grounding_accept(llama_sampler* smpl, llama_token tok) {
    auto* c = static_cast<EntityGroundingCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c || !c->tables || tok < 0 || static_cast<size_t>(tok) >= c->tables->pieces.size()) return;
    c->tracker.accept_piece(c->tables->pieces[static_cast<size_t>(tok)]);
}

void entity_grounding_apply(llama_sampler* smpl, llama_token_data_array* cur_p) {
    auto* c = static_cast<EntityGroundingCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c || !c->tables || !cur_p || cur_p->size == 0 || !c->tracker.is_constraining()) return;
    const auto& pieces = c->tables->pieces;
    const auto& eog = c->tables->is_eog;
    float best_logit = -std::numeric_limits<float>::infinity();
    size_t top_id = 0;
    bool have_top = false;
    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token_data& td = cur_p->data[i];
        if (td.logit > best_logit && td.id >= 0 && static_cast<size_t>(td.id) < pieces.size()) {
            best_logit = td.logit;
            top_id = static_cast<size_t>(td.id);
            have_top = true;
        }
    }
    auto run_filter = [&](bool allow_close) -> size_t {
        bool valid_first[256];
        c->tracker.compute_valid_first_bytes(valid_first, allow_close);
        c->keep.assign(cur_p->size, 0);
        size_t cnt = 0;
        for (size_t i = 0; i < cur_p->size; ++i) {
            const llama_token_data& td = cur_p->data[i];
            if (td.logit == -std::numeric_limits<float>::infinity()) continue;
            if (td.id < 0 || static_cast<size_t>(td.id) >= pieces.size()) continue;
            const size_t id = static_cast<size_t>(td.id);
            const std::string& p = pieces[id];
            if (eog[id] != 0 || p.empty() || !valid_first[static_cast<uint8_t>(p[0])]) continue;
            if (c->tracker.can_accept_piece(p, false, allow_close)) {
                c->keep[i] = 1;
                ++cnt;
            }
        }
        return cnt;
    };
    const bool want_close = !have_top || c->tracker.should_allow_close(pieces[top_id], eog[top_id] != 0);
    size_t survivors = run_filter(want_close);
    if (survivors == 0 && !want_close) {
        survivors = run_filter(true);
    }
    if (survivors == 0) {
        // Invariant: at least one candidate always survives. Abandon the constraint instead of
        // masking everything.
        c->tracker.drop_constraint();
        return;
    }
    bool masked = false;
    for (size_t i = 0; i < cur_p->size; ++i) {
        if (!c->keep[i] && cur_p->data[i].logit != -std::numeric_limits<float>::infinity()) {
            cur_p->data[i].logit = -std::numeric_limits<float>::infinity();
            masked = true;
        }
    }
    if (masked) {
        cur_p->sorted = false;
        c->tracker.note_masked_step();
    }
}

void entity_grounding_reset(llama_sampler* smpl) {
    auto* c = static_cast<EntityGroundingCtx*>(smpl ? smpl->ctx : nullptr);
    if (c) c->tracker = EntityGroundingTracker(c->opts);
}

llama_sampler* entity_grounding_clone(const llama_sampler* smpl);

void entity_grounding_free(llama_sampler* smpl) {
    delete static_cast<EntityGroundingCtx*>(smpl ? smpl->ctx : nullptr);
}

llama_sampler_i g_entity_grounding_iface = []() {
    llama_sampler_i iface{};
    iface.name = entity_grounding_name;
    iface.accept = entity_grounding_accept;
    iface.apply = entity_grounding_apply;
    iface.reset = entity_grounding_reset;
    iface.clone = entity_grounding_clone;
    iface.free = entity_grounding_free;
    return iface;
}();

llama_sampler* entity_grounding_clone(const llama_sampler* smpl) {
    const auto* c = static_cast<const EntityGroundingCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c) return nullptr;
    auto* n = new EntityGroundingCtx(*c);
    return llama_sampler_init(&g_entity_grounding_iface, n);
}

llama_sampler* create_entity_grounding_sampler(const llama_vocab* vocab, const SamplingParams& params) {
    auto tables = entity_vocab_tables(vocab);
    if (!tables) return nullptr;
    auto* c = new EntityGroundingCtx();
    c->opts.tools_root = params.tools_root;
    c->opts.forced_tool_name = params.forced_tool_name;
    c->opts.edit_tools = params.grounded_edit_tools;
    c->opts.prompt_opens_think = params.prompt_opens_think;
    c->tracker = EntityGroundingTracker(c->opts);
    c->tables = std::move(tables);
    return llama_sampler_init(&g_entity_grounding_iface, c);
}

std::string token_to_piece_str(const llama_vocab* vocab, llama_token tok_id);

void safe_sampler_accept(llama_sampler* s, llama_token tok) {
    if (!s) return;
    try {
        llama_sampler_accept(s, tok);
    } catch (const std::exception&) {
        llama_sampler_reset(s);
    }
}

struct ThinkGatedGrammarCtx {
    const llama_vocab* vocab = nullptr;
    llama_sampler* inner = nullptr;
    bool prompt_opens_think = false;
    bool saw_open = false;
    bool in_think = false;
    bool think_closed = false;
    size_t open_end_offset = 0;
    std::string raw_text;
};

const char* think_gated_grammar_name(const llama_sampler*) {
    return "phollama-think-gated-lazy-grammar";
}

void think_gated_grammar_accept(llama_sampler* smpl, llama_token token) {
    auto* c = static_cast<ThinkGatedGrammarCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c) return;
    c->raw_text += token_to_piece_str(c->vocab, token);
    if (!c->think_closed) {
        if (!c->saw_open) {
            const ThinkTagMatch om = find_earliest_think_open(c->raw_text);
            if (om.pos != std::string::npos) {
                c->saw_open = true;
                c->in_think = true;
                c->open_end_offset = om.pos + om.len;
            }
        }
        if (c->in_think) {
            const ThinkTagMatch cm = find_earliest_think_close(c->raw_text, c->open_end_offset);
            if (cm.pos != std::string::npos) {
                c->in_think = false;
                c->think_closed = true;
            }
        }
    }
    if (!(c->in_think && !c->think_closed)) {
        safe_sampler_accept(c->inner, token);
    }
}

void think_gated_grammar_apply(llama_sampler* smpl, llama_token_data_array* cur_p) {
    auto* c = static_cast<ThinkGatedGrammarCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c || !cur_p) return;
    if (c->in_think && !c->think_closed) return;
    if (c->inner) llama_sampler_apply(c->inner, cur_p);
}

void think_gated_grammar_reset(llama_sampler* smpl) {
    auto* c = static_cast<ThinkGatedGrammarCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c) return;
    c->saw_open = c->prompt_opens_think;
    c->in_think = c->prompt_opens_think;
    c->think_closed = false;
    c->open_end_offset = 0;
    c->raw_text.clear();
    if (c->inner) llama_sampler_reset(c->inner);
}

llama_sampler* think_gated_grammar_clone(const llama_sampler* smpl);

void think_gated_grammar_free(llama_sampler* smpl) {
    auto* c = static_cast<ThinkGatedGrammarCtx*>(smpl ? smpl->ctx : nullptr);
    if (c && c->inner) llama_sampler_free(c->inner);
    delete c;
}

llama_sampler_i g_think_gated_grammar_iface = []() {
    llama_sampler_i iface{};
    iface.name = think_gated_grammar_name;
    iface.accept = think_gated_grammar_accept;
    iface.apply = think_gated_grammar_apply;
    iface.reset = think_gated_grammar_reset;
    iface.clone = think_gated_grammar_clone;
    iface.free = think_gated_grammar_free;
    return iface;
}();

llama_sampler* think_gated_grammar_clone(const llama_sampler* smpl) {
    const auto* c = static_cast<const ThinkGatedGrammarCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c) return nullptr;
    auto* n = new ThinkGatedGrammarCtx();
    n->vocab = c->vocab;
    n->inner = c->inner ? llama_sampler_clone(c->inner) : nullptr;
    n->prompt_opens_think = c->prompt_opens_think;
    n->saw_open = c->saw_open;
    n->in_think = c->in_think;
    n->think_closed = c->think_closed;
    n->open_end_offset = c->open_end_offset;
    n->raw_text = c->raw_text;
    return llama_sampler_init(&g_think_gated_grammar_iface, n);
}

llama_sampler* create_think_gated_lazy_grammar_sampler(const llama_vocab* vocab,
                                                       llama_sampler* inner,
                                                       bool prompt_opens_think) {
    auto* c = new ThinkGatedGrammarCtx();
    c->vocab = vocab;
    c->inner = inner;
    c->prompt_opens_think = prompt_opens_think;
    c->saw_open = prompt_opens_think;
    c->in_think = prompt_opens_think;
    c->think_closed = false;
    c->open_end_offset = 0;
    return llama_sampler_init(&g_think_gated_grammar_iface, c);
}

struct FilterIntrospectCtx {
    static constexpr size_t kRingCap = 256;
    llama_token ring[kRingCap]{};
    size_t head = 0;
    size_t count = 0;
    bool has_penalties = false;
    bool has_grammar = false;
    bool has_grounding = false;

    void push(llama_token tok) {
        if (!has_penalties) return;
        ring[head] = tok;
        head = (head + 1u) % kRingCap;
        if (count < kRingCap) ++count;
    }

    void reset() {
        head = 0;
        count = 0;
    }
};

const char* filter_introspect_name(const llama_sampler*) {
    return "phollama-filter-introspect";
}

void filter_introspect_accept(llama_sampler* smpl, llama_token token) {
    auto* c = static_cast<FilterIntrospectCtx*>(smpl ? smpl->ctx : nullptr);
    if (c) c->push(token);
}

void filter_introspect_apply(llama_sampler*, llama_token_data_array*) {
    // No-op introspection sampler for exact Top-(K+U) post-penalty candidate reduction.
}

void filter_introspect_reset(llama_sampler* smpl) {
    auto* c = static_cast<FilterIntrospectCtx*>(smpl ? smpl->ctx : nullptr);
    if (c) c->reset();
}

llama_sampler* filter_introspect_clone(const llama_sampler* smpl);

void filter_introspect_free(llama_sampler* smpl) {
    delete static_cast<FilterIntrospectCtx*>(smpl ? smpl->ctx : nullptr);
}

llama_sampler_i g_filter_introspect_iface = []() {
    llama_sampler_i iface{};
    iface.name = filter_introspect_name;
    iface.accept = filter_introspect_accept;
    iface.apply = filter_introspect_apply;
    iface.reset = filter_introspect_reset;
    iface.clone = filter_introspect_clone;
    iface.free = filter_introspect_free;
    return iface;
}();

llama_sampler* filter_introspect_clone(const llama_sampler* smpl) {
    const auto* c = static_cast<const FilterIntrospectCtx*>(smpl ? smpl->ctx : nullptr);
    if (!c) return nullptr;
    auto* n = new FilterIntrospectCtx(*c);
    return llama_sampler_init(&g_filter_introspect_iface, n);
}

llama_sampler* create_filter_introspect_sampler(const SamplingParams& params) {
    auto* c = new FilterIntrospectCtx();
    c->has_penalties = (params.repeat_penalty != 1.0f ||
                        params.frequency_penalty != 0.0f ||
                        params.presence_penalty != 0.0f);
    c->has_grammar = !params.grammar.empty();
    c->has_grounding = (params.enable_entity_grounding && !params.tools_root.empty());
    return llama_sampler_init(&g_filter_introspect_iface, c);
}

const FilterIntrospectCtx* find_filter_introspect(llama_sampler* chain,
                                                  bool& grammar_active_out,
                                                  bool& grounding_active_out) {
    grammar_active_out = false;
    grounding_active_out = false;
    const FilterIntrospectCtx* ic = nullptr;
    if (!chain) return nullptr;
    const int n = llama_sampler_chain_n(chain);
    for (int i = 0; i < n; ++i) {
        llama_sampler* s = llama_sampler_chain_get(chain, i);
        if (!s || !s->iface || !s->iface->name) continue;
        const char* nm = llama_sampler_name(s);
        if (!nm) continue;
        if (std::strcmp(nm, "phollama-filter-introspect") == 0) {
            ic = static_cast<const FilterIntrospectCtx*>(s->ctx);
        } else if (std::strcmp(nm, "phollama-think-gated-lazy-grammar") == 0) {
            const auto* tc = static_cast<const ThinkGatedGrammarCtx*>(s->ctx);
            if (tc && !(tc->in_think && !tc->think_closed) && tc->inner &&
                llama_sampler_grammar_is_constraining(tc->inner)) {
                grammar_active_out = true;
            }
        } else if (std::strcmp(nm, "phollama_entity_grounding") == 0) {
            const auto* ec = static_cast<const EntityGroundingCtx*>(s->ctx);
            if (ec && ec->tracker.is_constraining()) {
                grounding_active_out = true;
            }
        }
    }
    if (ic && ic->has_grammar && !grammar_active_out) {
        // Strict (non-think-gated) grammar has no ThinkGatedGrammarCtx wrapper; detect by checking chain.
        bool saw_think_gated = false;
        for (int i = 0; i < n; ++i) {
            llama_sampler* s = llama_sampler_chain_get(chain, i);
            const char* nm = (s && s->iface && s->iface->name) ? llama_sampler_name(s) : nullptr;
            if (nm && std::strcmp(nm, "phollama-think-gated-lazy-grammar") == 0) {
                saw_think_gated = true;
                break;
            }
        }
        if (!saw_think_gated) {
            grammar_active_out = true;
        }
    }
    return ic;
}

void reset_penalty_samplers(llama_sampler* chain) {
    if (!chain) return;
    const int n = llama_sampler_chain_n(chain);
    for (int i = 0; i < n; ++i) {
        llama_sampler* s = llama_sampler_chain_get(chain, i);
        if (!s || !s->iface || !s->iface->name) continue;
        const char* nm = llama_sampler_name(s);
        if (nm && (std::strcmp(nm, "penalties") == 0 ||
                   std::strcmp(nm, "phollama-filter-introspect") == 0)) {
            llama_sampler_reset(s);
        }
    }
}

bool add_filters_to_chain(llama_sampler* smpl,
                          const llama_vocab* vocab,
                          const SamplingParams& params,
                          std::string& error_out,
                          llama_token suppress_think_tid = LLAMA_TOKEN_NULL,
                          const bool* suppress_think_flag = nullptr,
                          llama_token suppress_close_think_tid = LLAMA_TOKEN_NULL,
                          const bool* suppress_close_think_flag = nullptr) {
    if (suppress_think_tid != LLAMA_TOKEN_NULL && suppress_think_flag != nullptr) {
        llama_sampler* sup = create_conditional_suppress_sampler(suppress_think_tid, suppress_think_flag);
        if (!sup) {
            error_out = "Failed to initialize conditional think suppression sampler";
            return false;
        }
        llama_sampler_chain_add(smpl, sup);
    }
    if (suppress_close_think_tid != LLAMA_TOKEN_NULL && suppress_close_think_flag != nullptr &&
        suppress_close_think_tid != suppress_think_tid) {
        llama_sampler* sup_close = create_conditional_suppress_sampler(suppress_close_think_tid, suppress_close_think_flag);
        if (!sup_close) {
            error_out = "Failed to initialize conditional close-think suppression sampler";
            return false;
        }
        llama_sampler_chain_add(smpl, sup_close);
    }

    if (params.repeat_penalty != 1.0f || params.frequency_penalty != 0.0f || params.presence_penalty != 0.0f) {
        llama_sampler_chain_add(
            smpl,
            llama_sampler_init_penalties(
                llama_vocab_n_tokens(vocab),
                256,
                params.repeat_penalty,
                params.frequency_penalty,
                params.presence_penalty));
    }

    if (!params.grammar.empty()) {
        const char* root_rule = params.grammar_root.empty() ? "root" : params.grammar_root.c_str();
        llama_sampler* gsmpl = nullptr;
        if (params.grammar_trigger_patterns.empty()) {
            gsmpl = llama_sampler_init_grammar(vocab, params.grammar.c_str(), root_rule);
        } else {
            std::vector<const char*> ptrs;
            ptrs.reserve(params.grammar_trigger_patterns.size());
            std::vector<llama_token> trigger_toks;
            for (const auto& p : params.grammar_trigger_patterns) {
                ptrs.push_back(p.c_str());
                if (vocab && !p.empty()) {
                    llama_token tbuf[4];
                    int32_t tn = llama_tokenize(
                        vocab, p.c_str(), static_cast<int32_t>(p.size()), tbuf, 4, false, true);
                    if (tn == 1 &&
                        std::find(trigger_toks.begin(), trigger_toks.end(), tbuf[0]) == trigger_toks.end()) {
                        trigger_toks.push_back(tbuf[0]);
                    }
                }
            }
            gsmpl = llama_sampler_init_grammar_lazy_patterns(
                vocab,
                params.grammar.c_str(),
                root_rule,
                ptrs.data(),
                ptrs.size(),
                trigger_toks.empty() ? nullptr : trigger_toks.data(),
                trigger_toks.size());
        }
        if (!gsmpl) {
            error_out = "Failed to initialize GBNF grammar sampler";
            return false;
        }
        if (!params.grammar_trigger_patterns.empty()) {
            gsmpl = create_think_gated_lazy_grammar_sampler(vocab, gsmpl, params.prompt_opens_think);
        }
        llama_sampler_chain_add(smpl, gsmpl);
    }

    if (params.enable_entity_grounding && !params.tools_root.empty()) {
        llama_sampler* es = create_entity_grounding_sampler(vocab, params);
        if (es) llama_sampler_chain_add(smpl, es);
    }

    if (params.temperature > 0.0f) {
        if (params.top_k > 0) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_k(static_cast<int32_t>(params.top_k)));
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(params.top_p, 1));
        }
        if (params.min_p > 0.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_min_p(params.min_p, 1));
        }
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(params.temperature));
    }
    return true;
}

llama_sampler* create_sampler_chain(const llama_vocab* vocab,
                                    const SamplingParams& params,
                                    std::string& error_out,
                                    llama_token suppress_think_tid = LLAMA_TOKEN_NULL,
                                    const bool* suppress_think_flag = nullptr,
                                    llama_token suppress_close_think_tid = LLAMA_TOKEN_NULL,
                                    const bool* suppress_close_think_flag = nullptr) {
    llama_sampler_chain_params sp_chain = llama_sampler_chain_default_params();
    sp_chain.no_perf = true;
    llama_sampler* smpl = llama_sampler_chain_init(sp_chain);
    if (!smpl) {
        error_out = "llama_sampler_chain_init failed";
        return nullptr;
    }

    if (!add_filters_to_chain(smpl, vocab, params, error_out,
                              suppress_think_tid, suppress_think_flag,
                              suppress_close_think_tid, suppress_close_think_flag)) {
        llama_sampler_free(smpl);
        return nullptr;
    }

    if (params.temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(static_cast<uint32_t>(params.seed)));
    }
    return smpl;
}

llama_sampler* create_filter_only_chain(const llama_vocab* vocab,
                                        const SamplingParams& params,
                                        std::string& error_out,
                                        llama_token suppress_think_tid = LLAMA_TOKEN_NULL,
                                        const bool* suppress_think_flag = nullptr,
                                        llama_token suppress_close_think_tid = LLAMA_TOKEN_NULL,
                                        const bool* suppress_close_think_flag = nullptr) {
    if (params.temperature <= 0.0f) return nullptr;
    llama_sampler_chain_params sp_chain = llama_sampler_chain_default_params();
    sp_chain.no_perf = true;
    llama_sampler* smpl = llama_sampler_chain_init(sp_chain);
    if (!smpl) {
        error_out = "llama_sampler_chain_init failed";
        return nullptr;
    }
    if (!add_filters_to_chain(smpl, vocab, params, error_out,
                              suppress_think_tid, suppress_think_flag,
                              suppress_close_think_tid, suppress_close_think_flag)) {
        llama_sampler_free(smpl);
        return nullptr;
    }
    llama_sampler_chain_add(smpl, create_filter_introspect_sampler(params));
    return smpl;
}

using SamplerPtr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

llama_sampler* resolve_draft_filter_chain(const llama_vocab* target_vocab,
                                          const llama_vocab* filter_vocab,
                                          const SamplingParams& params,
                                          llama_sampler* slot_filter_sampler,
                                          SamplerPtr& owned_out,
                                          llama_token suppress_think_tid = LLAMA_TOKEN_NULL,
                                          const bool* suppress_think_flag = nullptr,
                                          llama_token suppress_close_think_tid = LLAMA_TOKEN_NULL,
                                          const bool* suppress_close_think_flag = nullptr) {
    owned_out.reset(nullptr);
    if (params.temperature <= 0.0f) {
        return nullptr;
    }
    const bool same_vocab = (filter_vocab == nullptr || filter_vocab == target_vocab);
    const bool stateful = !params.grammar.empty() ||
                          (params.enable_entity_grounding && !params.tools_root.empty()) ||
                          params.repeat_penalty != 1.0f ||
                          params.frequency_penalty != 0.0f ||
                          params.presence_penalty != 0.0f;
    if (same_vocab && slot_filter_sampler != nullptr) {
        if (!stateful) {
            return slot_filter_sampler;
        }
        owned_out.reset(llama_sampler_clone(slot_filter_sampler));
        if (owned_out != nullptr) {
            return owned_out.get();
        }
    }
    std::string d_err;
    const llama_token sup_tid = same_vocab ? suppress_think_tid : LLAMA_TOKEN_NULL;
    const bool* sup_flag = same_vocab ? suppress_think_flag : nullptr;
    const llama_token sup_close_tid = same_vocab ? suppress_close_think_tid : LLAMA_TOKEN_NULL;
    const bool* sup_close_flag = same_vocab ? suppress_close_think_flag : nullptr;
    owned_out.reset(create_filter_only_chain(
        filter_vocab ? filter_vocab : target_vocab, params, d_err,
        sup_tid, sup_flag, sup_close_tid, sup_close_flag));
    return owned_out.get();
}

std::string read_small_regular_file(const std::string& path, size_t max_bytes = 1024 * 1024) {
    if (path.empty()) return "";
    PhollamaStat st{};
    if (phollama_stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        static_cast<uint64_t>(st.st_size) > max_bytes) {
        return "";
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    std::string out(static_cast<size_t>(st.st_size), '\0');
    ifs.read(out.data(), static_cast<std::streamsize>(out.size()));
    out.resize(static_cast<size_t>(ifs.gcount()));
    return out;
}

std::string token_to_piece_str(const llama_vocab* vocab, llama_token tok_id) {
    auto extract = [&](bool special) -> std::string {
        char piece_buf[256];
        int32_t pn = llama_token_to_piece(vocab, tok_id, piece_buf, sizeof(piece_buf), 0, special);
        std::string piece;
        if (pn < 0) {
            piece.resize(static_cast<size_t>(-pn));
            int32_t pn2 = llama_token_to_piece(vocab, tok_id, piece.data(), static_cast<int32_t>(piece.size()), 0, special);
            if (pn2 > 0) piece.resize(static_cast<size_t>(pn2));
            else piece.clear();
        } else if (pn > 0) {
            piece.assign(piece_buf, static_cast<size_t>(pn));
        }
        return piece;
    };

    std::string piece = extract(false);
    if (!piece.empty() || !vocab || llama_vocab_is_eog(vocab, tok_id)) {
        return piece;
    }
    // Preserve non-EOG structural tags even when marked LLAMA_TOKEN_ATTR_CONTROL in GGUF vocabs.
    std::string sp = extract(true);
    static constexpr std::string_view kStructuralControlTokens[] = {
        "<think>", "</think>",
        "[THINK]", "[/THINK]",
        "[TOOL_CALLS]", "[ARGS]",
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<|channel>", "<channel|>",
        "<|channel|>", "<|end|>", "<|constrain|>",
        "<|start|>", "<|message|>", "<|eom|>",
        "<|tool_call>", "<tool_call|>",
        "<|tool_response>", "<tool_response|>",
        "<|\"|>",
        "｜DSML｜"
    };
    for (std::string_view tag : kStructuralControlTokens) {
        if (sp == tag) {
            return sp;
        }
    }
    return piece;
}

bool is_harmony_control_piece(std::string_view p) {
    return p == "<|start|>" || p == "<|channel|>" || p == "<|message|>" ||
           p == "<|end|>" || p == "<|constrain|>";
}

bool has_stateful_filters(const SamplingParams& params) {
    return !params.grammar.empty() ||
           (params.enable_entity_grounding && !params.tools_root.empty()) ||
           params.repeat_penalty != 1.0f ||
           params.frequency_penalty != 0.0f ||
           params.presence_penalty != 0.0f;
}

int32_t fast_greedy_argmax(const float* logits,
                           int32_t n_vocab,
                           llama_token suppressed_tid = LLAMA_TOKEN_NULL,
                           llama_token suppressed_tid2 = LLAMA_TOKEN_NULL) {
    if (!logits || n_vocab <= 0) {
        return 0;
    }
    int32_t best_id = 0;
#if defined(__APPLE__)
    vDSP_Length v_idx = 0;
    float best_val = logits[0];
    vDSP_maxvi(logits, 1, &best_val, &v_idx, static_cast<vDSP_Length>(n_vocab));
    best_id = static_cast<int32_t>(v_idx);
    if (((suppressed_tid >= 0 && best_id == suppressed_tid) ||
         (suppressed_tid2 >= 0 && best_id == suppressed_tid2)) &&
        n_vocab > 1) {
        best_id = -1;
        best_val = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (i != suppressed_tid && i != suppressed_tid2 && logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        if (best_id < 0) best_id = 0;
    }
    return best_id;
#else
    float best_val = logits[0];
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (n_vocab >= 16 && suppressed_tid == LLAMA_TOKEN_NULL && suppressed_tid2 == LLAMA_TOKEN_NULL) {
        float32x4_t m0 = vld1q_f32(logits);
        float32x4_t m1 = vld1q_f32(logits + 4);
        float32x4_t m2 = vld1q_f32(logits + 8);
        float32x4_t m3 = vld1q_f32(logits + 12);
        int32_t i = 16;
        for (; i + 16 <= n_vocab; i += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(logits + i));
            m1 = vmaxq_f32(m1, vld1q_f32(logits + i + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(logits + i + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(logits + i + 12));
        }
        best_val = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        for (; i < n_vocab; ++i) {
            if (logits[i] > best_val) best_val = logits[i];
        }
        for (int32_t j = 0; j < n_vocab; ++j) {
            if (logits[j] >= best_val) return j;
        }
        return 0;
    }
#endif
    best_id = -1;
    best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (i != suppressed_tid && i != suppressed_tid2 && logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return (best_id >= 0) ? best_id : 0;
#endif
}

// Compute sparse filtered probability distribution P (sorted ascending by id) from a filter-only sampler chain.
void compute_sparse_filtered_probs(llama_sampler* filter_smpl,
                                   const float* raw_logits,
                                   int32_t n_vocab,
                                   const SamplingParams& params,
                                   std::vector<llama_token_data>& scratch_candidates,
                                   std::vector<TokenProb>& probs_out,
                                   llama_token suppressed_tid = LLAMA_TOKEN_NULL,
                                   const llama_token* protected_tids = nullptr,
                                   size_t n_protected_tids = 0,
                                   llama_token suppressed_tid2 = LLAMA_TOKEN_NULL) {
    probs_out.clear();
    if (!filter_smpl || !raw_logits || n_vocab <= 0) {
        return;
    }

    bool grammar_active = false;
    bool grounding_active = false;
    const FilterIntrospectCtx* ic = find_filter_introspect(filter_smpl, grammar_active, grounding_active);
    const bool has_penalties = (params.repeat_penalty != 1.0f ||
                                params.frequency_penalty != 0.0f ||
                                params.presence_penalty != 0.0f);
    const bool can_use_topk_no_mask =
        !grammar_active && !grounding_active &&
        params.top_k > 0 && static_cast<int32_t>(params.top_k) < n_vocab;
    const bool use_top_k_heap = can_use_topk_no_mask && (!has_penalties || (ic != nullptr));
    const bool can_try_bnb_topk =
        !use_top_k_heap && (grammar_active || grounding_active) &&
        params.top_k > 0 && static_cast<int32_t>(params.top_k) < n_vocab &&
        (!has_penalties || (ic != nullptr));

    int topk_chain_idx = -1;
    const int filter_chain_n = llama_sampler_chain_n(filter_smpl);
    if (can_try_bnb_topk) {
        for (int ci = 0; ci < filter_chain_n; ++ci) {
            llama_sampler* cs = llama_sampler_chain_get(filter_smpl, ci);
            const char* cnm = (cs && cs->iface && cs->iface->name) ? llama_sampler_name(cs) : nullptr;
            if (cnm && std::strcmp(cnm, "top-k") == 0) {
                topk_chain_idx = ci;
                break;
            }
        }
    }
    const size_t bnb_m = std::min<size_t>(
        static_cast<size_t>(n_vocab),
        std::max<size_t>(128u, 4u * static_cast<size_t>(params.top_k)));
    const bool try_bnb_topk = can_try_bnb_topk && topk_chain_idx > 0 && static_cast<size_t>(n_vocab) > bnb_m;

    bool bnb_certified = false;
    llama_token_data_array cur_p = { nullptr, 0, -1, false };

    if (use_top_k_heap || try_bnb_topk) {
        const size_t k = try_bnb_topk ? bnb_m : static_cast<size_t>(params.top_k);
        thread_local std::vector<uint32_t> s_seen_stamp;
        thread_local uint32_t s_cur_stamp = 0;
        const bool mark_recent = has_penalties && ic != nullptr && ic->count > 0;
        const bool mark_sup = (suppressed_tid >= 0 && suppressed_tid < n_vocab);
        const bool mark_sup2 = (suppressed_tid2 >= 0 && suppressed_tid2 < n_vocab && suppressed_tid2 != suppressed_tid);
        const bool mark_prot = (protected_tids != nullptr && n_protected_tids > 0);
        thread_local std::vector<llama_token> extra_tokens;
        extra_tokens.clear();
        if (mark_recent || mark_sup || mark_sup2 || mark_prot) {
            if (s_seen_stamp.size() < static_cast<size_t>(n_vocab)) {
                s_seen_stamp.assign(static_cast<size_t>(n_vocab), 0u);
                s_cur_stamp = 0u;
            }
            ++s_cur_stamp;
            if (s_cur_stamp == 0u) {
                std::fill(s_seen_stamp.begin(), s_seen_stamp.end(), 0u);
                s_cur_stamp = 1u;
            }
            if (mark_sup) {
                s_seen_stamp[static_cast<size_t>(suppressed_tid)] = s_cur_stamp;
            }
            if (mark_sup2) {
                s_seen_stamp[static_cast<size_t>(suppressed_tid2)] = s_cur_stamp;
            }
            if (mark_recent) {
                extra_tokens.reserve(ic->count + n_protected_tids);
                for (size_t ri = 0; ri < ic->count; ++ri) {
                    const llama_token rt = ic->ring[ri];
                    if (rt >= 0 && rt < n_vocab && s_seen_stamp[static_cast<size_t>(rt)] != s_cur_stamp) {
                        s_seen_stamp[static_cast<size_t>(rt)] = s_cur_stamp;
                        extra_tokens.push_back(rt);
                    }
                }
            } else if (mark_prot) {
                extra_tokens.reserve(n_protected_tids);
            }
            if (mark_prot) {
                for (size_t pi = 0; pi < n_protected_tids; ++pi) {
                    const llama_token pt = protected_tids[pi];
                    if (pt >= 0 && pt < n_vocab && s_seen_stamp[static_cast<size_t>(pt)] != s_cur_stamp) {
                        s_seen_stamp[static_cast<size_t>(pt)] = s_cur_stamp;
                        extra_tokens.push_back(pt);
                    }
                }
            }
        }
        auto is_excluded = [&](int32_t id) -> bool {
            return (mark_recent || mark_sup || mark_sup2 || mark_prot) && s_seen_stamp[static_cast<size_t>(id)] == s_cur_stamp;
        };

        auto worse_at_top = [](const llama_token_data& a, const llama_token_data& b) {
            return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
        };
        scratch_candidates.clear();
        scratch_candidates.reserve(k + extra_tokens.size() + (mark_sup ? 1u : 0u) + (mark_sup2 ? 1u : 0u));
        int32_t i = 0;
        while (i < n_vocab && scratch_candidates.size() < k) {
            if (!is_excluded(i)) {
                scratch_candidates.push_back({i, raw_logits[i], 0.0f});
            }
            ++i;
        }
        if (scratch_candidates.size() == k) {
            std::make_heap(scratch_candidates.begin(), scratch_candidates.end(), worse_at_top);
            float thresh = scratch_candidates[0].logit;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            float32x4_t vthresh = vdupq_n_f32(thresh);
            for (; i + 16 <= n_vocab; i += 16) {
                uint32x4_t m0 = vcgtq_f32(vld1q_f32(raw_logits + i),      vthresh);
                uint32x4_t m1 = vcgtq_f32(vld1q_f32(raw_logits + i + 4),  vthresh);
                uint32x4_t m2 = vcgtq_f32(vld1q_f32(raw_logits + i + 8),  vthresh);
                uint32x4_t m3 = vcgtq_f32(vld1q_f32(raw_logits + i + 12), vthresh);
                if (vmaxvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3))) != 0u) {
                    for (int32_t j = i; j < i + 16; ++j) {
                        if (is_excluded(j)) continue;
                        const float l = raw_logits[j];
                        if (l > thresh) {
                            std::pop_heap(scratch_candidates.begin(), scratch_candidates.end(), worse_at_top);
                            scratch_candidates[k - 1] = {j, l, 0.0f};
                            std::push_heap(scratch_candidates.begin(), scratch_candidates.end(), worse_at_top);
                            thresh = scratch_candidates[0].logit;
                        }
                    }
                    vthresh = vdupq_n_f32(thresh);
                }
            }
#endif
            for (; i < n_vocab; ++i) {
                if (is_excluded(i)) continue;
                const float l = raw_logits[i];
                if (l > thresh) {
                    std::pop_heap(scratch_candidates.begin(), scratch_candidates.end(), worse_at_top);
                    scratch_candidates[k - 1] = {i, l, 0.0f};
                    std::push_heap(scratch_candidates.begin(), scratch_candidates.end(), worse_at_top);
                    thresh = scratch_candidates[0].logit;
                }
            }
            const float thresh_M = scratch_candidates[0].logit;
            for (const llama_token rt : extra_tokens) {
                scratch_candidates.push_back({rt, raw_logits[rt], 0.0f});
            }
            if (mark_sup) {
                scratch_candidates.push_back({suppressed_tid, -std::numeric_limits<float>::infinity(), 0.0f});
            }
            if (mark_sup2) {
                scratch_candidates.push_back({suppressed_tid2, -std::numeric_limits<float>::infinity(), 0.0f});
            }
            if (try_bnb_topk && std::isfinite(thresh_M)) {
                llama_token_data_array sub_p = {
                    scratch_candidates.data(),
                    scratch_candidates.size(),
                    -1,
                    false
                };
                for (int ci = 0; ci < topk_chain_idx; ++ci) {
                    llama_sampler_apply(llama_sampler_chain_get(filter_smpl, ci), &sub_p);
                }
                size_t surviving_gt = 0;
                for (size_t j = 0; j < sub_p.size; ++j) {
                    if (std::isfinite(sub_p.data[j].logit) && sub_p.data[j].logit > thresh_M) {
                        ++surviving_gt;
                    }
                }
                if (surviving_gt >= static_cast<size_t>(params.top_k)) {
                    for (int ci = topk_chain_idx; ci < filter_chain_n; ++ci) {
                        llama_sampler_apply(llama_sampler_chain_get(filter_smpl, ci), &sub_p);
                    }
                    cur_p = sub_p;
                    bnb_certified = true;
                }
            }
        } else if (use_top_k_heap) {
            // Fewer than k unexcluded tokens (tiny synthetic vocab edge case): fall back to full vocab.
            scratch_candidates.resize(static_cast<size_t>(n_vocab));
            for (int32_t j = 0; j < n_vocab; ++j) {
                scratch_candidates[static_cast<size_t>(j)] = {j, raw_logits[j], 0.0f};
            }
        }
    }

    if (!bnb_certified) {
        if (!use_top_k_heap) {
            scratch_candidates.resize(static_cast<size_t>(n_vocab));
            for (int32_t i = 0; i < n_vocab; ++i) {
                scratch_candidates[static_cast<size_t>(i)] = {i, raw_logits[i], 0.0f};
            }
        }
        cur_p = {
            scratch_candidates.data(),
            scratch_candidates.size(),
            -1,
            false
        };
        llama_sampler_apply(filter_smpl, &cur_p);
    }
    if (cur_p.size == 0) {
        return;
    }

    float max_l = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < cur_p.size; ++i) {
        if (cur_p.data[i].logit > max_l) max_l = cur_p.data[i].logit;
    }
    if (!std::isfinite(max_l)) {
        return;
    }

    double sum = 0.0;
    for (size_t i = 0; i < cur_p.size; ++i) {
        const float l = cur_p.data[i].logit;
        if (std::isfinite(l)) {
            const float e = std::exp(l - max_l);
            cur_p.data[i].p = e;
            sum += static_cast<double>(e);
        } else {
            cur_p.data[i].p = 0.0f;
        }
    }
    if (sum <= 0.0) {
        return;
    }

    const float inv_sum = static_cast<float>(1.0 / sum);
    probs_out.reserve(cur_p.size);
    for (size_t i = 0; i < cur_p.size; ++i) {
        const int32_t tid = cur_p.data[i].id;
        const float p = cur_p.data[i].p * inv_sum;
        if (tid >= 0 && tid < n_vocab && p > 0.0f && std::isfinite(p)) {
            probs_out.push_back({tid, p});
        }
    }
    std::sort(probs_out.begin(), probs_out.end(),
              [](const TokenProb& a, const TokenProb& b) {
                  return a.id < b.id;
              });
}

float lookup_sparse_prob(const std::vector<TokenProb>& dist, int32_t tok_id) {
    auto it = std::lower_bound(
        dist.begin(), dist.end(), tok_id,
        [](const TokenProb& tp, int32_t target) { return tp.id < target; });
    return (it != dist.end() && it->id == tok_id) ? it->p : 0.0f;
}

int32_t sample_from_sparse_weights(const std::vector<TokenProb>& dist, std::mt19937_64& rng) {
    if (dist.empty()) {
        return 0;
    }
    double total = 0.0;
    int32_t best_fallback = dist[0].id;
    float best_w = -1.0f;
    for (const auto& tp : dist) {
        if (tp.p > 0.0f && std::isfinite(tp.p)) {
            total += static_cast<double>(tp.p);
        }
        if (tp.p > best_w) {
            best_w = tp.p;
            best_fallback = tp.id;
        }
    }
    if (total <= 0.0) {
        return best_fallback;
    }

    std::uniform_real_distribution<double> udist(0.0, total);
    const double r = udist(rng);
    double acc = 0.0;
    for (const auto& tp : dist) {
        if (tp.p <= 0.0f || !std::isfinite(tp.p)) continue;
        acc += static_cast<double>(tp.p);
        if (r <= acc) {
            return tp.id;
        }
    }
    return best_fallback;
}

} // namespace

int32_t LlamaEngine::sample_sparse_residual(const std::vector<TokenProb>& target_p,
                                            const DraftProposal& draft,
                                            std::vector<TokenProb>& residual_scratch,
                                            std::mt19937_64& rng) {
    residual_scratch.clear();
    residual_scratch.reserve(target_p.size());
    double res_sum = 0.0;
    if (draft.is_point_mass) {
        for (const auto& tp : target_p) {
            const float w = (tp.id == draft.token) ? std::max(0.0f, tp.p - 1.0f) : tp.p;
            if (w > 0.0f) {
                residual_scratch.push_back({tp.id, w});
                res_sum += static_cast<double>(w);
            }
        }
    } else {
        size_t j = 0;
        const size_t qn = draft.q_probs.size();
        for (const auto& tp : target_p) {
            while (j < qn && draft.q_probs[j].id < tp.id) {
                ++j;
            }
            const float qv = (j < qn && draft.q_probs[j].id == tp.id) ? draft.q_probs[j].p : 0.0f;
            const float w = std::max(0.0f, tp.p - qv);
            if (w > 0.0f) {
                residual_scratch.push_back({tp.id, w});
                res_sum += static_cast<double>(w);
            }
        }
    }
    if (res_sum > 1e-12) {
        return sample_from_sparse_weights(residual_scratch, rng);
    }
    return sample_from_sparse_weights(target_p, rng);
}

// VKV host-side state is owned by VkvSessionManager (include/phollama/nvme_kv_store.hpp).

struct LlamaEngine::ActiveRequest {
    std::vector<uint32_t> prompt;
    bool is_multimodal = false;
    int32_t total_prompt_pos = 0;
    std::vector<MultimodalSegment> mm_segments;
    SamplingParams params;
    std::function<bool(uint32_t, std::string_view)> on_token;
    GenerationResult result;
    std::string error_msg;
    bool capture_logits_only = false;
    std::vector<float> captured_logits;
    bool done = false;
    std::mutex mtx;
    std::condition_variable cv;

    size_t snap_prefix_to_segment_boundary(size_t lcp) const {
        lcp = std::min(lcp, prompt.size());
        if (!is_multimodal) return lcp;
        for (const auto& seg : mm_segments) {
            if (seg.is_media && lcp > seg.cell_start && lcp < seg.cell_start + seg.cell_count) {
                return seg.cell_start;
            }
        }
        return lcp;
    }

    int32_t pos_at_cell(size_t cell_idx) const {
        if (!is_multimodal) return static_cast<int32_t>(cell_idx);
        if (cell_idx >= prompt.size()) return total_prompt_pos;
        for (const auto& seg : mm_segments) {
            if (cell_idx >= seg.cell_start && cell_idx < seg.cell_start + seg.cell_count) {
                if (!seg.is_media) {
                    return seg.pos_start + static_cast<int32_t>(cell_idx - seg.cell_start);
                }
                return seg.pos_start;
            }
        }
        return static_cast<int32_t>(cell_idx);
    }

    const MultimodalSegment* find_segment_at(size_t cell_idx) const {
        for (const auto& seg : mm_segments) {
            if (cell_idx >= seg.cell_start && cell_idx < seg.cell_start + seg.cell_count) {
                return &seg;
            }
        }
        return nullptr;
    }
};

struct LlamaEngine::SchedulerTask {
    enum class Kind {
        CompressIdleKv,
        PrewarmWorkspace,
        BranchCreate,
        BranchFork,
        BranchRewind,
        BranchSquashMerge,
        BranchDelete,
    };
    Kind kind = Kind::BranchDelete;
    std::string branch_id;
    std::string parent_id;
    std::vector<uint32_t> tokens;
    int64_t at_token = -1;
    size_t to_token = 0;
    bool delete_source = true;
    bool prefill_now = false;
    float retain_ratio = 0.28f;
    size_t min_tokens = 256;
    std::shared_ptr<std::atomic<bool>> cancel_flag;

    bool ok = false;
    std::string error;
    KvBranchSnapshotInfo branch_info;
    KvSquashMergeResult merge_result;
    size_t out_size = 0;
    IdleKvCompressResult compress_result;

    bool done = false;
    std::mutex mtx;
    std::condition_variable cv;
};

bool LlamaEngine::abort_callback_trampoline(void* user_data) {
    const auto* ctx = static_cast<const AbortContext*>(user_data);
    if (!ctx) return false;
    if (ctx->global_abort && ctx->global_abort->load(std::memory_order_relaxed)) {
        return true;
    }
    const auto* req_cancel = ctx->req_cancel.load(std::memory_order_acquire);
    return req_cancel != nullptr && req_cancel->load(std::memory_order_relaxed);
}

bool LlamaEngine::prefill_eval_callback_trampoline(::ggml_tensor* t, bool ask, void* user_data) {
    auto* pctx = static_cast<PrefillEvalProgressContext*>(user_data);
    if (!pctx || !pctx->engine || !t) {
        return false;
    }
    if (pctx->capture_q && t->op == GGML_OP_ROPE) {
        const char* name = ggml_get_name(t);
        if (name && std::strncmp(name, "Qcur-", 5) == 0) {
            char* endp = nullptr;
            const long il_l = std::strtol(name + 5, &endp, 10);
            if (endp != name + 5 && il_l >= 0) {
                const uint32_t il = static_cast<uint32_t>(il_l);
                bool wanted = false;
                for (uint32_t w : pctx->capture_q_wanted_layers) {
                    if (w == il) { wanted = true; break; }
                }
                if (wanted) {
                    if (ask) return true;
                    const size_t ne = static_cast<size_t>(ggml_nelements(t));
                    auto& dst = pctx->captured_q_by_layer[il];
                    dst.resize(ne);
                    if (t->type == GGML_TYPE_F32) {
                        ggml_backend_tensor_get(t, dst.data(), 0, ne * sizeof(float));
                    } else if (t->type == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> tmp(ne);
                        ggml_backend_tensor_get(t, tmp.data(), 0, ne * sizeof(ggml_fp16_t));
                        for (size_t i = 0; i < ne; ++i) dst[i] = ggml_fp16_to_fp32(tmp[i]);
                    } else if (t->type == GGML_TYPE_BF16) {
                        std::vector<ggml_bf16_t> tmp(ne);
                        ggml_backend_tensor_get(t, tmp.data(), 0, ne * sizeof(ggml_bf16_t));
                        for (size_t i = 0; i < ne; ++i) dst[i] = ggml_bf16_to_fp32(tmp[i]);
                    } else {
                        std::fill(dst.begin(), dst.end(), 0.0f);
                    }
                    return true;
                }
            }
        }
    }
    if (!pctx->active.load(std::memory_order_relaxed)) {
        return false;
    }
    const char* name = ggml_get_name(t);
    if (!name || std::strncmp(name, "l_out-", 6) != 0) {
        return false;
    }
    if (ask) {
        return true;
    }
    char* end = nullptr;
    const long il = std::strtol(name + 6, &end, 10);
    const int32_t n_layers = pctx->n_layers.load(std::memory_order_relaxed);
    const int32_t sidx = pctx->slot_idx.load(std::memory_order_relaxed);
    if (end != name + 6 && il >= 0 && n_layers > 0 && sidx >= 0) {
        const size_t base = pctx->base_tokens.load(std::memory_order_relaxed);
        const size_t chunk = pctx->chunk_tokens.load(std::memory_order_relaxed);
        const size_t done_in_chunk = std::min<size_t>(
            chunk,
            (static_cast<size_t>(il + 1) * chunk) / static_cast<size_t>(n_layers));
        const size_t cur_done = base + done_in_chunk;
        std::lock_guard<std::mutex> tl(pctx->engine->telemetry_mutex_);
        if (static_cast<size_t>(sidx) < pctx->engine->live_telemetry_.slots.size()) {
            auto& st = pctx->engine->live_telemetry_.slots[static_cast<size_t>(sidx)];
            if (st.phase == SlotPhase::Prefill && cur_done > st.prefill_done_tokens) {
                st.prefill_done_tokens = cur_done;
            }
        }
    }
    return true;
}

LlamaEngine::LlamaEngine(const std::string& model_path, const EngineLoadOptions& opts)
    : opts_(opts) {
    const std::string vkv_m = ascii_lower(opts_.kv_virtual_mode);
    const bool vkv_explicit_on = (vkv_m == "on" || vkv_m == "1" || vkv_m == "true");
    const bool vkv_explicit_off = (vkv_m == "off" || vkv_m == "0" || vkv_m == "false");
    bool long_vkv_ctx =
        (vkv_explicit_on && (opts_.context_size == 0u || opts_.context_size > 4096u)) ||
        (!vkv_explicit_off && opts_.context_size >= 65536u);
    if ((opts_.hyper_fast || opts_.enable_mtp) && opts_.draft_model_path.empty()) {
        std::string auto_draft = resolve_hyper_fast_companion_draft(
            model_path, /*allow_pull=*/opts_.hyper_fast, opts_.verbose);
        if (!auto_draft.empty()) {
            opts_.draft_model_path = std::move(auto_draft);
            if (!is_quiet_log()) {
                std::fprintf(stderr, "[phollama] auto-paired companion DFlash2 draft '%s'\n",
                             opts_.draft_model_path.c_str());
                std::fflush(stderr);
            }
        }
    }
    if (!opts_.draft_model_path.empty()) {
        PhollamaStat st {};
        if (phollama_stat(opts_.draft_model_path.c_str(), &st) != 0) {
            throw std::runtime_error("Draft model path does not exist: " + opts_.draft_model_path);
        }
    }
    // Propagate env flags BEFORE ensure_llama_backend() so static CUDA flags observe them.
    auto set_env_default = [](const char* key, const char* val) {
        if (std::getenv(key) == nullptr) {
#ifdef _WIN32
            _putenv_s(key, val);
#else
            ::setenv(key, val, 0);
#endif
        }
    };
    if (opts_.enable_peer_device) {
        set_env_default("PHOLLAMA_PEER_DEVICE", "1");
        set_env_default("GGML_CUDA_P2P", "1");
    }
    if (opts_.pipeline_windows > 1) {
        std::string pw = std::to_string(opts_.pipeline_windows);
        set_env_default("PHOLLAMA_PIPELINE_WINDOWS", pw.c_str());
    }
    if (opts_.moe_adapt_mid) {
        set_env_default("PHOLLAMA_MOE_ADAPT_MID", "1");
    }
    if (opts_.moe_arena_pin_gib > 0.0f) {
        char pbuf[32];
        std::snprintf(pbuf, sizeof(pbuf), "%.2f", opts_.moe_arena_pin_gib);
        set_env_default("PHOLLAMA_MOE_ARENA_PIN_GIB", pbuf);
    }
    if (opts_.prefill_skip_tail_layers > 0) {
        std::string st = std::to_string(opts_.prefill_skip_tail_layers);
        set_env_default("PHOLLAMA_PREFILL_SKIP_TAIL_LAYERS", st.c_str());
    }
    auto set_env_overwrite = [](const char* k, const char* v) {
#ifdef _WIN32
        _putenv_s(k, v);
#else
        ::setenv(k, v, 1);
#endif
    };
    const bool req_had_alias =
        (ascii_lower(opts_.cache_type_k) == "hq4_0" || ascii_lower(opts_.cache_type_k) == "q4_0_h" ||
         ascii_lower(opts_.cache_type_v) == "hq4_0" || ascii_lower(opts_.cache_type_v) == "q4_0_h");
    const int32_t eff_kv_hadamard = (opts_.kv_hadamard >= 0) ? opts_.kv_hadamard : (req_had_alias ? 1 : -1);
    set_env_overwrite("PHOLLAMA_KV_STREAMING", opts_.kv_streaming ? "1" : "0");
    {
        const int32_t rl = (opts_.kv_resident_layers >= 0) ? opts_.kv_resident_layers : 0;
        set_env_overwrite("PHOLLAMA_KV_RESIDENT_LAYERS", std::to_string(rl).c_str());
    }
    set_env_overwrite("PHOLLAMA_KV_HADAMARD", std::to_string(eff_kv_hadamard).c_str());
    {
        const bool vkv_env_req = vkv_explicit_on ||
                                 (!vkv_explicit_off && opts_.context_size >= 65536u);
        set_env_overwrite("PHOLLAMA_KV_VIRTUAL", vkv_env_req ? "1" : "0");
        const uint32_t vkv_hot = std::max<uint32_t>(64u, opts_.kv_virtual_hot_tokens);
        set_env_overwrite("PHOLLAMA_KV_VIRTUAL_HOT_TOKENS", std::to_string(vkv_hot).c_str());
    }
    ensure_llama_backend(opts_.verbose);

    auto is_dflash_draft_model_path = [](const std::string& draft_path, uint32_t& out_extract_layers) -> bool {
        out_extract_layers = 0u;
        if (draft_path.empty()) return false;
        try {
            const ModelFormat dfmt = detect_model_format(draft_path);
            std::string gguf_path;
            if (dfmt == ModelFormat::SafeTensors) {
                const bool is_df = safetensors_is_dflash_draft(draft_path);
                if (is_df) out_extract_layers = 5u;
                return is_df;
            }
            if (dfmt == ModelFormat::OllamaManifest) {
                OllamaManifestInfo dmi;
                if (!parse_ollama_manifest(draft_path, dmi, nullptr)) {
                    return false;
                }
                if (!dmi.is_gguf) {
                    const bool is_df = safetensors_is_dflash_draft(draft_path);
                    if (is_df) out_extract_layers = 5u;
                    return is_df;
                }
                gguf_path = dmi.gguf_blob_path;
            } else if (dfmt == ModelFormat::Gguf) {
                gguf_path = draft_path;
            }
            if (!gguf_path.empty()) {
                struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
                struct gguf_context* gctx = gguf_init_from_file(gguf_path.c_str(), gp);
                if (!gctx) return false;
                const int64_t aid = gguf_find_key(gctx, "general.architecture");
                const bool is_df = (aid >= 0 && gguf_get_kv_type(gctx, aid) == GGUF_TYPE_STRING &&
                                    std::string(gguf_get_val_str(gctx, aid)) == "dflash");
                if (is_df) {
                    const int64_t tid = gguf_find_key(gctx, "dflash.target_layers");
                    if (tid >= 0 && gguf_get_kv_type(gctx, tid) == GGUF_TYPE_ARRAY) {
                        out_extract_layers = static_cast<uint32_t>(gguf_get_arr_n(gctx, tid));
                    }
                    if (out_extract_layers == 0u) {
                        out_extract_layers = 5u;
                    }
                }
                gguf_free(gctx);
                return is_df;
            }
        } catch (...) {
        }
        return false;
    };
    uint32_t dflash_extract_layers = 0u;
    const bool want_dflash_external =
        !opts_.draft_model_path.empty() && is_dflash_draft_model_path(opts_.draft_model_path, dflash_extract_layers);

    std::string resolved_moe_quant = "none";
    if (!normalize_moe_quant_mode(opts_.moe_quant, resolved_moe_quant)) {
        throw std::runtime_error(
            "Unsupported --moe-quant mode '" + opts_.moe_quant +
            "' (expected none, auto, mixed, q4_0, iq3_xxs, q2_k, q3_k, iq2_s, iq2_xs, iq2_xxs, q2_0)");
    }
    std::string resolved_dense_quant = "none";
    if (!normalize_dense_quant_mode(opts_.dense_quant, resolved_dense_quant)) {
        throw std::runtime_error(
            "Unsupported --dense-quant mode '" + opts_.dense_quant +
            "' (expected none, q4_0, q4_k, q8_0)");
    }

    ggml_type req_type_k = parse_kv_ggml_type(opts_.cache_type_k);
    ggml_type req_type_v = parse_kv_ggml_type(opts_.cache_type_v);
    llama_load_mode resolved_load_mode = parse_llama_load_mode(opts_.load_mode, opts_.use_mmap);
    llama_lazy_mode resolved_lazy_mode = parse_llama_lazy_mode(opts_.lazy_mode);

    // Build Strata-style MoE & custom tensor buffer overrides
    // On non-Apple discrete GPUs, prefer pinned host RAM (CUDA_Host) up to the pinned arena budget
    // so MoE expert transfers use async PCIe DMA instead of pageable driver staging.
    ggml_backend_buffer_type_t moe_offload_buft = ggml_backend_cpu_buffer_type();
    size_t moe_pinned_layers_budget = 0;
    ggml_backend_dev_t primary_gpu_dev_early = nullptr;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            primary_gpu_dev_early = dev;
            break;
        }
    }
#if !defined(__APPLE__)
    if (primary_gpu_dev_early != nullptr && (opts_.cpu_moe || opts_.n_cpu_moe > 0)) {
        ggml_backend_buffer_type_t gpu_host_buft = ggml_backend_dev_host_buffer_type(primary_gpu_dev_early);
        if (gpu_host_buft != nullptr) {
            uint64_t avail_ram = 0, total_ram = 0;
            query_system_ram_bytes(avail_ram, total_ram);
            const size_t pin_budget = compute_pinned_arena_budget_bytes(
                opts_.moe_arena_pin_gib, static_cast<size_t>(total_ram), static_cast<size_t>(avail_ram));
            if (pin_budget > 0) {
                moe_offload_buft = gpu_host_buft;
                moe_pinned_host_active_ = true;
                moe_pinned_layers_budget = pin_budget;
            }
        }
    }
#endif
    (void) primary_gpu_dev_early;
    (void) moe_pinned_layers_budget;
    std::vector<std::pair<size_t, ggml_backend_buffer_type_t>> override_specs;
    std::vector<llama_model_tensor_buft_override> tbo_list;
    bool mtp_experts_gpu_resident = false;

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t no_gpu_devs[2] = {cpu_dev, nullptr};

    const bool is_weight_merge = (opts_.weight_merge_sources.size() >= 2);
    is_weight_merge_model_ = is_weight_merge;
    const ModelFormat input_fmt = is_weight_merge ? ModelFormat::Unknown : detect_model_format(model_path);
    std::string actual_gguf_path = model_path;
    std::string resolved_ollama_id;
    bool use_native_safetensors = is_weight_merge;
    bool is_safetensors_origin = false;
    uint64_t virtual_weight_bytes = 0;
    uint64_t virtual_trunk_n_elements = 0;
    uint64_t virtual_trunk_n_bytes = 0;
    std::string chat_template_override;
    ModelSamplingDefaults loaded_sampling_defaults;
    std::string resolved_imatrix_source = "none";
    std::string resolved_sensitivity_profile;
    double resolved_moe_effective_bpw = 0.0;
    size_t imatrix_matched_tensors = 0;
    SafeTensorsImatrixOptions imat_opts;
    imat_opts.imatrix_path = opts_.imatrix_path;
    imat_opts.auto_fetch = opts_.imatrix_auto_fetch;
    imat_opts.moe_target_bpw = opts_.moe_target_bpw;
    imat_opts.sensitivity_profile = opts_.sensitivity_profile;

    if (input_fmt == ModelFormat::OllamaManifest) {
        OllamaManifestInfo mi;
        std::string merr;
        if (!parse_ollama_manifest(model_path, mi, &merr)) {
            throw std::runtime_error("Invalid Ollama manifest '" + model_path + "': " + merr);
        }
        resolved_ollama_id = mi.model_id;
        if (mi.is_gguf) {
            actual_gguf_path = mi.gguf_blob_path;
            chat_template_override = read_small_regular_file(mi.template_blob_path);
            std::string pjson = read_small_regular_file(mi.params_blob_path);
            if (!pjson.empty()) {
                try {
                    apply_sampling_defaults_from_json(JsonValue::parse(pjson), loaded_sampling_defaults);
                } catch (...) {
                }
            }
        } else {
            use_native_safetensors = true;
            is_safetensors_origin = true;
        }
    } else if (input_fmt == ModelFormat::SafeTensors) {
        use_native_safetensors = true;
        is_safetensors_origin = true;
    }

    llama_model_params mparams = llama_model_default_params();
    int32_t req_gpu_layers = (opts_.n_gpu_layers < 0) ? 999 : opts_.n_gpu_layers;
    if (g_gpu_backend_unavailable.load(std::memory_order_relaxed)) {
        req_gpu_layers = 0;
    }

    UmaDenseBudgetRequest uma_budget;
#if defined(__APPLE__)
    if (opts_.n_gpu_layers < 0 && req_gpu_layers > 0) {
        size_t gpu_free = 0;
        size_t gpu_total = 0;
        for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(di);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ggml_backend_dev_memory(dev, &gpu_free, &gpu_total);
                break;
            }
        }
        if (gpu_total > 0) {
            // Query strict swap-free reclaimable RAM (excludes inactive anonymous pages that require swapping).
            uint64_t swap_free_ram = 0;
            {
                uint64_t total_ram = 0;
                size_t sz = sizeof(total_ram);
                ::sysctlbyname("hw.memsize", &total_ram, &sz, nullptr, 0);
                vm_size_t page_sz = 16384;
                ::host_page_size(::mach_host_self(), &page_sz);
                vm_statistics64_data_t vm{};
                mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
                if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                                       reinterpret_cast<host_info64_t>(&vm), &cnt) == KERN_SUCCESS) {
                    const uint64_t anon_pages = (vm.internal_page_count > vm.purgeable_count)
                        ? static_cast<uint64_t>(vm.internal_page_count - vm.purgeable_count)
                        : 0ULL;
                    const uint64_t non_evict_bytes = (anon_pages +
                                                      static_cast<uint64_t>(vm.wire_count) +
                                                      static_cast<uint64_t>(vm.compressor_page_count)) *
                                                     static_cast<uint64_t>(page_sz);
                    swap_free_ram = (total_ram > non_evict_bytes) ? (total_ram - non_evict_bytes) : 0ULL;
                } else {
                    uint64_t avail_ram = 0;
                    query_system_ram_bytes(avail_ram, total_ram);
                    swap_free_ram = avail_ram;
                }
            }
            if (const char* cap_env = std::getenv("PHOLLAMA_UMA_CAP_MIB"); cap_env && cap_env[0] != '\0') {
                const uint64_t cap_mib = std::strtoull(cap_env, nullptr, 10);
                if (cap_mib >= 512) {
                    const uint64_t cap_b = cap_mib * 1024ULL * 1024ULL;
                    const uint64_t cap_avail = (cap_b * 4ULL) / 5ULL;
                    gpu_total = std::min<size_t>(gpu_total, static_cast<size_t>(cap_avail));
                    gpu_free = std::min<size_t>(gpu_free, gpu_total);
                    swap_free_ram = (swap_free_ram > 0) ? std::min(swap_free_ram, cap_avail) : cap_avail;
                }
            }
            uma_budget.enabled = true;
            uma_budget.gpu_working_set_bytes = static_cast<uint64_t>(gpu_total);
            uma_budget.avail_ram_bytes = swap_free_ram;
            uma_budget.context_size = opts_.context_size;
            uma_budget.n_parallel = std::max<uint32_t>(1u, opts_.n_parallel);
            uma_budget.n_batch = (opts_.n_batch > 0) ? opts_.n_batch : 512u;
            uma_budget.type_k = static_cast<uint32_t>(req_type_k);
            uma_budget.type_v = static_cast<uint32_t>(req_type_v);
            if (!opts_.draft_model_path.empty()) {
                uint64_t est_draft_bytes = 0;
                const ModelFormat dfmt = detect_model_format(opts_.draft_model_path);
                if (dfmt == ModelFormat::Gguf) {
                    est_draft_bytes = get_file_size_bytes(opts_.draft_model_path);
                } else {
                    try {
                        est_draft_bytes = probe_model_metadata(opts_.draft_model_path).weight_bytes / 2ULL;
                    } catch (...) {
                    }
                }
                if (est_draft_bytes > 0) {
                    uma_budget.external_reserve_bytes = est_draft_bytes + (384ULL << 20);
                }
            }
        }
    }
#endif

    auto load_model_with_params = [&](const llama_model_params& mp) -> llama_model* {
        if (is_weight_merge) {
            const UmaDenseBudgetRequest* budget_ptr =
                (uma_budget.enabled && mp.n_gpu_layers > 0) ? &uma_budget : nullptr;
            NativeSafeTensorsLoadResult res = load_merged_model_native(
                opts_.weight_merge_sources,
                opts_.weight_merge_weights,
                opts_.weight_merge_method,
                opts_.weight_merge_slerp_t,
                opts_.weight_merge_slerp_t_explicit,
                mp,
                opts_.verbose,
                resolved_moe_quant,
                resolved_dense_quant,
                budget_ptr,
                &imat_opts);
            virtual_weight_bytes = res.total_weight_bytes;
            virtual_trunk_n_elements = res.trunk_n_elements;
            virtual_trunk_n_bytes = res.trunk_n_bytes;
            if (!res.chat_template_override.empty()) {
                chat_template_override = res.chat_template_override;
            }
            loaded_sampling_defaults = res.default_sampling;
            if (!res.resolved_moe_quant.empty()) resolved_moe_quant = res.resolved_moe_quant;
            if (!res.resolved_dense_quant.empty()) resolved_dense_quant = res.resolved_dense_quant;
            if (!res.resolved_imatrix_source.empty()) resolved_imatrix_source = res.resolved_imatrix_source;
            if (!res.resolved_sensitivity_profile.empty()) resolved_sensitivity_profile = res.resolved_sensitivity_profile;
            if (res.resolved_moe_effective_bpw > 0.0) resolved_moe_effective_bpw = res.resolved_moe_effective_bpw;
            imatrix_matched_tensors = res.imatrix_matched_tensors;
            if (res.resolved_gpu_layers >= 0) req_gpu_layers = res.resolved_gpu_layers;
            return res.model;
        }
        if (use_native_safetensors) {
            const UmaDenseBudgetRequest* budget_ptr =
                (uma_budget.enabled && mp.n_gpu_layers > 0) ? &uma_budget : nullptr;
            NativeSafeTensorsLoadResult res = load_safetensors_model_native(
                model_path, mp, opts_.verbose, resolved_moe_quant, resolved_dense_quant, budget_ptr, &imat_opts);
            virtual_weight_bytes = res.total_weight_bytes;
            virtual_trunk_n_elements = res.trunk_n_elements;
            virtual_trunk_n_bytes = res.trunk_n_bytes;
            if (!res.chat_template_override.empty()) {
                chat_template_override = res.chat_template_override;
            }
            loaded_sampling_defaults = res.default_sampling;
            if (!res.resolved_moe_quant.empty()) {
                resolved_moe_quant = res.resolved_moe_quant;
            }
            if (!res.resolved_dense_quant.empty()) {
                resolved_dense_quant = res.resolved_dense_quant;
            }
            if (!res.resolved_imatrix_source.empty()) {
                resolved_imatrix_source = res.resolved_imatrix_source;
            }
            if (!res.resolved_sensitivity_profile.empty()) {
                resolved_sensitivity_profile = res.resolved_sensitivity_profile;
            }
            if (res.resolved_moe_effective_bpw > 0.0) {
                resolved_moe_effective_bpw = res.resolved_moe_effective_bpw;
            }
            imatrix_matched_tensors = res.imatrix_matched_tensors;
            if (res.resolved_gpu_layers >= 0) {
                req_gpu_layers = res.resolved_gpu_layers;
            }
            return res.model;
        }
        return llama_model_load_from_file(actual_gguf_path.c_str(), mp);
    };

    bool disable_mtp_arch = false;
    bool want_dspark_native = false;
    try {
        ModelMetadata pre_meta = is_safetensors_origin
            ? ((input_fmt == ModelFormat::OllamaManifest)
                ? probe_ollama_manifest_metadata(model_path)
                : probe_safetensors_metadata(model_path))
            : probe_model_metadata(actual_gguf_path);
        const ModelChatProfile& pre_profile = get_model_chat_profile(pre_meta.architecture);
        if (pre_profile.disables_builtin_mtp()) {
            disable_mtp_arch = true;
        }
        if (pre_profile.supports_native_dspark_draft()) {
            const char* dis_ds = std::getenv("PHOLLAMA_DISABLE_DSPARK");
            const bool ds_disabled = (dis_ds != nullptr && std::atoi(dis_ds) != 0);
            if (!ds_disabled && opts_.enable_mtp && opts_.draft_model_path.empty() &&
                is_safetensors_origin && safetensors_has_dspark_draft(model_path)) {
                want_dspark_native = true;
            }
        }
    } catch (...) {
    }
    uma_budget.cpu_moe = opts_.cpu_moe;
    uma_budget.n_cpu_moe = opts_.n_cpu_moe;
    uma_budget.load_mtp = opts_.enable_mtp && opts_.draft_model_path.empty() && !disable_mtp_arch;

    if (!use_native_safetensors && uma_budget.enabled && req_gpu_layers > 0) {
        const UmaDenseBudgetResult bres =
            compute_uma_dense_gpu_layers_for_gguf_file(actual_gguf_path, uma_budget);
        if (bres.capped) {
            req_gpu_layers = bres.gpu_layers;
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "[phollama] Dense text weights (%.2f GiB, %.2f GiB GPU-offloadable) exceed Metal/RAM budget "
                         "(budget %.2f GiB from %.2f GiB working set, %.2f GiB avail RAM, %.2f GiB KV, %.2f GiB compute); "
                         "auto-offloading %d/%u blocks%s (%.2f GiB) to GPU (override with --gpu-layers)\n",
                         static_cast<double>(bres.total_text_weight_bytes) / kGiB,
                         static_cast<double>(bres.gpu_offloadable_bytes) / kGiB,
                         static_cast<double>(bres.gpu_budget_bytes) / kGiB,
                         static_cast<double>(uma_budget.gpu_working_set_bytes) / kGiB,
                         static_cast<double>(uma_budget.avail_ram_bytes) / kGiB,
                         static_cast<double>(bres.kv_cache_bytes) / kGiB,
                         static_cast<double>(bres.compute_buffer_bytes) / kGiB,
                         bres.gpu_block_count,
                         bres.total_block_count,
                         (bres.gpu_layers > 0 ? " + output" : ""),
                         static_cast<double>(bres.gpu_weight_bytes) / kGiB);
            std::fflush(stderr);
        }
    }

    mparams.n_gpu_layers = req_gpu_layers;
    std::vector<ggml_backend_dev_t> all_gpus_found;
    GpuRolePlan gpu_role_plan;
    if (req_gpu_layers == 0 && cpu_dev != nullptr) {
        mparams.devices = no_gpu_devs;
    } else if (req_gpu_layers > 0) {
        // Multi-GPU selection and splitting configuration.
        for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(di);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                all_gpus_found.push_back(dev);
            }
        }
        gpu_role_plan = resolve_gpu_role_assignment(
            opts_.prefill_gpu, opts_.decode_gpu, opts_.main_gpu,
            opts_.gpu_indices, static_cast<int32_t>(all_gpus_found.size()));
        if (!gpu_role_plan.note.empty() && !is_quiet_log()) {
            std::fprintf(stderr, "[phollama] %s\n", gpu_role_plan.note.c_str());
        }
        effective_prefill_gpu_ = gpu_role_plan.prefill_gpu;
        effective_decode_gpu_ = gpu_role_plan.decode_gpu;

        if (gpu_role_plan.disaggregated && !is_weight_merge) {
            gpu_devices_storage_.clear();
            gpu_devices_storage_.push_back(all_gpus_found[static_cast<size_t>(gpu_role_plan.decode_gpu)]);
            gpu_devices_storage_.push_back(nullptr);
            mparams.devices = gpu_devices_storage_.data();
            prefill_devices_storage_.clear();
            prefill_devices_storage_.push_back(all_gpus_found[static_cast<size_t>(gpu_role_plan.prefill_gpu)]);
            prefill_devices_storage_.push_back(nullptr);
            active_gpu_count_ = 2;
        } else if (!opts_.gpu_indices.empty()) {
            gpu_devices_storage_.clear();
            for (int32_t idx : opts_.gpu_indices) {
                if (idx >= 0 && static_cast<size_t>(idx) < all_gpus_found.size()) {
                    gpu_devices_storage_.push_back(all_gpus_found[static_cast<size_t>(idx)]);
                }
            }
            if (!gpu_devices_storage_.empty()) {
                active_gpu_count_ = static_cast<int32_t>(gpu_devices_storage_.size());
                gpu_devices_storage_.push_back(nullptr);
                mparams.devices = gpu_devices_storage_.data();
            }
        } else {
            active_gpu_count_ = static_cast<int32_t>(all_gpus_found.size());
        }

        if (opts_.split_mode == "none" || gpu_role_plan.disaggregated) mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
        else if (opts_.split_mode == "row") mparams.split_mode = LLAMA_SPLIT_MODE_ROW;
        else mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;

        if (gpu_role_plan.effective_main_gpu >= 0) {
            mparams.main_gpu = gpu_role_plan.disaggregated ? 0 : gpu_role_plan.effective_main_gpu;
        }

        const size_t n_active_gpus = static_cast<size_t>(std::max<int32_t>(1, active_gpu_count_));
        if (!gpu_role_plan.disaggregated && !opts_.tensor_split.empty()) {
            tensor_split_storage_ = opts_.tensor_split;
            mparams.tensor_split = tensor_split_storage_.data();
        } else if (!gpu_role_plan.disaggregated && !opts_.layer_split_spec.empty() && n_active_gpus > 1) {
            std::vector<float> fracs;
            std::string lerr;
            int32_t est_layers = 0;
            try {
                auto pm = probe_model_metadata(actual_gguf_path);
                if (pm.extra_details.count("block_count")) {
                    est_layers = static_cast<int32_t>(pm.extra_details.at("block_count").as_int(0));
                }
            } catch (...) {
            }
            if (parse_layer_split_spec(opts_.layer_split_spec, est_layers, n_active_gpus, fracs, lerr)) {
                tensor_split_storage_ = std::move(fracs);
                mparams.tensor_split = tensor_split_storage_.data();
            } else {
                std::fprintf(stderr, "[phollama] Warning: %s\n", lerr.c_str());
            }
        }
    }
    if (opts_.cpu_moe) {
        // llama-model-loader already skips NextN MTP layers (e.g. blk.40) unless the pattern names their bid.
        owned_override_patterns_.emplace_back(kMoeExpsRegex);
        override_specs.emplace_back(owned_override_patterns_.size() - 1, moe_offload_buft);
        mtp_experts_gpu_resident = (uma_budget.load_mtp && req_gpu_layers > 0 && !use_native_safetensors);
    } else if (opts_.n_cpu_moe > 0) {
        for (int32_t il = 0; il < opts_.n_cpu_moe; ++il) {
            owned_override_patterns_.push_back("^blk\\." + std::to_string(il) + kMoeExpsRegex);
            override_specs.emplace_back(owned_override_patterns_.size() - 1, moe_offload_buft);
        }
    }
    for (const auto& ov_str : opts_.tensor_buft_overrides) {
        if (ov_str.empty()) continue;
        size_t eq = ov_str.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= ov_str.size()) {
            throw std::runtime_error("Invalid tensor buffer override '" + ov_str + "' (expected <regex>=<buft>)");
        }
        std::string pat = ov_str.substr(0, eq);
        ggml_backend_buffer_type_t buft = resolve_buffer_type_by_name(ov_str.substr(eq + 1));
        owned_override_patterns_.push_back(std::move(pat));
        override_specs.emplace_back(owned_override_patterns_.size() - 1, buft);
    }
    if (!override_specs.empty()) {
        tbo_list.reserve(override_specs.size() + 1);
        for (const auto& [pat_idx, buft] : override_specs) {
            tbo_list.push_back({owned_override_patterns_[pat_idx].c_str(), buft});
        }
        tbo_list.push_back({nullptr, nullptr});
        moe_offload_active_ = true;
    }
    if (!tbo_list.empty()) {
        mparams.tensor_buft_overrides = tbo_list.data();
    }
    if (moe_offload_active_ && opts_.moe_cache_mib != 0) {
        // Prevent ARM64 CPU_REPACK from allocating anonymous RAM buffers for --cpu-moe experts,
        // which would disable llama_moe_cache (it rejects non-host cpu_extra_buft weights).
        mparams.use_extra_bufts = false;
    }
    mparams.load_mode = resolved_load_mode;
    mparams.lazy_mode = resolved_lazy_mode;
    mparams.load_mtp = opts_.enable_mtp && opts_.draft_model_path.empty() && !disable_mtp_arch;
    if (!opts_.verbose) {
        if (!use_native_safetensors) {
            mparams.progress_callback = [](float progress, void*) {
                report_load_progress("loading weights", std::clamp(static_cast<double>(progress), 0.0, 0.95));
                return true;
            };
        } else {
            mparams.progress_callback = [](float, void*) { return true; };
        }
    }

    model_ = load_model_with_params(mparams);
    if (!model_ && moe_pinned_host_active_) {
        // Fallback to pageable CPU buffer if CUDA_Host registration failed or exceeded host limits
        moe_pinned_host_active_ = false;
        for (auto& ov : tbo_list) {
            if (ov.buft == moe_offload_buft) {
                ov.buft = ggml_backend_cpu_buffer_type();
            }
        }
        if (!is_quiet_log()) {
            std::fprintf(stderr, "[phollama] Warning: pinned host MoE allocation failed; retrying with pageable CPU RAM.\n");
        }
        model_ = load_model_with_params(mparams);
    }
    if (!model_ && resolved_load_mode != LLAMA_LOAD_MODE_NONE) {
        // Fallback if Direct I/O or mlock was denied by OS limits
        mparams.load_mode = opts_.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
        mparams.lazy_mode = opts_.use_mmap ? resolved_lazy_mode : LLAMA_LAZY_MODE_OFF;
        model_ = load_model_with_params(mparams);
    }
    if (!model_ && req_gpu_layers > 0) {
        req_gpu_layers = 0;
        mtp_experts_gpu_resident = false;
        mparams.n_gpu_layers = 0;
        mparams.devices = no_gpu_devs;
        model_ = load_model_with_params(mparams);
    }
    if (!model_) {
        throw std::runtime_error("Failed to load model via llama.cpp: " + model_path);
    }

    vocab_ = llama_model_get_vocab(model_);
    if (!vocab_) {
        llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("GGUF model has no vocabulary: " + model_path);
    }

    n_slots_ = std::max<uint32_t>(1u, opts_.n_parallel);
    int32_t train_ctx = llama_model_n_ctx_train(model_);
    n_ctx_train_ = (train_ctx > 0) ? static_cast<uint32_t>(train_ctx) : 4096u;
    uint32_t per_slot_ctx = (opts_.context_size > 0)
                                ? opts_.context_size
                                : std::min<uint32_t>(n_ctx_train_, 8192u);
    if (opts_.context_size == 0 && !vkv_explicit_off && n_ctx_train_ >= 131072u) {
        char arch_buf[64] = {};
        if (llama_model_meta_val_str(model_, "general.architecture", arch_buf, sizeof(arch_buf)) > 0 &&
            std::string_view(arch_buf) == "qwen4exp") {
            per_slot_ctx = std::min<uint32_t>(n_ctx_train_, 131072u);
        }
    }
    if (per_slot_ctx < 32) per_slot_ctx = 32;
    {
        const bool vkv_env_req = vkv_explicit_on || (!vkv_explicit_off && per_slot_ctx >= 65536u);
        set_env_overwrite("PHOLLAMA_KV_VIRTUAL", vkv_env_req ? "1" : "0");
        long_vkv_ctx = (vkv_explicit_on && per_slot_ctx > 4096u) ||
                       (!vkv_explicit_off && per_slot_ctx >= 65536u);
    }

    uint32_t total_ctx = per_slot_ctx * n_slots_;
    n_ctx_max_per_slot_ = per_slot_ctx;
    n_ctx_max_total_ = total_ctx;
    uint32_t target_batch = std::min<uint32_t>(opts_.n_batch > 0 ? opts_.n_batch : 512u, total_ctx);
    if (target_batch < n_slots_) target_batch = n_slots_;
    kv_grow_enabled_ = opts_.kv_grow && (total_ctx > 256u);
    if (kv_grow_enabled_) {
        const uint32_t req_init_total = opts_.kv_grow_init * n_slots_;
        if (req_init_total > 0 && req_init_total < target_batch) {
            target_batch = std::max<uint32_t>(n_slots_, std::min<uint32_t>(req_init_total, 256u));
        }
        total_ctx = compute_kv_grow_initial_ctx(n_ctx_max_total_, target_batch, req_init_total);
    }

    const char* env_l1s = std::getenv("PHOLLAMA_SPEC_L1");
    const bool want_l1_spec = (opts_.moe_cache_mib > 0) &&
                              (env_l1s != nullptr && std::atoi(env_l1s) != 0);
    if (const char* env_l1d = std::getenv("PHOLLAMA_SPEC_L1_DRAFT"); env_l1d != nullptr && *env_l1d != '\0') {
        l1_self_spec_draft_max_ = static_cast<uint32_t>(std::clamp(std::atoi(env_l1d), 1, 28));
    } else {
        l1_self_spec_draft_max_ = 12u;
    }

    auto compute_req_rs_seq = [&](const llama_model* mdl) -> uint32_t {
        if (!mdl) return 0u;
        const bool has_mtp = opts_.enable_mtp && llama_model_n_layer_nextn(mdl) > 0;
        const bool want_spec = has_mtp || want_dspark_native || !opts_.draft_model_path.empty() ||
                               opts_.spec_ngram || want_l1_spec;
        if (!want_spec) return 0u;
        if (!llama_model_is_recurrent(mdl) && !llama_model_is_hybrid(mdl)) return 0u;
        uint32_t rs = std::max<uint32_t>(
            want_l1_spec ? (l1_self_spec_draft_max_ + 2u) : ((!opts_.draft_model_path.empty()) ? 16u : 8u),
            std::min<uint32_t>(32u, opts_.spec_draft_max + 2u));
        if (target_batch <= rs + 1u) {
            rs = (target_batch > 2u) ? (target_batch - 2u) : 0u;
        }
        return rs;
    };

    const std::string model_arch_lower = ascii_lower(get_meta_str(model_, "general.architecture"));
    const bool is_qwen4exp_model = (model_arch_lower == "qwen4exp");
    const bool supports_lm_arch = (is_qwen4exp_model || model_arch_lower == "qwen3moe" ||
                                   model_arch_lower == "qwen35moe" || model_arch_lower == "qwen3next");
    uint64_t avail_ram_lm = 0;
    uint64_t total_ram_lm = 0;
    query_system_ram_bytes(avail_ram_lm, total_ram_lm);
    const uint32_t dflash_lm_cap =
        (total_ram_lm > 0 && total_ram_lm <= 20ULL * 1024ULL * 1024ULL * 1024ULL) ? 2048u : 4096u;
    auto compute_logical_batch = [&](size_t moe_b, uint32_t t_batch, uint32_t t_ctx, uint32_t rs_req) -> uint32_t {
        if ((moe_b > 0 || opts_.cpu_moe) && !want_dspark_native) {
            if (!want_dflash_external) {
                return std::max<uint32_t>(t_batch, std::min<uint32_t>(t_ctx, 8192u));
            }
            if (supports_lm_arch) {
                return std::max<uint32_t>(t_batch, std::min<uint32_t>(t_ctx, dflash_lm_cap));
            }
            return t_batch;
        }
        return (want_dflash_external || want_dspark_native || long_vkv_ctx ||
                (rs_req > 0 && llama_model_n_layer_nextn(model_) > 0))
                   ? t_batch
                   : std::max<uint32_t>(t_batch, std::min<uint32_t>(t_ctx, 32768u));
    };

    uint32_t req_rs_seq = compute_req_rs_seq(model_);
    // Allow logical_batch up to 8192 (2048/4096 with DFlash2 on layer-major archs) when
    // --cpu-moe / moe_cache is active so decode_layer_major streams each layer's experts
    // from NVMe once per long prompt instead of once per ubatch.
    uint32_t logical_batch = compute_logical_batch(opts_.moe_cache_mib, target_batch, total_ctx, req_rs_seq);

    uint32_t optimal_thr = detect_optimal_cpu_threads();
    uint32_t n_thr = (opts_.n_threads > 0) ? opts_.n_threads : optimal_thr;
    // Use P-core optimal count for batch/prefill/speculative verification too so multi-token
    // ubatches never spill onto slow Efficiency cores.
    uint32_t n_thr_batch = (opts_.n_threads > 0) ? opts_.n_threads : optimal_thr;
    effective_threads_ = n_thr;

    size_t req_moe_cache_bytes = opts_.moe_cache_mib * 1024ULL * 1024ULL;
    float clamped_moe_cpu_share = std::clamp(opts_.moe_cache_cpu_share, 0.0f, 1.0f);

    const int32_t model_n_layer = llama_model_n_layer(model_);
    const bool partial_cpu_offload = (req_gpu_layers < model_n_layer);
    prefill_eval_ctx_.engine = this;
    prefill_eval_ctx_.n_layers.store(model_n_layer, std::memory_order_relaxed);

    auto make_ctx_params = [&](uint32_t ctx_sz,
                               uint32_t batch_sz,
                               uint32_t logical_batch_sz,
                               bool fa,
                               bool gpu_offload,
                               ggml_type tk,
                               ggml_type tv,
                               size_t moe_bytes,
                               uint32_t n_rs_seq_req,
                               size_t prefill_swap_bytes = 0) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = ctx_sz;
        cp.n_batch = logical_batch_sz;
        cp.n_ubatch = batch_sz;
        cp.n_seq_max = n_slots_;
        cp.n_outputs_max = std::min<uint32_t>(batch_sz, std::max<uint32_t>(64u, n_slots_ * 16u));
        cp.n_outputs_max_per_seq = cp.n_outputs_max;
        cp.n_threads = static_cast<int32_t>(n_thr);
        cp.n_threads_batch = static_cast<int32_t>(n_thr_batch);
        bool force_fa = fa || ggml_is_quantized(tv) || opts_.kv_streaming;
        cp.flash_attn_type = force_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.type_k = tk;
        cp.type_v = tv;
        cp.moe_cache_size = gpu_offload ? moe_bytes : 0;
        cp.moe_cache_prefill_swap_size = gpu_offload ? prefill_swap_bytes : 0;
        cp.moe_cache_cpu_share = clamped_moe_cpu_share;
        cp.moe_cache_bias = std::clamp(opts_.moe_cache_bias, 0.0f, 5.0f);
        cp.n_rs_seq = n_rs_seq_req;
        cp.no_perf = true;
        cp.offload_kqv = gpu_offload;
        cp.op_offload = gpu_offload;
        cp.kv_unified = true;
        const std::string vkv_mode_cb = ascii_lower(opts_.kv_virtual_mode);
        const bool want_vkv_q_cb =
            !llama_model_is_hybrid(model_) && !llama_model_is_recurrent(model_) &&
            vkv_mode_cb != "off" && vkv_mode_cb != "0" && vkv_mode_cb != "false" &&
            ((vkv_mode_cb == "on" || vkv_mode_cb == "1" || vkv_mode_cb == "true") ||
             (opts_.enable_kvzip_daemon && n_ctx_max_total_ >= 16384u));
        if ((partial_cpu_offload && !opts_.kv_streaming) || want_vkv_q_cb) {
            cp.cb_eval = &LlamaEngine::prefill_eval_callback_trampoline;
            cp.cb_eval_user_data = &prefill_eval_ctx_;
        }
        return cp;
    };

    ggml_type active_tk = req_type_k;
    ggml_type active_tv = req_type_v;
    size_t active_moe_bytes = (req_gpu_layers > 0) ? req_moe_cache_bytes : 0;
    size_t active_prefill_swap_bytes = 0;

    bool is_uma_gpu = false;
#if defined(__APPLE__)
    is_uma_gpu = true;
#else
    if (!query_discrete_gpu_memory(&opts_).has_discrete_gpu) {
        for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(di);
            if (dev) {
                const auto dtype = ggml_backend_dev_type(dev);
                if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    is_uma_gpu = true;
                    break;
                }
            }
        }
    }
#endif
    if (is_uma_gpu && active_moe_bytes > 0) {
        uint64_t avail_ram = 0;
        uint64_t total_ram = 0;
        query_system_ram_bytes(avail_ram, total_ram);
        const size_t os_headroom = std::clamp<size_t>(
            static_cast<size_t>(total_ram / 8ULL),
            1536ULL * 1024ULL * 1024ULL,
            3072ULL * 1024ULL * 1024ULL);
        size_t draft_reserve = 0;
        if (want_dspark_native) {
            draft_reserve = 2560ULL * 1024ULL * 1024ULL;
        } else if (!opts_.draft_model_path.empty()) {
            uint64_t dsz = 0;
            const ModelFormat dfmt = detect_model_format(opts_.draft_model_path);
            if (dfmt == ModelFormat::Gguf) {
                dsz = get_file_size_bytes(opts_.draft_model_path);
            } else {
                try {
                    dsz = probe_model_metadata(opts_.draft_model_path).weight_bytes;
                } catch (...) {
                }
            }
            draft_reserve = std::clamp<size_t>(
                static_cast<size_t>(dsz) + (448ULL * 1024ULL * 1024ULL),
                512ULL * 1024ULL * 1024ULL,
                2560ULL * 1024ULL * 1024ULL);
            if (want_dflash_external && model_ != nullptr) {
                const uint64_t n_embd_df = static_cast<uint64_t>(std::max<int32_t>(0, llama_model_n_embd(model_)));
                const uint64_t n_extract = static_cast<uint64_t>(dflash_extract_layers > 0 ? dflash_extract_layers : 5u);
                const uint64_t layer_inp_dev_b = static_cast<uint64_t>(logical_batch) * n_extract * n_embd_df * sizeof(float);
                draft_reserve += static_cast<size_t>(std::min<uint64_t>(layer_inp_dev_b, 512ULL * 1024ULL * 1024ULL));
            }
        }
        size_t kv_compute_reserve = 512ULL * 1024ULL * 1024ULL;
        uint64_t stationary_b_uma = 0;
        uint64_t prefill_act_b_uma = 0;
        if (model_ != nullptr) {
            uint32_t est_kv_ctx = total_ctx;
            if (long_vkv_ctx) {
                const uint32_t vkv_res_per_slot = std::max<uint32_t>(512u, opts_.kv_virtual_hot_tokens) + 8192u;
                est_kv_ctx = std::min<uint32_t>(total_ctx, vkv_res_per_slot * n_slots_);
            }
            const uint64_t kv_b = llama_model_estimate_memory_bytes(
                model_, est_kv_ctx, target_batch, n_slots_, active_tk, active_tv, req_rs_seq);
            kv_compute_reserve += static_cast<size_t>(std::min<uint64_t>(kv_b, 8ULL * 1024ULL * 1024ULL * 1024ULL));
            if (uma_budget.load_mtp) {
                const uint64_t n_embd_out_mtp = static_cast<uint64_t>(std::max<int32_t>(0, llama_model_n_embd_out(model_)));
                const uint64_t embd_nextn_b = static_cast<uint64_t>(logical_batch) * n_embd_out_mtp * sizeof(float);
                const uint64_t mtp_ctx_b = long_vkv_ctx ? (160ULL * 1024ULL * 1024ULL) : (96ULL * 1024ULL * 1024ULL);
                const uint64_t mtp_lazy_weights_b =
                    (mtp_experts_gpu_resident && mparams.lazy_mode != LLAMA_LAZY_MODE_OFF)
                        ? (static_cast<uint64_t>(std::max<int32_t>(0, llama_model_n_layer_nextn(model_))) *
                           llama_model_max_host_moe_layer_bytes(model_))
                        : 0ULL;
                kv_compute_reserve += static_cast<size_t>(
                    std::min<uint64_t>(embd_nextn_b + mtp_ctx_b + mtp_lazy_weights_b, 1536ULL * 1024ULL * 1024ULL));
            }
            const uint64_t max_host_moe_layer_b = llama_model_max_host_moe_layer_bytes(model_);
            if (max_host_moe_layer_b > 0) {
                const uint64_t stationary_b = max_host_moe_layer_b * 2ULL;
                stationary_b_uma = stationary_b;
                const uint64_t n_embd = static_cast<uint64_t>(std::max<int32_t>(0, llama_model_n_embd(model_)));
                const uint64_t n_embd_out = static_cast<uint64_t>(std::max<int32_t>(0, llama_model_n_embd_out(model_)));
                const llama_vocab* v_est = llama_model_get_vocab(model_);
                const uint64_t n_vocab = v_est
                    ? static_cast<uint64_t>(std::max<int32_t>(0, llama_vocab_n_tokens(v_est)))
                    : 0ULL;
                const uint64_t h_host_b = static_cast<uint64_t>(logical_batch) * n_embd_out * sizeof(float);
                const uint64_t ple_floats_per_tok = is_qwen4exp_model ? 2048ULL : 256ULL;
                const uint64_t ple_host_b = llama_model_has_ple_stream(model_)
                    ? (static_cast<uint64_t>(logical_batch) * ple_floats_per_tok * sizeof(float))
                    : 0ULL;
                const uint64_t prefill_logits_b = static_cast<uint64_t>(target_batch) * n_vocab * sizeof(float);
                const uint64_t prefill_act_b = static_cast<uint64_t>(target_batch) * n_embd * 16ULL * sizeof(float);
                prefill_act_b_uma = prefill_act_b;
                const uint64_t layer_major_reserve_b =
                    stationary_b + h_host_b + ple_host_b + prefill_logits_b + prefill_act_b;
                kv_compute_reserve += static_cast<size_t>(
                    std::min<uint64_t>(layer_major_reserve_b, 8ULL * 1024ULL * 1024ULL * 1024ULL));
            }
            // Reserve for moe_cache_reader::pred_buf[2] (~33 MiB) + pred_workers overhead.
            kv_compute_reserve += 48ULL * 1024ULL * 1024ULL;
        }
        const size_t kReserveBytes    = os_headroom + draft_reserve + kv_compute_reserve;
        const size_t kGpuReserveBytes = (1024ULL * 1024ULL * 1024ULL) + draft_reserve + kv_compute_reserve;
        constexpr size_t kMinCacheBytes = 256ULL * 1024ULL * 1024ULL;
        size_t cap_env_avail = 0;
        size_t cap_gpu_total = 0;
        if (const char* cap_env = std::getenv("PHOLLAMA_UMA_CAP_MIB"); cap_env && cap_env[0] != '\0') {
            const uint64_t cap_mib = std::strtoull(cap_env, nullptr, 10);
            if (cap_mib >= 512) {
                cap_env_avail = static_cast<size_t>(((cap_mib * 1024ULL * 1024ULL) * 4ULL) / 5ULL);
                cap_gpu_total = static_cast<size_t>(((cap_mib * 1024ULL * 1024ULL) * 3ULL) / 4ULL);
            }
        }
        size_t max_gpu_used = 0;
        size_t min_gpu_free_target = std::numeric_limits<size_t>::max();
        for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(di);
            if (!dev) continue;
            const auto dtype = ggml_backend_dev_type(dev);
            if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                size_t free_b = 0;
                size_t total_b = 0;
                ggml_backend_dev_memory(dev, &free_b, &total_b);
                if (total_b > 0) {
                    const size_t gpu_used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                    if (gpu_used_b > max_gpu_used) {
                        max_gpu_used = gpu_used_b;
                    }
                    if (free_b < min_gpu_free_target) {
                        min_gpu_free_target = free_b;
                    }
                }
            }
        }
        if (cap_env_avail > 0) {
            const size_t sim_avail = (cap_env_avail > max_gpu_used)
                ? (cap_env_avail - max_gpu_used)
                : kMinCacheBytes;
            if (avail_ram == 0 || sim_avail < avail_ram) {
                avail_ram = sim_avail;
            }
        }
        if (cap_gpu_total > 0) {
            const size_t cap_gpu_free = (cap_gpu_total > max_gpu_used) ? (cap_gpu_total - max_gpu_used) : 0;
            if (min_gpu_free_target == std::numeric_limits<size_t>::max() || cap_gpu_free < min_gpu_free_target) {
                min_gpu_free_target = cap_gpu_free;
            }
        }
        UmaMoeSafetyClampInput clamp_in;
        clamp_in.active_moe_bytes = active_moe_bytes;
        clamp_in.avail_ram_bytes = avail_ram;
        clamp_in.total_ram_bytes = total_ram;
        clamp_in.max_gpu_used_bytes = max_gpu_used;
        clamp_in.reserve_bytes = kReserveBytes;
        clamp_in.gpu_reserve_bytes = kGpuReserveBytes;
        clamp_in.cap_gpu_total_bytes = cap_gpu_total;
        const size_t safe_cap = compute_uma_moe_cache_safe_cap_bytes(clamp_in);
        const char* env_ps = std::getenv("PHOLLAMA_PREFILL_SWAP");
        const bool allow_prefill_swap = (env_ps == nullptr || std::atoi(env_ps) != 0);
        const uint64_t tg_short_sched_b = std::min<uint64_t>(prefill_act_b_uma, 128ULL * 1024ULL * 1024ULL);
        const uint64_t mtp_decode_b     = uma_budget.load_mtp ? (160ULL * 1024ULL * 1024ULL) : 0ULL;
        const uint64_t pred_decode_b    = 64ULL * 1024ULL * 1024ULL;
        const uint64_t decode_coexist_b = tg_short_sched_b + mtp_decode_b + pred_decode_b;
        const uint64_t net_reclaim_b    = (stationary_b_uma > decode_coexist_b)
            ? (stationary_b_uma - decode_coexist_b)
            : 0ULL;
        if (allow_prefill_swap && net_reclaim_b > 0 && active_moe_bytes > safe_cap) {
            UmaMoeSafetyClampInput decode_in = clamp_in;
            decode_in.reserve_bytes = (decode_in.reserve_bytes > net_reclaim_b)
                ? (decode_in.reserve_bytes - static_cast<size_t>(net_reclaim_b))
                : 0;
            decode_in.gpu_reserve_bytes = (decode_in.gpu_reserve_bytes > net_reclaim_b)
                ? (decode_in.gpu_reserve_bytes - static_cast<size_t>(net_reclaim_b))
                : 0;
            const size_t decode_cap = compute_uma_moe_cache_safe_cap_bytes(decode_in);
            if (decode_cap > safe_cap) {
                active_prefill_swap_bytes = std::min<size_t>(
                    decode_cap - safe_cap, static_cast<size_t>(net_reclaim_b));
            }
        }
        if (active_moe_bytes > safe_cap) {
            std::fprintf(stderr,
                "[phollama] UMA safety clamp: --moe-cache-mib reduced from %llu MiB to %llu MiB resident + %llu MiB prefill_swap (avail %.1f GiB, gpu_free %.1f GiB, reserve %.1f GiB) for zero swap\n",
                (unsigned long long) (active_moe_bytes / (1024ULL * 1024ULL)),
                (unsigned long long) (safe_cap / (1024ULL * 1024ULL)),
                (unsigned long long) (active_prefill_swap_bytes / (1024ULL * 1024ULL)),
                (double) avail_ram / (1024.0 * 1024.0 * 1024.0),
                (min_gpu_free_target != std::numeric_limits<size_t>::max())
                    ? (double) min_gpu_free_target / (1024.0 * 1024.0 * 1024.0)
                    : -1.0,
                (double) kReserveBytes / (1024.0 * 1024.0 * 1024.0));
            active_moe_bytes = safe_cap;
        }
    }

    static const bool user_env_moe_ca = (std::getenv("PHOLLAMA_MOE_CACHE_AWARE") != nullptr);
    if (!user_env_moe_ca) {
        if (opts_.moe_cache_aware && active_moe_bytes > 0) {
#ifdef _WIN32
            _putenv_s("PHOLLAMA_MOE_CACHE_AWARE", "4");
#else
            ::setenv("PHOLLAMA_MOE_CACHE_AWARE", "4", 1);
#endif
        } else {
#ifdef _WIN32
            _putenv_s("PHOLLAMA_MOE_CACHE_AWARE", "");
#else
            ::unsetenv("PHOLLAMA_MOE_CACHE_AWARE");
#endif
        }
    }

    report_load_progress("initializing context", 0.99);

    ctx_ = llama_init_from_model(
        model_,
        make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, req_gpu_layers > 0, active_tk, active_tv, active_moe_bytes, req_rs_seq, active_prefill_swap_bytes));

    if (!ctx_ && active_prefill_swap_bytes > 0) {
        active_prefill_swap_bytes = 0;
        ctx_ = llama_init_from_model(
            model_,
            make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, req_gpu_layers > 0, active_tk, active_tv, active_moe_bytes, req_rs_seq, 0));
    }

    if (!ctx_ && req_rs_seq > 0) {
        req_rs_seq = 0;
        ctx_ = llama_init_from_model(
            model_,
            make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, req_gpu_layers > 0, active_tk, active_tv, active_moe_bytes, 0, 0));
    }

    // Retry with stepped-down MoE VRAM cache sizes before disabling it completely
    if (!ctx_ && active_moe_bytes > 0) {
        active_prefill_swap_bytes = 0;
        constexpr size_t kMinRetryBytes = 256ULL * 1024ULL * 1024ULL;
        constexpr size_t kAlignRetry = 64ULL * 1024ULL * 1024ULL;
        size_t try_moe = (active_moe_bytes / 2ULL) & ~(kAlignRetry - 1ULL);
        while (!ctx_ && try_moe >= kMinRetryBytes) {
            ctx_ = llama_init_from_model(
                model_,
                make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, req_gpu_layers > 0, active_tk, active_tv, try_moe, req_rs_seq));
            if (ctx_) {
                active_moe_bytes = try_moe;
                break;
            }
            if (try_moe == kMinRetryBytes) {
                break;
            }
            size_t next_moe = (try_moe / 2ULL) & ~(kAlignRetry - 1ULL);
            try_moe = (next_moe >= kMinRetryBytes) ? next_moe : kMinRetryBytes;
        }
        if (!ctx_) {
            active_moe_bytes = 0;
            ctx_ = llama_init_from_model(
                model_,
                make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, req_gpu_layers > 0, active_tk, active_tv, 0, req_rs_seq));
        }
    }

    // Retry with F16 KV cache if quantized KV block size doesn't divide model head_dim
    if (!ctx_ && (active_tk != GGML_TYPE_F16 || active_tv != GGML_TYPE_F16)) {
        active_tk = GGML_TYPE_F16;
        active_tv = GGML_TYPE_F16;
        ctx_ = llama_init_from_model(
            model_,
            make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, req_gpu_layers > 0, active_tk, active_tv, active_moe_bytes, req_rs_seq));
    }

    if (!ctx_ && opts_.flash_attn) {
        active_tk = GGML_TYPE_F16;
        active_tv = GGML_TYPE_F16;
        ctx_ = llama_init_from_model(
            model_,
            make_ctx_params(total_ctx, target_batch, logical_batch, false, req_gpu_layers > 0, active_tk, active_tv, 0, req_rs_seq));
    }

    if (!ctx_ && req_gpu_layers > 0) {
        const uint32_t orig_slots = n_slots_;
        const bool backend_missing = g_gpu_backend_unavailable.load(std::memory_order_relaxed);
        auto update_batch_geometry = [&](uint32_t slots) {
            n_slots_ = slots;
            total_ctx = per_slot_ctx * n_slots_;
            target_batch = std::min<uint32_t>(opts_.n_batch > 0 ? opts_.n_batch : 512u, total_ctx);
            if (target_batch < n_slots_) target_batch = n_slots_;
            logical_batch = compute_logical_batch(active_moe_bytes, target_batch, total_ctx, req_rs_seq);
        };

        // Stage 1: try reducing parallel slots on GPU before shedding layers or falling back to CPU
        if (!backend_missing && orig_slots > 1) {
            std::vector<uint32_t> slot_tries;
            if (orig_slots > 2) slot_tries.push_back(orig_slots / 2);
            slot_tries.push_back(1u);
            for (uint32_t try_slots : slot_tries) {
                update_batch_geometry(try_slots);
                active_tk = req_type_k;
                active_tv = req_type_v;
                ctx_ = llama_init_from_model(
                    model_,
                    make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, true, active_tk, active_tv, active_moe_bytes, req_rs_seq));
                if (!ctx_ && (active_tk != GGML_TYPE_F16 || active_tv != GGML_TYPE_F16)) {
                    active_tk = GGML_TYPE_F16;
                    active_tv = GGML_TYPE_F16;
                    ctx_ = llama_init_from_model(
                        model_,
                        make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, true, active_tk, active_tv, active_moe_bytes, req_rs_seq));
                }
                if (ctx_) {
                    if (!is_quiet_log()) {
                        std::fprintf(stderr,
                            "[phollama] WARNING: GPU context allocation failed with --parallel %u; reduced active parallel slots to %u to keep model on GPU.\n",
                            orig_slots, n_slots_);
                    }
                    break;
                }
            }
        }

        // Stage 2: try partial GPU layer offload before full CPU fallback
        if (!ctx_ && !backend_missing && model_ != nullptr) {
            const int32_t model_layers = std::max<int32_t>(1, llama_model_n_layer(model_));
            const int32_t start_gl = std::min<int32_t>(req_gpu_layers, model_layers);
            int32_t prev_gl = -1;
            for (int32_t try_gl : { (start_gl * 3) / 4, start_gl / 2, start_gl / 4 }) {
                if (try_gl <= 0 || try_gl >= start_gl || try_gl == prev_gl) continue;
                prev_gl = try_gl;
                llama_model_free(model_);
                model_ = nullptr;
                mparams.n_gpu_layers = try_gl;
                model_ = load_model_with_params(mparams);
                if (!model_) continue;
                vocab_ = llama_model_get_vocab(model_);
                req_rs_seq = compute_req_rs_seq(model_);
                active_tk = req_type_k;
                active_tv = req_type_v;
                update_batch_geometry(n_slots_);
                ctx_ = llama_init_from_model(
                    model_,
                    make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, true, active_tk, active_tv, 0, req_rs_seq));
                if (!ctx_ && (active_tk != GGML_TYPE_F16 || active_tv != GGML_TYPE_F16)) {
                    active_tk = GGML_TYPE_F16;
                    active_tv = GGML_TYPE_F16;
                    ctx_ = llama_init_from_model(
                        model_,
                        make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, true, active_tk, active_tv, 0, req_rs_seq));
                }
                if (ctx_) {
                    req_gpu_layers = try_gl;
                    active_moe_bytes = 0;
                    if (!is_quiet_log()) {
                        std::fprintf(stderr,
                            "[phollama] WARNING: full GPU context allocation did not fit in VRAM; running with partial GPU offload (%d/%d layers, parallel=%u). Try a smaller --ctx-size or --cache-type-k q8_0 --cache-type-v q8_0 for full GPU offload.\n",
                            try_gl, model_layers, n_slots_);
                    }
                    break;
                }
            }
        }

        // Stage 3: final CPU fallback (does not poison g_gpu_backend_unavailable for later models)
        if (!ctx_) {
            if (model_) {
                llama_model_free(model_);
                model_ = nullptr;
            }
            req_gpu_layers = 0;
            active_moe_bytes = 0;
            active_tk = req_type_k;
            active_tv = req_type_v;
            mparams.n_gpu_layers = 0;
            mparams.devices = no_gpu_devs;
            model_ = load_model_with_params(mparams);
            if (model_) {
                vocab_ = llama_model_get_vocab(model_);
                req_rs_seq = compute_req_rs_seq(model_);
                update_batch_geometry(orig_slots);
                ctx_ = llama_init_from_model(
                    model_,
                    make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, false, active_tk, active_tv, 0, req_rs_seq));
                if (!ctx_ && req_rs_seq > 0) {
                    req_rs_seq = 0;
                    ctx_ = llama_init_from_model(
                        model_,
                        make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, false, active_tk, active_tv, 0, 0));
                }
                if (!ctx_ && (active_tk != GGML_TYPE_F16 || active_tv != GGML_TYPE_F16)) {
                    active_tk = GGML_TYPE_F16;
                    active_tv = GGML_TYPE_F16;
                    ctx_ = llama_init_from_model(
                        model_,
                        make_ctx_params(total_ctx, target_batch, logical_batch, opts_.flash_attn, false, active_tk, active_tv, 0, req_rs_seq));
                }
                if (!ctx_ && opts_.flash_attn) {
                    active_tk = GGML_TYPE_F16;
                    active_tv = GGML_TYPE_F16;
                    ctx_ = llama_init_from_model(
                        model_,
                        make_ctx_params(total_ctx, target_batch, logical_batch, false, false, active_tk, active_tv, 0, req_rs_seq));
                }
                if (ctx_ && !backend_missing && !is_quiet_log()) {
                    std::fprintf(stderr,
                        "[phollama] WARNING: GPU context allocation failed; falling back to CPU (0 GPU layers). Try --parallel 1, a smaller --ctx-size, or fewer --gpu-layers.\n");
                }
            }
        }
    }

    if (!ctx_) {
        if (model_) llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("Failed to create llama_context for model: " + model_path);
    }
    abort_ctx_.global_abort = &abort_requested_;
    abort_ctx_.req_cancel.store(nullptr, std::memory_order_relaxed);
    llama_set_abort_callback(ctx_, &LlamaEngine::abort_callback_trampoline, &abort_ctx_);

    effective_type_k_ = static_cast<int32_t>(active_tk);
    effective_type_v_ = static_cast<int32_t>(active_tv);
    effective_cache_type_k_str_ = ggml_type_name(active_tk);
    effective_cache_type_v_str_ = ggml_type_name(active_tv);
    effective_moe_cache_bytes_ = active_moe_bytes + active_prefill_swap_bytes;
    n_rs_seq_ = llama_n_rs_seq(ctx_);
    supports_partial_seq_rm_ =
        !llama_model_is_recurrent(model_) &&
        !llama_model_is_hybrid(model_) &&
        !llama_model_is_diffusion(model_) &&
        (n_rs_seq_ == 0);
    supports_spec_rollback_ = supports_partial_seq_rm_ || (n_rs_seq_ > 0);
    l1_self_spec_enabled_ = want_l1_spec && supports_spec_rollback_ && llama_has_ext_moe_cache(ctx_);
    if (l1_self_spec_enabled_) {
        std::fprintf(stderr,
                     "[phollama] L1-VRAM self-speculative decoding enabled (max_draft=%u, n_rs_seq=%u)\n",
                     l1_self_spec_draft_max_, n_rs_seq_);
    }

    bool vkv_enabled_ctx = false;
    {
        llama_kv_runtime_stats kvs{};
        if (llama_get_kv_runtime_stats(ctx_, &kvs)) {
            kv_streaming_active_ = kvs.kv_streaming_enabled;
            kv_resident_layers_actual_ = kvs.kv_resident_layers;
            kv_streamed_layers_actual_ = kvs.kv_streamed_layers;
            kv_rot_k_ = kvs.n_rot_k;
            kv_rot_v_ = kvs.n_rot_v;
            kv_grow_events_ = kvs.kv_grow_events;
            vkv_enabled_ctx = kvs.vkv_enabled;
        }
    }

    // Optional built-in MTP self-speculative context sharing model_ weights.
    // When NVMe-VKV is active, bound MTP KV per slot to 32768 tokens so it adds minimal VRAM
    // and gracefully pauses MTP if a session exceeds that window.
    if (opts_.enable_mtp && opts_.draft_model_path.empty() &&
        llama_model_n_layer_nextn(model_) > 0 && supports_spec_rollback_) {
        report_load_progress("initializing MTP", 0.99);
        const uint32_t base_slot_ctx = (n_slots_ > 0) ? std::max<uint32_t>(1u, total_ctx / n_slots_) : total_ctx;
        const uint32_t mtp_slot_ctx = vkv_enabled_ctx
            ? std::min<uint32_t>(base_slot_ctx, 32768u)
            : base_slot_ctx;
        const uint32_t mtp_total_ctx = std::max<uint32_t>(target_batch, mtp_slot_ctx * n_slots_);
        size_t mtp_moe_bytes = 0;
        if (!mtp_experts_gpu_resident) {
            if (llama_has_ext_moe_cache(ctx_)) {
                mtp_moe_bytes = std::min<size_t>(
                    active_moe_bytes > 0 ? active_moe_bytes : (512ULL * 1024ULL * 1024ULL),
                    512ULL * 1024ULL * 1024ULL);
            } else if (active_moe_bytes > 0 && req_gpu_layers <= 0) {
                mtp_moe_bytes = std::min<size_t>(active_moe_bytes, 256ULL * 1024ULL * 1024ULL);
            }
        }
        llama_context_params mcp = make_ctx_params(
            mtp_total_ctx, target_batch, std::min<uint32_t>(logical_batch, 2048u), opts_.flash_attn, req_gpu_layers > 0, active_tk, active_tv, mtp_moe_bytes, 0);
        mcp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        mtp_ctx_ = llama_init_from_model(model_, mcp);
        if (!mtp_ctx_ && req_gpu_layers > 0) {
            llama_context_params mcp_cpu = make_ctx_params(
                mtp_total_ctx, target_batch, std::min<uint32_t>(logical_batch, 2048u), opts_.flash_attn, false, active_tk, active_tv, mtp_moe_bytes, 0);
            mcp_cpu.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            mtp_ctx_ = llama_init_from_model(model_, mcp_cpu);
        }
        if (mtp_ctx_) {
            int32_t out_w = llama_model_n_embd_out(model_);
            mtp_n_embd_ = (out_w > 0) ? static_cast<uint32_t>(out_w) : 0u;
            if (mtp_n_embd_ > 0) {
                mtp_n_ctx_per_slot_ = mtp_slot_ctx;
                llama_set_abort_callback(mtp_ctx_, &LlamaEngine::abort_callback_trampoline, &abort_ctx_);
            } else {
                llama_free(mtp_ctx_);
                mtp_ctx_ = nullptr;
                mtp_n_ctx_per_slot_ = 0u;
            }
        }
    }

    // Optional companion draft GGUF or native DSpark model for speculative decoding
    if (!opts_.draft_model_path.empty() || want_dspark_native) {
        llama_model_params dmparams = llama_model_default_params();
        int32_t d_gpu = (opts_.draft_gpu_layers < 0) ? req_gpu_layers : opts_.draft_gpu_layers;
        if (g_gpu_backend_unavailable.load(std::memory_order_relaxed)) {
            d_gpu = 0;
        }
        dmparams.n_gpu_layers = d_gpu;
        if (d_gpu == 0) dmparams.devices = no_gpu_devs;
        dmparams.load_mode = want_dspark_native ? resolved_load_mode
                                                : (opts_.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE);
        dmparams.lazy_mode = want_dspark_native ? resolved_lazy_mode : LLAMA_LAZY_MODE_OFF;
        if (!opts_.verbose) {
            dmparams.progress_callback = [](float, void*) { return true; };
        }
        if (want_dspark_native) {
            try {
                NativeSafeTensorsLoadResult dres = load_safetensors_dspark_model_native(
                    model_path, dmparams, opts_.verbose, resolved_dense_quant);
                draft_model_ = dres.model;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[phollama] WARNING: native DSpark draft load failed (%s); falling back to normal decode\n",
                             e.what());
                draft_model_ = nullptr;
            }
        } else {
            const ModelFormat dfmt = detect_model_format(opts_.draft_model_path);
            bool draft_is_st = (dfmt == ModelFormat::SafeTensors);
            std::string draft_load_path = opts_.draft_model_path;
            if (dfmt == ModelFormat::OllamaManifest) {
                OllamaManifestInfo dmi;
                std::string derr;
                if (parse_ollama_manifest(opts_.draft_model_path, dmi, &derr)) {
                    if (dmi.is_gguf && !dmi.gguf_blob_path.empty()) {
                        draft_load_path = dmi.gguf_blob_path;
                    } else if (!dmi.is_gguf) {
                        draft_is_st = true;
                    }
                }
            }
            auto load_external_draft = [&]() -> llama_model* {
                if (draft_is_st) {
                    NativeSafeTensorsLoadResult dres = load_safetensors_draft_model_native(
                        draft_load_path, model_path, model_, dmparams, opts_.verbose,
                        resolved_moe_quant, resolved_dense_quant);
                    return dres.model;
                }
                return llama_model_load_from_file(draft_load_path.c_str(), dmparams);
            };
            try {
                draft_model_ = load_external_draft();
            } catch (const std::exception& e) {
                if (d_gpu > 0) {
                    draft_model_ = nullptr;
                } else {
                    llama_free(ctx_);
                    llama_model_free(model_);
                    ctx_ = nullptr;
                    model_ = nullptr;
                    throw std::runtime_error("Failed to load draft model '" + opts_.draft_model_path + "': " + e.what());
                }
            }
            if (!draft_model_ && d_gpu > 0) {
                d_gpu = 0;
                dmparams.n_gpu_layers = 0;
                dmparams.devices = no_gpu_devs;
                try {
                    draft_model_ = load_external_draft();
                } catch (const std::exception& e) {
                    llama_free(ctx_);
                    llama_model_free(model_);
                    ctx_ = nullptr;
                    model_ = nullptr;
                    throw std::runtime_error("Failed to load draft model '" + opts_.draft_model_path + "': " + e.what());
                }
            }
            if (!draft_model_) {
                llama_free(ctx_);
                llama_model_free(model_);
                ctx_ = nullptr;
                model_ = nullptr;
                throw std::runtime_error("Failed to load draft model: " + opts_.draft_model_path);
            }
        }
        if (draft_model_) {
            draft_vocab_ = llama_model_get_vocab(draft_model_);
            if (!draft_vocab_ || llama_vocab_n_tokens(draft_vocab_) != llama_vocab_n_tokens(vocab_)) {
                llama_model_free(draft_model_);
                draft_model_ = nullptr;
                if (!want_dspark_native) {
                    llama_free(ctx_);
                    llama_model_free(model_);
                    ctx_ = nullptr;
                    model_ = nullptr;
                    throw std::runtime_error("Draft model vocabulary size does not match target model: " +
                                             opts_.draft_model_path);
                }
            }
        }
        if (draft_model_) {
            const enum llama_dflash_variant dvar = llama_model_dflash_variant(draft_model_);
            draft_dflash_variant_ = static_cast<int32_t>(dvar);
            draft_is_dspark_ = (dvar == LLAMA_DFLASH_VARIANT_DSPARK);
            draft_is_dflash2_ = (dvar == LLAMA_DFLASH_VARIANT_DFLASH2);
            draft_is_dflash_family_ =
                (dvar == LLAMA_DFLASH_VARIANT_DFLASH ||
                 dvar == LLAMA_DFLASH_VARIANT_DFLASH2 ||
                 dvar == LLAMA_DFLASH_VARIANT_DSPARK);
            int32_t d_train_ctx = llama_model_n_ctx_train(draft_model_);
            uint32_t d_per_slot = std::min<uint32_t>(
                per_slot_ctx,
                (d_train_ctx > 0) ? static_cast<uint32_t>(d_train_ctx) : per_slot_ctx);
            if (vkv_enabled_ctx) {
                d_per_slot = std::min<uint32_t>(d_per_slot, 32768u);
            }
            uint32_t d_total_ctx = d_per_slot * n_slots_;
            draft_n_batch_ = std::min<uint32_t>(target_batch, d_total_ctx);

            size_t req_draft_moe = 0;
            if (draft_is_dspark_ && d_gpu > 0 && active_moe_bytes > 0) {
                if (const char* env_dm = std::getenv("PHOLLAMA_DSPARK_MOE_CACHE_MIB");
                    env_dm != nullptr && *env_dm != '\0') {
                    req_draft_moe = static_cast<size_t>(std::max(0LL, std::strtoll(env_dm, nullptr, 10))) * 1024ULL * 1024ULL;
                } else {
                    const bool large_target_moe = (active_moe_bytes >= (2048ULL << 20));
                    req_draft_moe = large_target_moe
                                        ? (2048ULL * 1024ULL * 1024ULL)
                                        : std::min<size_t>(1024ULL << 20, std::max<size_t>(active_moe_bytes, 64ULL << 20));
#if defined(__APPLE__)
                    req_draft_moe = std::min<size_t>(req_draft_moe, 512ULL * 1024ULL * 1024ULL);
                    uint64_t draft_avail_ram = 0;
                    uint64_t draft_total_ram = 0;
                    query_system_ram_bytes(draft_avail_ram, draft_total_ram);
                    // Target already reserved DSpark dense/compute/cache headroom; keep a 2.0 GiB OS floor
                    // here so draft allocation is not starved by target compute buffers on 32 GiB UMA.
                    const size_t draft_ram_floor = large_target_moe
                                                       ? (2048ULL * 1024ULL * 1024ULL)
                                                       : std::min<size_t>(2048ULL * 1024ULL * 1024ULL,
                                                                          std::max<size_t>(256ULL * 1024ULL * 1024ULL, active_moe_bytes * 2));
                    if (draft_avail_ram > 0) {
                        const size_t ram_cap = (draft_avail_ram > draft_ram_floor)
                                                   ? ((draft_avail_ram - draft_ram_floor) & ~((64ULL << 20) - 1ULL))
                                                   : 0u;
                        req_draft_moe = std::min(req_draft_moe, ram_cap);
                    }
#endif
                    // Reserve headroom for draft KV/sched, cuBLAS handles, and first-prefill workspaces.
                    size_t min_gpu_free = std::numeric_limits<size_t>::max();
                    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
                        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
                        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            size_t free_b = 0;
                            size_t total_b = 0;
                            ggml_backend_dev_memory(dev, &free_b, &total_b);
                            if (total_b > 0 && free_b < min_gpu_free) {
                                min_gpu_free = free_b;
                            }
                        }
                    }
                    if (min_gpu_free != std::numeric_limits<size_t>::max()) {
                        const size_t draft_gpu_headroom = large_target_moe
                                                              ? (896ULL << 20)
                                                              : std::min<size_t>(896ULL << 20,
                                                                                 std::max<size_t>(128ULL << 20, active_moe_bytes * 2));
                        const size_t safe_cap = (min_gpu_free > draft_gpu_headroom)
                                                    ? ((min_gpu_free - draft_gpu_headroom) & ~((64ULL << 20) - 1ULL))
                                                    : 0u;
                        req_draft_moe = std::min(req_draft_moe, safe_cap);
                    }
                }
            }

            auto try_init_draft = [&](size_t moe_sz, bool gpu_on) -> llama_context* {
                llama_context_params dcp = make_ctx_params(
                    d_total_ctx, draft_n_batch_, draft_n_batch_, opts_.flash_attn || gpu_on, gpu_on, GGML_TYPE_F16, GGML_TYPE_F16, moe_sz, 0);
                if (draft_is_dflash_family_) {
                    dcp.ctx_other = ctx_;
                }
                return llama_init_from_model(draft_model_, dcp);
            };

            const bool dspark_requires_moe_cache = (draft_is_dspark_ && llama_has_ext_moe_cache(ctx_));
            if (draft_is_dspark_ && d_gpu > 0) {
                size_t last_tried = static_cast<size_t>(-1);
                for (size_t try_moe : {req_draft_moe, size_t(1536ULL << 20), size_t(1024ULL << 20), size_t(512ULL << 20), size_t(256ULL << 20), size_t(64ULL << 20), size_t(0)}) {
                    if (try_moe > req_draft_moe || try_moe == last_tried) {
                        continue;
                    }
                    if (try_moe == 0 && dspark_requires_moe_cache) {
                        continue;
                    }
                    last_tried = try_moe;
                    draft_ctx_ = try_init_draft(try_moe, true);
                    if (draft_ctx_) {
                        req_draft_moe = try_moe;
                        break;
                    }
                    if (try_moe == 0) break;
                }
            } else {
                draft_ctx_ = try_init_draft(req_draft_moe, d_gpu > 0);
            }
            if (!draft_ctx_ && d_gpu > 0 && !want_dspark_native) {
                draft_ctx_ = try_init_draft(0, false);
                if (!draft_ctx_) {
                    llama_context_params dcp = make_ctx_params(
                        d_total_ctx, draft_n_batch_, draft_n_batch_, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 0, 0);
                    if (draft_is_dflash_family_) {
                        dcp.ctx_other = ctx_;
                    }
                    draft_ctx_ = llama_init_from_model(draft_model_, dcp);
                }
            }
            if (!draft_ctx_) {
                llama_model_free(draft_model_);
                draft_model_ = nullptr;
                draft_is_dspark_ = false;
                draft_is_dflash2_ = false;
                draft_is_dflash_family_ = false;
                draft_dflash_variant_ = static_cast<int32_t>(LLAMA_DFLASH_VARIANT_NONE);
                if (!want_dspark_native) {
                    llama_free(ctx_);
                    llama_model_free(model_);
                    ctx_ = nullptr;
                    model_ = nullptr;
                    throw std::runtime_error("Failed to create draft llama_context for: " + opts_.draft_model_path);
                }
                uint64_t dbg_avail = 0, dbg_total = 0;
                query_system_ram_bytes(dbg_avail, dbg_total);
                size_t dbg_gpu_free = 0;
                for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
                    ggml_backend_dev_t dev = ggml_backend_dev_get(di);
                    if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        size_t fb = 0, tb = 0;
                        ggml_backend_dev_memory(dev, &fb, &tb);
                        if (tb > 0 && (dbg_gpu_free == 0 || fb < dbg_gpu_free)) dbg_gpu_free = fb;
                    }
                }
                std::fprintf(stderr,
                             "[phollama] WARNING: could not allocate DSpark draft context (req_draft_moe=%llu MiB, avail_ram=%.1f GiB, gpu_free=%.1f GiB, requires_moe_cache=%d); continuing without DSpark\n",
                             (unsigned long long) (req_draft_moe / (1024ULL * 1024ULL)),
                             (double) dbg_avail / (1024.0 * 1024.0 * 1024.0),
                             (double) dbg_gpu_free / (1024.0 * 1024.0 * 1024.0),
                             dspark_requires_moe_cache ? 1 : 0);
            } else {
                draft_n_batch_ = std::min(llama_n_batch(draft_ctx_), llama_n_ubatch(draft_ctx_));
                draft_n_ctx_per_slot_ = d_per_slot;
                llama_set_abort_callback(draft_ctx_, &LlamaEngine::abort_callback_trampoline, &abort_ctx_);
                ple_stream_active_ = (model_ != nullptr) && llama_model_has_ple_stream(model_);

                if (draft_is_dflash_family_) {
                    char meta_buf[32] = {};
                    dspark_block_size_ = draft_is_dspark_ ? 5u : 16u;
                    if (llama_model_meta_val_str(draft_model_, "dflash.block_size", meta_buf, sizeof(meta_buf)) >= 0) {
                        int bs = std::atoi(meta_buf);
                        if (bs >= 2) dspark_block_size_ = static_cast<uint32_t>(bs);
                    }
                    if (!draft_is_dspark_ && !opts_.spec_draft_max_explicit) {
                        if (draft_is_dflash2_) {
                            if (is_qwen4exp_model) {
                                opts_.spec_draft_max = 15u;
                            } else {
                                constexpr uint32_t dflash2_cap = 7u;
                                opts_.spec_draft_max = std::min<uint32_t>(dflash2_cap, std::max<uint32_t>(1u, dspark_block_size_ - 1u));
                            }
                        } else if (dspark_block_size_ > 13u) {
                            opts_.spec_draft_max = dspark_block_size_ - 1u;
                        }
                    }
                    dspark_sample_from_anchor_ = draft_is_dspark_;
                    if (draft_is_dspark_ &&
                        llama_model_meta_val_str(draft_model_, "dflash.sample_from_anchor", meta_buf, sizeof(meta_buf)) >= 0) {
                        dspark_sample_from_anchor_ = (std::strcmp(meta_buf, "true") == 0);
                    }
                    dflash_causal_attn_ = false;
                    if (llama_model_meta_val_str(draft_model_, "dflash.attention.causal", meta_buf, sizeof(meta_buf)) >= 0) {
                        dflash_causal_attn_ = (std::strcmp(meta_buf, "true") == 0);
                    }
                    dspark_swa_win_ = 0u;
                    if (draft_is_dspark_) {
                        if (llama_model_meta_val_str(draft_model_, "dflash.attention.sliding_window", meta_buf, sizeof(meta_buf)) >= 0) {
                            int sw = std::atoi(meta_buf);
                            if (sw > 0) dspark_swa_win_ = static_cast<uint32_t>(sw);
                        }
                    } else {
                        const int32_t n_swa_dft = llama_model_n_swa(draft_model_);
                        const bool is_swa_bounded =
                            (n_swa_dft > 1) &&
                            (llama_model_n_layer(draft_model_) == llama_model_n_layer_swa(draft_model_)) &&
                            (draft_is_dflash2_ ||
                             llama_model_meta_val_str(draft_model_, "dflash.hyper_connection.count", nullptr, 0) >= 0);
                        if (is_swa_bounded) {
                            dspark_swa_win_ = static_cast<uint32_t>(n_swa_dft);
                        }
                    }
                    llama_token mask_id = llama_vocab_mask(draft_vocab_);
                    if (mask_id == LLAMA_TOKEN_NULL) {
                        mask_id = llama_vocab_mask(vocab_);
                    }
                    if (mask_id != LLAMA_TOKEN_NULL) {
                        dspark_mask_token_ = mask_id;
                    } else {
                        std::fprintf(stderr, "[phollama] WARNING: DFlash draft model has no mask_token_id; defaulting to %d\n",
                                     dspark_mask_token_);
                    }
                    dspark_n_embd_dec_ = static_cast<uint32_t>(std::max<int32_t>(1, llama_model_n_embd(draft_model_)));
                    dspark_n_embd_tgt_ = static_cast<uint32_t>(std::max<int32_t>(1, llama_model_n_embd(model_)));
                    dflash2_selector_top_k_ = draft_is_dflash2_ ? llama_model_dflash_selector_top_k(draft_model_) : 0;

                    if (draft_is_dspark_) {
                        if (const char* env_pm = std::getenv("PHOLLAMA_DSPARK_PMIN"); env_pm != nullptr && *env_pm != '\0') {
                            dspark_p_min_explicit_ = true;
                            dspark_p_min_ = std::clamp(std::strtof(env_pm, nullptr), 0.0f, 0.99f);
                        } else {
                            dspark_p_min_explicit_ = false;
                            dspark_p_min_ = (moe_offload_active_ || llama_has_ext_moe_cache(ctx_)) ? 0.03f : 0.0f;
                        }
                    } else {
                        if (const char* env_pm = std::getenv("PHOLLAMA_DFLASH_PMIN"); env_pm != nullptr && *env_pm != '\0') {
                            dspark_p_min_explicit_ = true;
                            dspark_p_min_ = std::clamp(std::strtof(env_pm, nullptr), 0.0f, 0.99f);
                        } else {
                            dspark_p_min_explicit_ = false;
                            dspark_p_min_ = (draft_is_dflash2_ && dflash2_selector_top_k_ >= 8)
                                ? ((opts_.hyper_fast || is_muse_glimmer_30b_target(model_path)) ? 0.45f : ((moe_offload_active_ || llama_has_ext_moe_cache(ctx_)) ? 0.50f : 0.35f))
                                : ((moe_offload_active_ || llama_has_ext_moe_cache(ctx_)) ? 0.30f : 0.0f);
                        }
                    }

                    const uint32_t n_tids = llama_model_target_layer_ids_n(draft_model_);
                    const int32_t* tids = llama_model_target_layer_ids(draft_model_);
                    dspark_target_layer_ids_.clear();
                    if (tids != nullptr && n_tids > 0) {
                        dspark_target_layer_ids_.assign(tids, tids + n_tids);
                        for (int32_t lid : dspark_target_layer_ids_) {
                            llama_set_embeddings_layer_inp(ctx_, static_cast<uint32_t>(lid), true);
                        }
                    }
                    char target_feat_buf[64] = {};
                    const bool target_feat_hc_mixed =
                        (llama_model_meta_val_str(draft_model_, "dflash.target_feature", target_feat_buf, sizeof(target_feat_buf)) >= 0) &&
                        (std::strcmp(target_feat_buf, "hc_mixed") == 0);
                    const char* env_hcm = std::getenv("PHOLLAMA_DFLASH_HC_MIXED");
                    const bool use_hc_mixed = (env_hcm != nullptr && *env_hcm != '\0') ? (std::atoi(env_hcm) != 0) : target_feat_hc_mixed;
                    llama_set_embeddings_layer_inp_hc_mixed(ctx_, use_hc_mixed);

                    const bool ascending = !dspark_target_layer_ids_.empty() &&
                        std::adjacent_find(dspark_target_layer_ids_.begin(), dspark_target_layer_ids_.end(),
                                           [](int32_t a, int32_t b) { return a >= b; }) == dspark_target_layer_ids_.end();
                    const char* env_dev = std::getenv("PHOLLAMA_DSPARK_DEV");
                    if (env_dev == nullptr || *env_dev == '\0') {
                        env_dev = std::getenv("LLAMA_DFLASH_DEV");
                    }
                    const bool want_dev = ascending && (env_dev == nullptr || std::atoi(env_dev) != 0);
                    dspark_use_dev_features_ = false;
                    if (want_dev) {
                        llama_set_embeddings_layer_inp_dev(ctx_, true);
                        dspark_use_dev_features_ = llama_supports_embd_row(draft_ctx_);
                        if (!dspark_use_dev_features_) {
                            llama_set_embeddings_layer_inp_dev(ctx_, false);
                        }
                    }
                    // DSpark and DFlash2 read dense unmasked h_nextn rows; DFlash v1 reads logits.
                    const bool nextn_masked = (!draft_is_dspark_ && !draft_is_dflash2_);
                    llama_set_embeddings_nextn(draft_ctx_, true, nextn_masked);
                    llama_set_causal_attn(draft_ctx_, dflash_causal_attn_);
                    if (draft_is_dspark_) {
                        std::fprintf(stderr,
                                     "[phollama] DSpark speculative decoding enabled (block=%u, anchor=%d, swa=%u, dev_feat=%d, p_min=%.2f, moe_cache=%zu MiB)\n",
                                     dspark_block_size_, dspark_sample_from_anchor_ ? 1 : 0,
                                     dspark_swa_win_,
                                     dspark_use_dev_features_ ? 1 : 0, dspark_p_min_,
                                     static_cast<size_t>(req_draft_moe / (1024ULL * 1024ULL)));
                    } else {
                        std::fprintf(stderr,
                                     "[phollama] %s speculative decoding enabled (block=%u, mask=%d, extract=%zu, top_k=%d, causal=%d, dev_feat=%d, p_min=%.2f)\n",
                                     draft_is_dflash2_ ? "DFlash2" : "DFlash",
                                     dspark_block_size_, dspark_mask_token_,
                                     dspark_target_layer_ids_.size(), dflash2_selector_top_k_,
                                     dflash_causal_attn_ ? 1 : 0,
                                     dspark_use_dev_features_ ? 1 : 0, dspark_p_min_);
                    }
                    std::fflush(stderr);
                }
            }
        }
    }

    if (mtp_ctx_) {
        llama_set_embeddings_nextn(ctx_, true, /*masked=*/false);
        llama_set_embeddings_nextn(mtp_ctx_, true, /*masked=*/true);
    }

    if (opts_.warmup) {
        BatchExtGuard warm_batch(ctx_);
        if (warm_batch.batch) {
            llama_token bos = llama_vocab_bos(vocab_);
            llama_token wtok = (bos != LLAMA_TOKEN_NULL) ? bos : 0;
            int32_t bidx = llama_batch_ext_add_token(warm_batch.batch, 0, wtok);
            if (bidx >= 0) {
                llama_pos pos_arr[4] = {0, 0, 0, 0};
                llama_batch_ext_set_pos(warm_batch.batch, bidx, pos_arr);
                llama_batch_ext_set_output_logits(warm_batch.batch, bidx, true);
                (void)llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, warm_batch.batch);
                llama_synchronize(ctx_);
            }
            llama_memory_clear(llama_get_memory(ctx_), true);

            if (draft_is_dflash2_ && draft_ctx_ && dspark_block_size_ >= 8u &&
                n_batch_ >= 8u && n_ctx_total_ >= 8u) {
                for (uint32_t wn : {4u, 8u}) {
                    llama_memory_clear(llama_get_memory(ctx_), true);
                    llama_batch_ext_clear(warm_batch.batch);
                    for (uint32_t i = 0; i < wn; ++i) {
                        int32_t bi = llama_batch_ext_add_token(warm_batch.batch, 0, wtok);
                        if (bi < 0) break;
                        llama_pos pa[4] = {static_cast<llama_pos>(i), static_cast<llama_pos>(i), static_cast<llama_pos>(i), 0};
                        llama_batch_ext_set_pos(warm_batch.batch, bi, pa);
                        llama_batch_ext_set_output_logits(warm_batch.batch, bi, true);
                    }
                    (void)llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, warm_batch.batch);
                    llama_synchronize(ctx_);
                }
                llama_set_verify_tree_parents(ctx_, nullptr, 0);

                BatchExtGuard dwarm(draft_ctx_);
                if (dwarm.batch) {
                    if (dspark_use_dev_features_) {
                        llama_batch_ext_clear(dwarm.batch);
                        int32_t bi = llama_batch_ext_add_embd_row(dwarm.batch, 0, 0);
                        if (bi >= 0) {
                            llama_pos pa[4] = {0, 0, 0, 0};
                            llama_batch_ext_set_pos(dwarm.batch, bi, pa);
                            llama_batch_ext_set_output_logits(dwarm.batch, bi, false);
                            (void)llama_process(draft_ctx_, LLAMA_PROCESS_TYPE_DECODE, dwarm.batch);
                            llama_synchronize(draft_ctx_);
                        }
                    }
                    llama_batch_ext_clear(dwarm.batch);
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const llama_token dt = (i == 0u) ? wtok : dspark_mask_token_;
                        int32_t bi = llama_batch_ext_add_token(dwarm.batch, 0, dt);
                        if (bi < 0) break;
                        llama_pos pa[4] = {static_cast<llama_pos>(i), static_cast<llama_pos>(i), static_cast<llama_pos>(i), 0};
                        llama_batch_ext_set_pos(dwarm.batch, bi, pa);
                        llama_batch_ext_set_output_logits(dwarm.batch, bi, (i >= 1u));
                    }
                    (void)llama_process(draft_ctx_, LLAMA_PROCESS_TYPE_DECODE, dwarm.batch);
                    llama_synchronize(draft_ctx_);
                    llama_memory_clear(llama_get_memory(draft_ctx_), true);
                }
                llama_memory_clear(llama_get_memory(ctx_), true);
            }
        }
    }

    n_ctx_total_ = llama_n_ctx(ctx_);
    uint32_t ctx_seq = llama_n_ctx_seq(ctx_);
    if (kv_grow_enabled_) {
        n_ctx_max_total_ = std::max(n_ctx_max_total_, n_ctx_total_);
        n_ctx_per_slot_ = std::max<uint32_t>(32u, n_ctx_max_per_slot_);
    } else {
        n_ctx_per_slot_ = std::min<uint32_t>(
            (ctx_seq > 0) ? ctx_seq : (n_ctx_total_ / n_slots_),
            std::max<uint32_t>(32u, per_slot_ctx));
    }
    bool dflash_all_layers_in_trunk = !dspark_target_layer_ids_.empty();
    for (int32_t lid : dspark_target_layer_ids_) {
        if (lid < 0 || lid >= llama_model_n_layer(model_)) {
            dflash_all_layers_in_trunk = false;
            break;
        }
    }
    const bool allow_layer_major_dflash =
        draft_is_dflash_family_ && !draft_is_dspark_ && dspark_use_dev_features_ &&
        supports_lm_arch && dflash_all_layers_in_trunk &&
        (moe_offload_active_ || effective_moe_cache_bytes_ > 0) && !partial_cpu_offload;
    const bool allow_layer_major_vkv =
        vkv_enabled_ctx && (moe_offload_active_ || effective_moe_cache_bytes_ > 0) &&
        (!draft_is_dflash_family_ || allow_layer_major_dflash) && !partial_cpu_offload;
    n_batch_ = (((draft_is_dflash_family_ && !allow_layer_major_dflash) || partial_cpu_offload || vkv_enabled_ctx) && !allow_layer_major_vkv)
                   ? std::min(llama_n_batch(ctx_), llama_n_ubatch(ctx_))
                   : llama_n_batch(ctx_);
    n_layer_ = llama_model_n_layer(model_);
    n_embd_ = llama_model_n_embd(model_);
    n_embd_inp_ = llama_model_n_embd_inp(model_);
    if (n_embd_inp_ < n_embd_) n_embd_inp_ = n_embd_;
    {
        const std::string arch_tmp = ascii_lower(get_meta_str(model_, "general.architecture"));
        if (arch_tmp == "gemma3" || arch_tmp == "gemma3n" || arch_tmp == "gemma4" ||
            arch_tmp == "gemma-embedding" || arch_tmp == "gemma-embedding2") {
            soft_embd_scale_ = std::sqrt(static_cast<float>(std::max<int32_t>(1, n_embd_)));
        } else {
            soft_embd_scale_ = 1.0f;
        }
    }
    n_head_ = llama_model_n_head(model_);
    n_head_kv_ = llama_model_n_head_kv_max(model_);
    effective_gpu_layers_ = req_gpu_layers;

    slots_.resize(n_slots_);
    for (uint32_t s = 0; s < n_slots_; ++s) {
        slots_[s].seq_id = static_cast<int32_t>(s);
        if (mtp_n_embd_ > 0) {
            slots_[s].mtp_pending_h.assign(mtp_n_embd_, 0.0f);
        }
    }

    // Reserve virtual Radix Prefix Cache sequence IDs in the unified KV cell bitset
    size_t max_parallel_seqs = llama_max_parallel_sequences();
    size_t radix_first_seq = n_slots_;
    // F8: two internal sequences (scratch + stage) for CacheBlend-style modular KV composition.
    // The context keeps n_seq_max == n_slots_; the unified KV cache accepts any id < LLAMA_MAX_SEQ for
    // state restore and sequence copy/shift, and these ids are never decoded directly.
    if (opts_.enable_prefix_cache && opts_.enable_modular_kv && supports_partial_seq_rm_ &&
        max_parallel_seqs >= static_cast<size_t>(n_slots_) + 2 && llama_memory_can_shift(llama_get_memory(ctx_))) {
        mod_scratch_seq_id_ = static_cast<int32_t>(n_slots_);
        mod_stage_seq_id_ = static_cast<int32_t>(n_slots_ + 1);
        radix_first_seq = static_cast<size_t>(n_slots_) + 2;
    }
    if (opts_.enable_prefix_cache && supports_partial_seq_rm_ && max_parallel_seqs > radix_first_seq) {
        const size_t avail_seqs = max_parallel_seqs - radix_first_seq;
        // F7: reserve up to 8 dedicated sequence IDs for Git-style KV branches (keeping room for Radix cache).
        size_t branch_cap = 0;
        if (avail_seqs >= 12) {
            branch_cap = std::min<size_t>(8u, avail_seqs - std::min<size_t>(avail_seqs / 2, static_cast<size_t>(opts_.radix_cache_sequences)));
        } else if (avail_seqs >= 4) {
            branch_cap = 2u;
        }
        branch_free_seq_ids_.reserve(branch_cap);
        for (size_t b = 0; b < branch_cap; ++b) {
            branch_free_seq_ids_.push_back(static_cast<int32_t>(radix_first_seq + b));
        }
        radix_first_seq += branch_cap;
        if (opts_.radix_cache_sequences > 0 && max_parallel_seqs > radix_first_seq) {
            size_t radix_cap = std::min<size_t>(opts_.radix_cache_sequences, max_parallel_seqs - radix_first_seq);
            free_radix_seq_ids_.reserve(radix_cap);
            for (size_t r = 0; r < radix_cap; ++r) {
                free_radix_seq_ids_.push_back(static_cast<int32_t>(radix_first_seq + r));
            }
        }
    } else if (opts_.enable_prefix_cache && !supports_partial_seq_rm_) {
        uint64_t avail_ram = 0;
        uint64_t total_ram = 0;
        query_system_ram_bytes(avail_ram, total_ram);
        constexpr uint64_t k28GiB = 28ULL * 1024ULL * 1024ULL * 1024ULL;
        constexpr uint64_t k36GiB = 36ULL * 1024ULL * 1024ULL * 1024ULL;
        constexpr size_t kMiB = 1024ULL * 1024ULL;
        const size_t multi_slot_cap = (n_slots_ > 1u) ? (static_cast<size_t>(n_slots_) * 3u) : 4u;
        const size_t multi_slot_budget =
            (n_slots_ > 1u) ? (static_cast<size_t>(n_slots_) * 448ULL * kMiB) : (640ULL * kMiB);
        if (total_ram > 0 && total_ram < k28GiB) {
            hybrid_radix_capacity_ = (n_slots_ > 1u) ? std::min<size_t>(multi_slot_cap, 12u) : 4u;
            hybrid_radix_max_bytes_ = (n_slots_ > 1u) ? (768ULL * kMiB) : (512ULL * kMiB);
        } else if (total_ram > 0 && total_ram <= k36GiB) {
            hybrid_radix_capacity_ = std::min<size_t>(std::max<size_t>(multi_slot_cap, 4u), 16u);
            hybrid_radix_max_bytes_ = (n_slots_ > 1u)
                ? std::max<size_t>(640ULL * kMiB, std::min<size_t>(1920ULL * kMiB, multi_slot_budget))
                : (640ULL * kMiB);
        } else {
            const size_t high_ram_cap = (n_slots_ > 1u) ? (static_cast<size_t>(n_slots_) * 3u) : 4u;
            const size_t base_cap = std::max<size_t>(opts_.radix_cache_sequences, high_ram_cap);
            hybrid_radix_capacity_ = std::min<size_t>(std::max<size_t>(base_cap, 4u), 24u);
            const size_t high_ram_budget = (n_slots_ > 1u)
                ? (static_cast<size_t>(n_slots_) * 768ULL * kMiB)
                : (640ULL * kMiB);
            const size_t ram_cap = (total_ram > 0) ? static_cast<size_t>(total_ram / 16ULL) : (3072ULL * kMiB);
            hybrid_radix_max_bytes_ = (n_slots_ > 1u)
                ? std::max<size_t>(640ULL * kMiB, std::min<size_t>(ram_cap, high_ram_budget))
                : (640ULL * kMiB);
        }
    }

    const char* tmpl = llama_model_chat_template(model_, nullptr);
    if (tmpl != nullptr && tmpl[0] != '\0') {
        chat_template_ = tmpl;
    } else if (!chat_template_override.empty()) {
        chat_template_ = chat_template_override;
    }

    std::string arch = get_meta_str(model_, "general.architecture");
    if (arch.empty()) arch = "llama";
    std::string gname = get_meta_str(model_, "general.name");
    const char* ftype_str = llama_ftype_name(llama_model_ftype(model_));

    metadata_.model_name = !opts_.model_alias.empty()
                               ? opts_.model_alias
                               : (!resolved_ollama_id.empty()
                                      ? resolved_ollama_id
                                      : (!gname.empty() ? gname : filename_stem(model_path)));
    metadata_.architecture = arch;
    metadata_.format = is_weight_merge ? "merged" : (is_safetensors_origin ? "safetensors" : "gguf");
    metadata_.quantization = (ftype_str && ftype_str[0] != '\0') ? ftype_str : (is_safetensors_origin ? "SafeTensors" : "GGUF");
    metadata_.path = model_path;
    metadata_.vocab_size = static_cast<uint32_t>(std::max<int32_t>(0, llama_vocab_n_tokens(vocab_)));
    (void)entity_vocab_tables(vocab_); // F2: precompute per-token byte pieces once
    metadata_.max_context_tokens = n_ctx_per_slot_;
    metadata_.parameter_count = llama_model_n_params(model_);
    uint64_t msize = llama_model_size(model_);
    metadata_.weight_bytes = (msize > 0) ? msize : (is_safetensors_origin ? virtual_weight_bytes : get_file_size_bytes(actual_gguf_path));
    metadata_.is_photon = false;
    metadata_.supports_prefix_cache = opts_.enable_prefix_cache;
    {
        const ModelChatCapabilities caps =
            get_model_chat_profile(arch).detect_tool_capabilities(chat_template_);
        metadata_.tool_call_format = caps.tool_call_format;
        metadata_.uses_xml_tool_calls = caps.uses_xml_tool_calls;
        metadata_.uses_tool_response_tag = caps.uses_tool_response_tag;
        metadata_.chat_template_has_think = chat_template_supports_thinking_prompt(chat_template_);
    }

    auto try_gguf_float = [&](const char* key, bool& has_flag, float& dst, bool require_positive, bool allow_negative) {
        if (has_flag) return;
        std::string s = get_meta_str(model_, key);
        if (s.empty()) return;
        try {
            size_t idx = 0;
            float v = std::stof(s, &idx);
            if (idx == 0 || !std::isfinite(v)) return;
            if (require_positive && v <= 0.0f) return;
            if (!allow_negative && v < 0.0f) return;
            has_flag = true;
            dst = v;
        } catch (...) {
        }
    };
    try_gguf_float("general.sampling.temp", loaded_sampling_defaults.has_temperature, loaded_sampling_defaults.temperature, false, false);
    try_gguf_float("general.sampling.top_p", loaded_sampling_defaults.has_top_p, loaded_sampling_defaults.top_p, false, false);
    if (!loaded_sampling_defaults.has_top_k) {
        std::string s = get_meta_str(model_, "general.sampling.top_k");
        if (!s.empty()) {
            try {
                long long k = std::stoll(s);
                if (k >= 0) {
                    loaded_sampling_defaults.has_top_k = true;
                    loaded_sampling_defaults.top_k = static_cast<uint32_t>(k);
                }
            } catch (...) {
            }
        }
    }
    try_gguf_float("general.sampling.min_p", loaded_sampling_defaults.has_min_p, loaded_sampling_defaults.min_p, false, false);
    try_gguf_float("general.sampling.penalty_repeat", loaded_sampling_defaults.has_repeat_penalty, loaded_sampling_defaults.repeat_penalty, true, false);
    try_gguf_float("general.sampling.penalty_present", loaded_sampling_defaults.has_presence_penalty, loaded_sampling_defaults.presence_penalty, false, true);
    try_gguf_float("general.sampling.penalty_freq", loaded_sampling_defaults.has_frequency_penalty, loaded_sampling_defaults.frequency_penalty, false, true);
    if (is_low_bit_moe_quant(resolved_moe_quant)) {
        apply_low_bit_moe_sampling_guard(loaded_sampling_defaults, resolved_moe_quant);
    } else if ((input_fmt == ModelFormat::OllamaManifest || moe_offload_active_ || llama_has_ext_moe_cache(ctx_)) &&
               loaded_sampling_defaults.has_temperature &&
               loaded_sampling_defaults.temperature >= 0.9f &&
               (!loaded_sampling_defaults.has_repeat_penalty || loaded_sampling_defaults.repeat_penalty == 1.0f) &&
               (!loaded_sampling_defaults.has_presence_penalty || loaded_sampling_defaults.presence_penalty == 0.0f) &&
               (!loaded_sampling_defaults.has_frequency_penalty || loaded_sampling_defaults.frequency_penalty == 0.0f) &&
               (!loaded_sampling_defaults.has_min_p || loaded_sampling_defaults.min_p <= 0.0f)) {
        loaded_sampling_defaults.has_presence_penalty = true;
        loaded_sampling_defaults.presence_penalty = 0.25f;
        loaded_sampling_defaults.has_min_p = true;
        loaded_sampling_defaults.min_p = 0.02f;
    }
    metadata_.default_sampling = loaded_sampling_defaults;

    load_mode_str_ = opts_.load_mode;
    lazy_mode_str_ = opts_.lazy_mode;
    mmap_cache_path_.clear();
    mmap_cache_hit_ = false;

    char desc_buf[256]{};
    llama_model_desc(model_, desc_buf, sizeof(desc_buf));

    JsonObject extra;
    extra["backend"] = "llama.cpp";
    extra["description"] = std::string(desc_buf);
    extra["n_layer"] = static_cast<int64_t>(n_layer_);
    extra["n_embd"] = static_cast<int64_t>(n_embd_);
    extra["n_head"] = static_cast<int64_t>(n_head_);
    extra["n_head_kv"] = static_cast<int64_t>(n_head_kv_);
    extra["n_ctx_train"] = static_cast<int64_t>(n_ctx_train_);
    extra["n_threads"] = static_cast<int64_t>(effective_threads_);
    extra["n_parallel"] = static_cast<int64_t>(n_slots_);
    extra["n_gpu_layers"] = static_cast<int64_t>(effective_gpu_layers_);
    extra["flash_attn"] = opts_.flash_attn;
    extra["prefix_cache"] = opts_.enable_prefix_cache;
    radix_capacity_ = supports_partial_seq_rm_ ? free_radix_seq_ids_.size() : hybrid_radix_capacity_;
    extra["radix_cache_sequences"] = static_cast<int64_t>(radix_capacity_);
    extra["cache_type_k"] = effective_cache_type_k_str_;
    extra["cache_type_v"] = effective_cache_type_v_str_;
    extra["kv_streaming"] = kv_streaming_active_;
    extra["kv_resident_layers"] = static_cast<int64_t>(kv_resident_layers_actual_);
    extra["kv_streamed_layers"] = static_cast<int64_t>(kv_streamed_layers_actual_);
    extra["kv_grow"] = kv_grow_enabled_;
    extra["kv_cur_capacity"] = static_cast<int64_t>(n_ctx_total_);
    extra["kv_max_capacity"] = static_cast<int64_t>(n_ctx_max_total_);
    extra["kv_grow_events"] = static_cast<int64_t>(kv_grow_events_);
    extra["kv_rot_k"] = static_cast<int64_t>(kv_rot_k_);
    extra["kv_rot_v"] = static_cast<int64_t>(kv_rot_v_);
    extra["continuous_batching"] = (n_slots_ > 1);
    extra["gpu_offload_supported"] = llama_supports_gpu_offload();
    extra["spec_ngram"] = opts_.spec_ngram;
    extra["spec_draft_model"] = opts_.draft_model_path;
    extra["spec_draft_max"] = static_cast<int64_t>(opts_.spec_draft_max);
    extra["hyper_fast"] = opts_.hyper_fast;
    extra["mtp_enabled"] = (mtp_ctx_ != nullptr) || draft_is_dflash_family_;
    if (draft_is_dflash_family_) {
        extra["dflash_variant"] = draft_is_dspark_ ? "dspark" : (draft_is_dflash2_ ? "dflash2" : "dflash");
    }
    extra["n_rs_seq"] = static_cast<int64_t>(n_rs_seq_);
    extra["moe_cpu_offload"] = moe_offload_active_;
    extra["moe_cache_mib"] = static_cast<int64_t>(effective_moe_cache_bytes_ / (1024ULL * 1024ULL));
    extra["moe_cache_aware"] = opts_.moe_cache_aware;
    extra["moe_cache_bias"] = static_cast<double>(std::clamp(opts_.moe_cache_bias, 0.0f, 5.0f));
    extra["moe_cache_cpu_share"] = static_cast<double>(clamped_moe_cpu_share);
    extra["moe_quant"] = resolved_moe_quant;
    extra["dense_quant"] = resolved_dense_quant;
    extra["imatrix_source"] = resolved_imatrix_source;
    extra["sensitivity_profile"] = resolved_sensitivity_profile;
    extra["moe_effective_bpw"] = resolved_moe_effective_bpw;
    extra["imatrix_matched_tensors"] = static_cast<int64_t>(imatrix_matched_tensors);
    extra["load_mode"] = load_mode_str_;
    extra["lazy_mode"] = lazy_mode_str_;
    if (!mmap_cache_path_.empty()) {
        extra["mmap_cache_path"] = mmap_cache_path_;
        extra["mmap_cache_hit"] = mmap_cache_hit_;
    }
    if (is_weight_merge) {
        FusionConfig fcfg;
        fcfg.mode = FusionMode::WeightMerge;
        fcfg.alias = metadata_.model_name;
        fcfg.models = opts_.weight_merge_sources;
        fcfg.merge_method = opts_.weight_merge_method;
        fcfg.slerp_t = opts_.weight_merge_slerp_t;
        fcfg.slerp_t_explicit = opts_.weight_merge_slerp_t_explicit;
        fcfg.weights = opts_.weight_merge_weights;
        fcfg.dense_quant = resolved_dense_quant;
        fcfg.moe_quant = resolved_moe_quant;
        extra["fusion"] = fusion_config_to_json(fcfg);
    }
    // Compute stable model fingerprint & initialize persistent disk KV cache
    // NOTE: Must remain invariant across MTP / n_rs_seq settings so existing
    // ~/.cache/phollama/kv/<fp>_*.kvcache files remain 100% compatible.
    {
        const uint64_t fp_param_count =
            (virtual_trunk_n_elements > 0) ? virtual_trunk_n_elements : metadata_.parameter_count;
        const uint64_t fp_weight_bytes =
            (virtual_trunk_n_bytes > 0) ? virtual_trunk_n_bytes : metadata_.weight_bytes;
        uint64_t fp = KvDiskCache::fnv1a64_append(14695981039346656037ULL, metadata_.architecture.data(), metadata_.architecture.size());
        fp = KvDiskCache::fnv1a64_append(fp, metadata_.model_name.data(), metadata_.model_name.size());
        fp = KvDiskCache::fnv1a64_append(fp, &fp_param_count, sizeof(fp_param_count));
        fp = KvDiskCache::fnv1a64_append(fp, &fp_weight_bytes, sizeof(fp_weight_bytes));
        fp = KvDiskCache::fnv1a64_append(fp, &n_layer_, sizeof(n_layer_));
        fp = KvDiskCache::fnv1a64_append(fp, &n_embd_, sizeof(n_embd_));
        fp = KvDiskCache::fnv1a64_append(fp, &n_head_, sizeof(n_head_));
        fp = KvDiskCache::fnv1a64_append(fp, &n_head_kv_, sizeof(n_head_kv_));
        fp = KvDiskCache::fnv1a64_append(fp, &n_ctx_train_, sizeof(n_ctx_train_));
        fp = KvDiskCache::fnv1a64_append(fp, &effective_type_k_, sizeof(effective_type_k_));
        fp = KvDiskCache::fnv1a64_append(fp, &effective_type_v_, sizeof(effective_type_v_));
        fp = KvDiskCache::fnv1a64_append(fp, &metadata_.vocab_size, sizeof(metadata_.vocab_size));
        const uint8_t partial_rm_b = supports_partial_seq_rm_ ? 1 : 0;
        fp = KvDiskCache::fnv1a64_append(fp, &partial_rm_b, sizeof(partial_rm_b));
        if (resolved_moe_quant != "none") {
            const std::string mq_tag = "|moe_quant=" + resolved_moe_quant;
            fp = KvDiskCache::fnv1a64_append(fp, mq_tag.data(), mq_tag.size());
        }
        if (resolved_dense_quant != "none") {
            const std::string dq_tag = "|dense_quant=" + resolved_dense_quant;
            fp = KvDiskCache::fnv1a64_append(fp, dq_tag.data(), dq_tag.size());
        }
        if (is_weight_merge) {
            std::string mtag = "|merge=" + opts_.weight_merge_method + "|t=" + std::to_string(opts_.weight_merge_slerp_t);
            for (const auto& sp : opts_.weight_merge_sources) mtag += "|" + sp;
            for (float w : opts_.weight_merge_weights) mtag += "|" + std::to_string(w);
            fp = KvDiskCache::fnv1a64_append(fp, mtag.data(), mtag.size());
        }
        model_fingerprint_ = fp;

        auto push_unique_tok = [&](int32_t tid) {
            if (tid < 0 || tid == LLAMA_TOKEN_NULL) return;
            if (std::find(turn_end_token_ids_.begin(), turn_end_token_ids_.end(), tid) == turn_end_token_ids_.end()) {
                turn_end_token_ids_.push_back(tid);
            }
        };
        push_unique_tok(llama_vocab_eot(vocab_));
        push_unique_tok(llama_vocab_eos(vocab_));
        for (const char* marker : {"<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|end|>", "<|return|>", "</s>", "<|turn_end|>"}) {
            llama_token tbuf[4];
            int32_t tn = llama_tokenize(vocab_, marker, static_cast<int32_t>(std::strlen(marker)), tbuf, 4, false, true);
            if (tn == 1) {
                push_unique_tok(tbuf[0]);
            }
        }
        {
            llama_token nbuf[4];
            int32_t nn = llama_tokenize(vocab_, "\n", 1, nbuf, 4, false, false);
            if (nn == 1) {
                newline_token_id_ = nbuf[0];
            }
        }
        {
            llama_token tbuf[4];
            int32_t tn = llama_tokenize(vocab_, "<think>", 7, tbuf, 4, false, true);
            if (tn == 1) {
                think_token_id_ = tbuf[0];
            } else {
                tn = llama_tokenize(vocab_, "[THINK]", 7, tbuf, 4, false, true);
                if (tn == 1) {
                    think_token_id_ = tbuf[0];
                }
            }
            if (!is_harmony_chat_template(chat_template_)) {
                const std::string_view close_tag = get_model_chat_profile(metadata_.architecture).close_think_tag();
                if (!close_tag.empty()) {
                    llama_token cbuf[4];
                    int32_t cn = llama_tokenize(vocab_, close_tag.data(), static_cast<int32_t>(close_tag.size()),
                                                cbuf, 4, false, true);
                    if (cn == 1 && cbuf[0] != LLAMA_TOKEN_NULL && !llama_vocab_is_eog(vocab_, cbuf[0])) {
                        close_think_token_id_ = cbuf[0];
                    }
                }
            }
        }

        if (opts_.enable_prefix_cache && opts_.persist_kv_cache && opts_.kv_cache_max_mib > 0) {
            std::string dir = opts_.kv_cache_dir.empty() ? KvDiskCache::default_cache_dir() : opts_.kv_cache_dir;
            size_t max_bytes = opts_.kv_cache_max_mib * 1024ULL * 1024ULL;
            kv_disk_cache_ = std::make_unique<KvDiskCache>(dir, model_fingerprint_, max_bytes);
            kv_writer_thread_ = std::thread(&LlamaEngine::kv_writer_loop, this);
        }
        extra["persist_kv_cache"] = (kv_disk_cache_ != nullptr);
        if (kv_disk_cache_) {
            extra["kv_cache_dir"] = kv_disk_cache_->cache_dir();
        }

        // Active long-context KV / session spill store
        if (!opts_.kv_spill_dir.empty() && opts_.kv_spill_max_mib > 0) {
            kv_spill_store_ = std::make_unique<KvSpillStore>(
                opts_.kv_spill_dir, model_fingerprint_, opts_.kv_spill_max_mib * 1024ULL * 1024ULL);
            extra["kv_spill_dir"] = opts_.kv_spill_dir;
        }

        // MoE co-activation tracker (.phca persistence + hot-path callback wiring + cold-start seeding)
        if (opts_.moe_coactivation_prefetch &&
            (moe_offload_active_ || effective_moe_cache_bytes_ > 0 || llama_has_ext_moe_cache(ctx_))) {
            coactivation_tracker_ = std::make_unique<MoeCoactivationTracker>();
            if (!opts_.moe_coactivation_path.empty()) {
                coactivation_tracker_->load_from_file(opts_.moe_coactivation_path);
            }
            llama_moe_coactivation_callbacks cbs{};
            cbs.on_layer_selection = [](int32_t layer, const int32_t* ids, size_t n_ids, int32_t n_used, void* ud) {
                if (layer < 0 || !ud) return;
                static_cast<MoeCoactivationTracker*>(ud)->record_layer_selection_batch(
                    static_cast<uint32_t>(layer), ids, n_ids, n_used);
            };
            cbs.predict_experts = [](int32_t /*prev_layer*/, int32_t next_layer,
                                     const int32_t* prev_ids, size_t n_prev_ids,
                                     int32_t* out_experts, size_t max_out, void* ud) -> size_t {
                if (next_layer < 0 || !prev_ids || !out_experts || max_out == 0 || !ud) return 0;
                std::vector<uint32_t> prev;
                prev.reserve(std::min<size_t>(n_prev_ids, 64u));
                for (size_t i = 0; i < n_prev_ids && prev.size() < 64u; ++i) {
                    if (prev_ids[i] >= 0) prev.push_back(static_cast<uint32_t>(prev_ids[i]));
                }
                auto preds = static_cast<MoeCoactivationTracker*>(ud)->predict_next_layer(
                    static_cast<uint32_t>(next_layer), prev, max_out);
                for (size_t i = 0; i < preds.size() && i < max_out; ++i) {
                    out_experts[i] = static_cast<int32_t>(preds[i]);
                }
                return std::min(preds.size(), max_out);
            };
            cbs.seed_hot_experts = [](int32_t layer, int32_t* out_experts, size_t max_out, void* ud) -> size_t {
                if (layer < 0 || !out_experts || max_out == 0 || !ud) return 0;
                auto hot = static_cast<MoeCoactivationTracker*>(ud)->seed_hot_experts(
                    static_cast<uint32_t>(layer), max_out);
                for (size_t i = 0; i < hot.size() && i < max_out; ++i) {
                    out_experts[i] = static_cast<int32_t>(hot[i]);
                }
                return std::min(hot.size(), max_out);
            };
            cbs.user_data = coactivation_tracker_.get();
            llama_set_moe_coactivation_callbacks(ctx_, &cbs);
            if (coactivation_tracker_->total_observations() > 0) {
                moe_coactivation_seeded_ = llama_moe_cache_seed_from_coactivation(ctx_);
            }
        }

        // Phase 2 & 3: Tiered Virtual KV (NVMe-VKV) store + callback wiring.
        {
            const std::string vkv_mode = ascii_lower(opts_.kv_virtual_mode);
            llama_kv_runtime_stats kvs_probe{};
            const bool has_stats = llama_get_kv_runtime_stats(ctx_, &kvs_probe);
            const bool qsa_vkv_on = has_stats && kvs_probe.vkv_enabled;
            const bool explicit_on = (vkv_mode == "on" || vkv_mode == "1" || vkv_mode == "true");
            const bool want_box_vkv = (!qsa_vkv_on && vkv_mode != "off" && vkv_mode != "0" && vkv_mode != "false" &&
                                       (explicit_on || (opts_.enable_kvzip_daemon && n_ctx_max_total_ >= 16384u)));
            if (qsa_vkv_on || want_box_vkv) {
                uint32_t meta_hd_k = 0;
                uint32_t meta_hd_v = 0;
                if (!qsa_vkv_on) {
                    char arch_buf[64] = {};
                    if (llama_model_meta_val_str(model_, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
                        char key_buf[128] = {};
                        char val_buf[64] = {};
                        std::snprintf(key_buf, sizeof(key_buf), "%s.attention.key_length", arch_buf);
                        if (llama_model_meta_val_str(model_, key_buf, val_buf, sizeof(val_buf)) > 0) {
                            const unsigned long v = std::strtoul(val_buf, nullptr, 10);
                            if (v > 0 && v <= 4096ul) meta_hd_k = static_cast<uint32_t>(v);
                        }
                        val_buf[0] = '\0';
                        std::snprintf(key_buf, sizeof(key_buf), "%s.attention.value_length", arch_buf);
                        if (llama_model_meta_val_str(model_, key_buf, val_buf, sizeof(val_buf)) > 0) {
                            const unsigned long v = std::strtoul(val_buf, nullptr, 10);
                            if (v > 0 && v <= 4096ul) meta_hd_v = static_cast<uint32_t>(v);
                        }
                    }
                }
                const uint32_t fallback_hd =
                    (n_head_ > 0 && n_embd_ > 0) ? static_cast<uint32_t>(n_embd_ / n_head_) : 64u;
                const uint32_t hd_k = (qsa_vkv_on && kvs_probe.vkv_head_dim_k > 0)
                                          ? kvs_probe.vkv_head_dim_k
                                          : (meta_hd_k > 0 ? meta_hd_k : fallback_hd);
                const uint32_t hd_v = (qsa_vkv_on && kvs_probe.vkv_head_dim_v > 0)
                                          ? kvs_probe.vkv_head_dim_v
                                          : (meta_hd_v > 0 ? meta_hd_v : hd_k);
                const uint32_t n_kv = (qsa_vkv_on && kvs_probe.vkv_n_head_kv > 0)
                                          ? kvs_probe.vkv_n_head_kv
                                          : static_cast<uint32_t>(std::max<int32_t>(1, n_head_kv_));
                VkvStoreConfig vcfg;
                vcfg.dir = !opts_.kv_virtual_dir.empty()
                               ? opts_.kv_virtual_dir
                               : (default_user_cache_root() + "/vkv");
                vcfg.model_fingerprint = model_fingerprint_;
                vcfg.max_bytes = static_cast<uint64_t>(opts_.kv_virtual_max_mib) * 1024ULL * 1024ULL;
                vcfg.n_layers = static_cast<uint32_t>(std::max<int32_t>(1, n_layer_));
                vcfg.n_head_kv = n_kv;
                vcfg.head_dim_k = hd_k;
                vcfg.head_dim_v = hd_v;
                VkvQuantType qt = VkvQuantType::Hq4_0;
                (void)parse_vkv_quant_type(opts_.kv_virtual_quant, qt);
                vcfg.quant = qt;
                // llama.cpp already applies Walsh-Hadamard rotation to quantized K/V when n_rot > 0.
                // Avoid double-rotating (H(H(x)) = x) which cancels rotation prior to 4-bit quantization.
                const bool llama_rotated_kv = (kvs_probe.n_rot_k > 0 || kvs_probe.n_rot_v > 0);
                vcfg.hadamard_enabled =
                    (qt == VkvQuantType::Hq4_0 || qt == VkvQuantType::AsymQ8K_Q4V) && !llama_rotated_kv;
                vcfg.persistent = false;
                vcfg.check_disk_guard = true;
                if (qsa_vkv_on) {
                    vcfg.index_kind = VkvIndexKind::QsaPooledKey;
                    vcfg.block_tokens = (kvs_probe.vkv_block_tokens > 0) ? kvs_probe.vkv_block_tokens : 4u;
                    vcfg.idx_dim = (kvs_probe.vkv_idx_dim > 0) ? kvs_probe.vkv_idx_dim : 128u;
                } else {
                    vcfg.index_kind = VkvIndexKind::HierarchicalBox;
                    vcfg.block_tokens = 16;
                    vcfg.superbox_fanout = 16;
                }
                auto store = std::make_shared<NvmeKvStore>(vcfg);
                std::string verr;
                if (store->open(&verr)) {
                    nvme_kv_store_ = store;
                    kv_virtual_active_ = true;
                    kv_virtual_is_qsa_ = qsa_vkv_on;

                    if (qsa_vkv_on) {
                        if (kvs_probe.kv_vram_bytes > 0) {
                            vkv_gpu_bytes_actual_ = static_cast<size_t>(kvs_probe.kv_vram_bytes);
                        } else {
                            const size_t phys_cells = static_cast<size_t>(kvs_probe.vkv_ws_cells) +
                                                      static_cast<size_t>(kvs_probe.vkv_hot_cells) + 1024u;
                            const size_t row_k = ggml_row_size(static_cast<ggml_type>(effective_type_k_),
                                                               static_cast<int64_t>(vcfg.n_head_kv) * vcfg.head_dim_k);
                            const size_t row_v = ggml_row_size(static_cast<ggml_type>(effective_type_v_),
                                                               static_cast<int64_t>(vcfg.n_head_kv) * vcfg.head_dim_v);
                            vkv_gpu_bytes_actual_ = phys_cells * static_cast<size_t>(std::max<int32_t>(1, n_layer_)) * (row_k + row_v);
                        }
                        auto to_vkv_fmt = [](int32_t gtype) -> VkvGpuKvFormat {
                            if (gtype == GGML_TYPE_F32)  return VkvGpuKvFormat::F32;
                            if (gtype == GGML_TYPE_F16)  return VkvGpuKvFormat::F16;
                            if (gtype == GGML_TYPE_Q4_0) return VkvGpuKvFormat::Q4_0;
                            return VkvGpuKvFormat::Q8_0;
                        };
                        VkvSessionManager::Config sm_cfg;
                        sm_cfg.tracker_cfg = VkvWorkingSetTracker::Config{opts_.kv_virtual_jaccard, 64u, 16u};
                        sm_cfg.gpu_type_k = to_vkv_fmt(effective_type_k_);
                        sm_cfg.gpu_type_v = to_vkv_fmt(effective_type_v_);
                        sm_cfg.n_head_kv = vcfg.n_head_kv;
                        sm_cfg.head_dim_k = vcfg.head_dim_k;
                        sm_cfg.head_dim_v = vcfg.head_dim_v;
                        sm_cfg.block_tokens = vcfg.block_tokens;
                        sm_cfg.max_prefetch_workers = std::clamp<size_t>(n_slots_, 1u, 16u);
                        vkv_session_ = std::make_unique<VkvSessionManager>(store, sm_cfg);

                        llama_vkv_callbacks vcbs{};
                        vcbs.append_cold_block = [](int32_t layer, llama_seq_id seq_id, llama_pos start_pos,
                                                    uint32_t n_valid, const void* k_bytes, size_t k_nbytes,
                                                    const void* v_bytes, size_t v_nbytes,
                                                    const float* pooled_idx_f32, uint32_t idx_dim,
                                                    uint64_t* out_phys_id, void* ud) -> bool {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (!sm || !sm->store() || layer < 0 || seq_id < 0) return false;
                            (void)idx_dim;
                            const auto& mcfg = sm->config();
                            const size_t n_rows = static_cast<size_t>(mcfg.block_tokens);
                            const size_t k_elems_row = static_cast<size_t>(mcfg.n_head_kv) * mcfg.head_dim_k;
                            const size_t v_elems_row = static_cast<size_t>(mcfg.n_head_kv) * mcfg.head_dim_v;
                            auto to_ggml = [](VkvGpuKvFormat f) -> ggml_type {
                                if (f == VkvGpuKvFormat::F32)  return GGML_TYPE_F32;
                                if (f == VkvGpuKvFormat::F16)  return GGML_TYPE_F16;
                                if (f == VkvGpuKvFormat::Q4_0) return GGML_TYPE_Q4_0;
                                return GGML_TYPE_Q8_0;
                            };
                            const ggml_type gk = to_ggml(mcfg.gpu_type_k);
                            const ggml_type gv = to_ggml(mcfg.gpu_type_v);
                            const size_t k_row_b = ggml_row_size(gk, static_cast<int64_t>(k_elems_row));
                            const size_t v_row_b = ggml_row_size(gv, static_cast<int64_t>(v_elems_row));
                            if (k_nbytes < k_row_b * n_rows || v_nbytes < v_row_b * n_rows) return false;

                            const auto& scfg = sm->store()->config();
                            if (!scfg.hadamard_enabled &&
                                scfg.quant == VkvQuantType::Q8_0 &&
                                gk == GGML_TYPE_Q8_0 &&
                                gv == GGML_TYPE_Q8_0 &&
                                (mcfg.head_dim_k % 32u) == 0u &&
                                (mcfg.head_dim_v % 32u) == 0u) {
                                return sm->store()->append_block_raw(
                                    static_cast<uint32_t>(seq_id), static_cast<uint32_t>(layer),
                                    start_pos, n_valid,
                                    k_bytes, k_row_b * n_rows,
                                    v_bytes, v_row_b * n_rows,
                                    pooled_idx_f32, nullptr, nullptr, out_phys_id);
                            }

                            std::vector<float> kf(n_rows * k_elems_row, 0.0f);
                            std::vector<float> vf(n_rows * v_elems_row, 0.0f);
                            auto unpack = [](const uint8_t* src, ggml_type gtype, size_t n, float* dst) {
                                if (gtype == GGML_TYPE_F32) {
                                    std::memcpy(dst, src, n * sizeof(float));
                                } else if (gtype == GGML_TYPE_F16) {
                                    const auto* h = reinterpret_cast<const ggml_fp16_t*>(src);
                                    for (size_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(h[i]);
                                } else if (gtype == GGML_TYPE_Q8_0) {
                                    vkv_dequantize_q8_0(src, n, dst);
                                } else if (gtype == GGML_TYPE_Q4_0) {
                                    vkv_dequantize_q4_0(src, n, dst);
                                }
                            };
                            for (size_t t = 0; t < n_rows; ++t) {
                                unpack(static_cast<const uint8_t*>(k_bytes) + t * k_row_b, gk, k_elems_row, kf.data() + t * k_elems_row);
                                unpack(static_cast<const uint8_t*>(v_bytes) + t * v_row_b, gv, v_elems_row, vf.data() + t * v_elems_row);
                            }
                            return sm->store()->append_block_f32(
                                static_cast<uint32_t>(seq_id), static_cast<uint32_t>(layer),
                                start_pos, n_valid, kf.data(), vf.data(), pooled_idx_f32, nullptr, out_phys_id);
                        };
                        vcbs.on_seed_ws_slot = [](int32_t layer, llama_seq_id seq_id,
                                                  uint32_t slot, uint64_t phys_id,
                                                  uint32_t max_ws_blocks, void* ud) {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (!sm || layer < 0 || seq_id < 0) return;
                            sm->seed_ws_slot(static_cast<uint32_t>(seq_id),
                                             static_cast<uint32_t>(layer),
                                             slot, phys_id, max_ws_blocks);
                        };
                        vcbs.score_and_fetch = [](int32_t layer, llama_seq_id seq_id, const float* q_idx_f32,
                                                  uint32_t n_idx_heads, uint32_t n_tokens, uint32_t idx_dim,
                                                  uint32_t demand_blocks, uint32_t max_ws_blocks,
                                                  bool /*is_decode_single*/,
                                                  uint32_t* out_active_slots, bool* out_reused,
                                                  void* out_k_slot_bufs, size_t k_block_bytes,
                                                  void* out_v_slot_bufs, size_t v_block_bytes,
                                                  float* out_pooled_slot_bufs, uint32_t* out_delta_slot_indices,
                                                  uint32_t* out_n_delta, void* ud) -> bool {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (!sm || layer < 0 || seq_id < 0) return false;
                            return sm->score_and_fetch_sync(
                                static_cast<uint32_t>(layer), static_cast<uint32_t>(seq_id),
                                q_idx_f32, n_idx_heads, n_tokens, idx_dim,
                                demand_blocks, max_ws_blocks,
                                out_active_slots, out_reused,
                                out_k_slot_bufs, k_block_bytes,
                                out_v_slot_bufs, v_block_bytes,
                                out_pooled_slot_bufs, out_delta_slot_indices, out_n_delta);
                        };
                        vcbs.on_seq_fork = [](llama_seq_id src, llama_seq_id dst, void* ud) {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (sm && src >= 0 && dst >= 0) {
                                (void)sm->fork_sequence(static_cast<uint32_t>(src), static_cast<uint32_t>(dst));
                            }
                        };
                        vcbs.on_seq_rm = [](llama_seq_id seq_id, llama_pos p0, llama_pos p1, void* ud) {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (sm) {
                                sm->remove_sequence(static_cast<int64_t>(seq_id), static_cast<int64_t>(p0), static_cast<int64_t>(p1));
                            }
                        };
                        vcbs.on_seq_keep = [](llama_seq_id seq_id, void* ud) {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (sm) {
                                sm->keep_only_sequence(static_cast<int64_t>(seq_id));
                            }
                        };
                        vcbs.on_clear = [](void* ud) {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (sm) {
                                sm->clear_live_sequences();
                            }
                        };
                        vcbs.get_stats = [](llama_kv_runtime_stats* out, void* ud) {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (!sm || !sm->store() || !out) return;
                            const auto st = sm->store()->stats();
                            out->vkv_nvme_bytes = st.active_bytes;
                            out->vkv_refresh_hits = st.refresh_hits;
                            out->vkv_refresh_misses = st.refresh_misses;
                            out->vkv_pread_blocks = st.pread_blocks;
                            out->vkv_pread_us = st.pread_us;
                        };
                        vcbs.prefetch_submit = [](llama_seq_id seq_id,
                                                  const int32_t* layers,
                                                  uint32_t n_layers,
                                                  const float* q_idx_all_f32,
                                                  uint32_t n_idx_heads,
                                                  uint32_t idx_dim,
                                                  uint32_t demand_blocks,
                                                  uint32_t max_ws_blocks,
                                                  size_t k_block_bytes,
                                                  size_t v_block_bytes,
                                                  void* ud) -> bool {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (!sm || seq_id < 0) return false;
                            return sm->submit_prefetch(
                                static_cast<uint32_t>(seq_id), layers, n_layers,
                                q_idx_all_f32, n_idx_heads, idx_dim,
                                demand_blocks, max_ws_blocks, k_block_bytes, v_block_bytes);
                        };
                        vcbs.prefetch_commit = [](llama_seq_id expected_seq_id,
                                                  void (*on_batch_ready)(
                                                      const void* flat_kv_buf,
                                                      const llama_vkv_staged_layer* layers,
                                                      uint32_t n_layers,
                                                      void* upload_ctx),
                                                  void* upload_ctx,
                                                  void* ud) -> bool {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (!sm || expected_seq_id < 0) return false;
                            VkvPrefetchStagedBatch batch;
                            if (!sm->commit_prefetch(static_cast<uint32_t>(expected_seq_id), batch)) {
                                return false;
                            }
                            if (on_batch_ready) {
                                std::vector<llama_vkv_staged_layer> views;
                                views.reserve(batch.layers.size());
                                for (const auto& ls : batch.layers) {
                                    if (ls.n_delta == 0u) continue;
                                    llama_vkv_staged_layer v{};
                                    v.layer = ls.layer;
                                    v.n_delta = ls.n_delta;
                                    v.delta_slot_indices = ls.delta_slot_indices.data();
                                    v.k_slot_bufs = batch.flat_kv_buf.data() + ls.k_buf_offset;
                                    v.k_block_bytes = ls.k_block_bytes;
                                    v.v_slot_bufs = batch.flat_kv_buf.data() + ls.v_buf_offset;
                                    v.v_block_bytes = ls.v_block_bytes;
                                    v.pooled_slot_bufs = ls.pooled_slot_bufs.data();
                                    v.idx_dim = ls.idx_dim;
                                    v.k_data_offset = ls.k_buf_offset;
                                    v.v_data_offset = ls.v_buf_offset;
                                    views.push_back(v);
                                }
                                if (!views.empty()) {
                                    on_batch_ready(batch.flat_kv_buf.data(), views.data(),
                                                   static_cast<uint32_t>(views.size()), upload_ctx);
                                }
                            }
                            sm->recycle_buffer(std::move(batch.flat_kv_buf));
                            return true;
                        };
                        vcbs.prefetch_cancel = [](llama_seq_id seq_id, bool bump_epoch, void* ud) {
                            auto* sm = static_cast<VkvSessionManager*>(ud);
                            if (sm) {
                                sm->cancel_sequence(static_cast<int64_t>(seq_id), bump_epoch);
                            }
                        };
                        vcbs.user_data = vkv_session_.get();
                        llama_set_vkv_callbacks(ctx_, &vcbs);
                    }
                    extra["kv_virtual"] = true;
                    extra["kv_virtual_mode"] = qsa_vkv_on ? "qsa_paged" : "reversible_kvzip_box";
                    extra["kv_virtual_quant"] = opts_.kv_virtual_quant;
                }
            }
        }

        // Disaggregated prefill GPU context (--prefill-gpu <p> --decode-gpu <d>, p != d)
        if (gpu_role_plan.disaggregated && !prefill_devices_storage_.empty() &&
            !is_weight_merge && !mtp_ctx_ && !draft_is_dflash_family_ && req_gpu_layers > 0) {
            llama_model_params pm = mparams;
            pm.devices = prefill_devices_storage_.data();
            pm.split_mode = LLAMA_SPLIT_MODE_NONE;
            pm.main_gpu = 0;
            pm.tensor_split = nullptr;
            pm.load_mtp = false;
            prefill_model_ = load_model_with_params(pm);
            if (prefill_model_) {
                llama_context_params pcp = make_ctx_params(
                    per_slot_ctx, target_batch,
                    std::max<uint32_t>(target_batch, std::min<uint32_t>(per_slot_ctx, 32768u)),
                    opts_.flash_attn, true, active_tk, active_tv, active_moe_bytes, 0);
                pcp.n_seq_max = 1;
                prefill_ctx_ = llama_init_from_model(prefill_model_, pcp);
            }
            if (prefill_ctx_) {
                prefill_decode_disaggregated_ = true;
                if (!is_quiet_log()) {
                    std::fprintf(stderr,
                        "[phollama] Disaggregated prefill/decode enabled: prefill=GPU%d, decode=GPU%d\n",
                        gpu_role_plan.prefill_gpu, gpu_role_plan.decode_gpu);
                }
            } else {
                if (prefill_model_) {
                    llama_model_free(prefill_model_);
                    prefill_model_ = nullptr;
                }
                if (!is_quiet_log()) {
                    std::fprintf(stderr,
                        "[phollama] Warning: failed to allocate disaggregated prefill context on GPU%d; using unified context on GPU%d.\n",
                        gpu_role_plan.prefill_gpu, gpu_role_plan.decode_gpu);
                }
            }
        }

        // Optional multimodal vision projector via libmtmd (external mmproj GGUF or embedded SafeTensors vision weights)
#if defined(PHOLLAMA_HAS_MTMD)
        const bool explicit_vision_on =
            (opts_.vision_mode == "on" || opts_.vision_mode == "gpu" || opts_.vision_mode == "cpu");
        const bool eager_vision = explicit_vision_on || !opts_.mmproj_path.empty();
        std::string vision_init_err;
        if (opts_.vision_mode != "off") {
            std::string cand_mmproj = opts_.mmproj_path;
            std::string cand_source = cand_mmproj.empty() ? "none" : "external_mmproj";
            if (cand_mmproj.empty() &&
                (opts_.vision_mode == "auto" || explicit_vision_on)) {
                std::error_code ec;
                std::filesystem::path parent = std::filesystem::path(actual_gguf_path).parent_path();
                if (std::filesystem::exists(parent, ec) && std::filesystem::is_directory(parent, ec)) {
                    for (const auto& de : std::filesystem::directory_iterator(parent, ec)) {
                        if (ec || !de.is_regular_file()) continue;
                        std::string fn = de.path().filename().string();
                        std::string fn_low = fn;
                        for (char& ch : fn_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                        if (fn_low.find("mmproj") != std::string::npos &&
                            fn_low.size() > 5 && fn_low.substr(fn_low.size() - 5) == ".gguf") {
                            cand_mmproj = de.path().string();
                            cand_source = "external_mmproj";
                            break;
                        }
                    }
                }
            }
            if (eager_vision) {
                if (cand_mmproj.empty() && is_safetensors_origin) {
                    const EmbeddedVisionProbe vprobe = probe_embedded_safetensors_vision(model_path);
                    if (vprobe.has_vision) {
                        const EmbeddedVisionMaterializeResult mres = materialize_embedded_safetensors_mmproj(
                            model_path, opts_.gguf_cache_dir, opts_.use_gguf_cache, opts_.verbose);
                        if (mres.ok) {
                            cand_mmproj = mres.mmproj_path;
                            cand_source = "embedded_safetensors";
                            vision_projector_type_ = mres.projector_type;
                            if (mres.is_ephemeral) {
                                ephemeral_mmproj_path_ = mres.mmproj_path;
                            }
                        } else {
                            vision_init_err = mres.error;
                            std::fprintf(stderr, "[phollama] Warning: failed to materialize embedded vision weights: %s\n",
                                         mres.error.c_str());
                        }
                    } else if (!vprobe.reason_if_unsupported.empty()) {
                        vision_init_err = vprobe.reason_if_unsupported;
                    }
                }
                if (!cand_mmproj.empty()) {
                    mtmd_context_params vparams = mtmd_context_params_default();
                    vparams.use_gpu = (opts_.vision_mode != "cpu") && (effective_gpu_layers_ > 0);
                    vparams.n_threads = static_cast<int>(std::max<uint32_t>(1u, effective_threads_));
                    if (opts_.image_min_tokens > 0) vparams.image_min_tokens = opts_.image_min_tokens;
                    if (opts_.image_max_tokens > 0) vparams.image_max_tokens = opts_.image_max_tokens;
                    vparams.print_timings = false;
                    vparams.warmup = false;
                    mtmd_ctx_ = mtmd_init_from_file(cand_mmproj.c_str(), model_, vparams);
                    if (mtmd_ctx_) {
                        resolved_mmproj_path_ = cand_mmproj;
                        vision_source_ = cand_source;
                        vision_use_gpu_ = vparams.use_gpu;
                        vision_available_ = true;
                    } else {
                        vision_init_err = "Failed to initialize mtmd from '" + cand_mmproj + "'";
                        std::fprintf(stderr, "[phollama] Warning: failed to initialize mmproj '%s'\n", cand_mmproj.c_str());
                    }
                } else if (explicit_vision_on && vision_init_err.empty()) {
                    vision_init_err = "No external --mmproj GGUF, sidecar mmproj, or embedded SafeTensors vision weights found.";
                }
            } else {
                // Lazy auto vision: probe availability cheaply without allocating ViT/mmproj buffers
                // until a multimodal request with media attachments actually arrives.
                vision_use_gpu_ = (opts_.vision_mode != "cpu") && (effective_gpu_layers_ > 0);
                if (!cand_mmproj.empty()) {
                    lazy_mmproj_path_ = cand_mmproj;
                    vision_source_ = "external_mmproj";
                    vision_available_ = true;
                } else if (is_safetensors_origin) {
                    const EmbeddedVisionProbe vprobe = probe_embedded_safetensors_vision(model_path);
                    if (vprobe.has_vision) {
                        lazy_vision_model_path_ = model_path;
                        vision_source_ = "embedded_safetensors";
                        vision_projector_type_ = vprobe.projector_type;
                        vision_available_ = true;
                    }
                }
            }
        }
        if (explicit_vision_on && !mtmd_ctx_) {
            {
                std::lock_guard<std::mutex> kl(kv_writer_mutex_);
                stop_kv_writer_ = true;
            }
            kv_writer_cv_.notify_all();
            if (kv_writer_thread_.joinable()) {
                kv_writer_thread_.join();
            }
            if (!ephemeral_mmproj_path_.empty()) {
                std::error_code ec;
                std::filesystem::remove(ephemeral_mmproj_path_, ec);
                ephemeral_mmproj_path_.clear();
            }
            if (mtp_ctx_) {
                llama_free(mtp_ctx_);
                mtp_ctx_ = nullptr;
                mtp_n_ctx_per_slot_ = 0u;
            }
            if (draft_ctx_) {
                llama_free(draft_ctx_);
                draft_ctx_ = nullptr;
            }
            if (draft_vocab_) {
                entity_vocab_tables_release(draft_vocab_);
                draft_vocab_ = nullptr;
            }
            if (vocab_) {
                entity_vocab_tables_release(vocab_);
                vocab_ = nullptr;
            }
            if (draft_model_) {
                llama_model_free(draft_model_);
                draft_model_ = nullptr;
            }
            if (ctx_) {
                llama_set_moe_coactivation_callbacks(ctx_, nullptr);
            }
            if (prefill_ctx_) {
                llama_free(prefill_ctx_);
                prefill_ctx_ = nullptr;
            }
            if (prefill_model_) {
                llama_model_free(prefill_model_);
                prefill_model_ = nullptr;
            }
            if (ctx_) {
                llama_free(ctx_);
                ctx_ = nullptr;
            }
            if (model_) {
                llama_model_free(model_);
                model_ = nullptr;
            }
            throw std::runtime_error("Vision requested (--vision " + opts_.vision_mode + ") but unavailable: " +
                                     (vision_init_err.empty() ? "unknown error" : vision_init_err));
        }
        const bool vis_on = (mtmd_ctx_ != nullptr) || vision_available_;
        metadata_.supports_vision = vis_on;
        extra["vision_enabled"] = vis_on;
        extra["vision_source"] = vision_source_;
        if (!vision_projector_type_.empty()) {
            extra["vision_projector_type"] = vision_projector_type_;
        }
        if (vis_on) {
            extra["vision_device"] = vision_use_gpu_ ? "gpu" : "cpu";
        }
        if (mtmd_ctx_ && !resolved_mmproj_path_.empty()) {
            extra["mmproj_path"] = resolved_mmproj_path_;
        }
#else
        metadata_.supports_vision = false;
        extra["vision_enabled"] = false;
        extra["vision_source"] = "none";
#endif
        extra["active_gpu_count"] = static_cast<int64_t>(std::max<int32_t>(1, active_gpu_count_));
        extra["split_mode"] = opts_.split_mode;
        extra["peer_device"] = opts_.enable_peer_device;
        extra["pipeline_windows"] = static_cast<int64_t>(opts_.pipeline_windows);
        extra["prefill_gpu"] = static_cast<int64_t>(effective_prefill_gpu_);
        extra["decode_gpu"] = static_cast<int64_t>(effective_decode_gpu_);
        extra["prefill_decode_disaggregated"] = prefill_decode_disaggregated_;
        extra["moe_adapt_mid"] = opts_.moe_adapt_mid;
        extra["moe_arena_pin_gib"] = static_cast<double>(opts_.moe_arena_pin_gib);
        extra["moe_pinned_host_active"] = moe_pinned_host_active_;
        extra["moe_coactivation_active"] = (coactivation_tracker_ != nullptr);
        extra["moe_coactivation_seeded"] = static_cast<int64_t>(moe_coactivation_seeded_);
        extra["prefill_skip_tail_layers"] = static_cast<int64_t>(effective_prefill_skip_tail_layers(static_cast<int32_t>(opts_.prefill_skip_tail_layers), n_layer_));
    }

    metadata_.extra_details = std::move(extra);

    {
        size_t head_dim = (n_head_ > 0 && n_embd_ > 0) ? static_cast<size_t>(n_embd_ / n_head_) : 64u;
        size_t n_kv_elems = static_cast<size_t>(std::max<int32_t>(1, n_head_kv_)) * head_dim;
        size_t layers_cnt = static_cast<size_t>(std::max<int32_t>(1, n_layer_));
        size_t row_k = ggml_row_size(static_cast<ggml_type>(effective_type_k_), static_cast<int64_t>(n_kv_elems));
        size_t row_v = ggml_row_size(static_cast<ggml_type>(effective_type_v_), static_cast<int64_t>(n_kv_elems));
        kv_pool_bytes_ = static_cast<size_t>(n_ctx_total_) * layers_cnt * (row_k + row_v);
        llama_kv_runtime_stats kvs{};
        if (ctx_ && llama_get_kv_runtime_stats(ctx_, &kvs)) {
            if (kvs.kv_vram_bytes > 0) {
                vkv_gpu_bytes_actual_ = static_cast<size_t>(kvs.kv_vram_bytes);
            }
            if (kvs.kv_vram_bytes + kvs.kv_host_bytes > 0) {
                kv_pool_bytes_ = static_cast<size_t>(kvs.kv_vram_bytes + kvs.kv_host_bytes);
            }
        }
    }
    if (mod_scratch_seq_id_ >= 0) {
        auto push_break = [this](llama_token t) {
            if (t < 0 || t == LLAMA_TOKEN_NULL) return;
            const uint32_t u = static_cast<uint32_t>(t);
            if (std::find(structural_break_tids_.begin(), structural_break_tids_.end(), u) ==
                structural_break_tids_.end()) {
                structural_break_tids_.push_back(u);
            }
        };
        for (int32_t t : turn_end_token_ids_) push_break(t);
        push_break(newline_token_id_);
        for (const char* marker : {"\n\n", "```\n", "</tool_response>", "</tool_call>", "</document>", "---"}) {
            llama_token tbuf[4];
            const int32_t tn = llama_tokenize(vocab_, marker, static_cast<int32_t>(std::strlen(marker)), tbuf, 4,
                                              false, true);
            if (tn == 1) push_break(tbuf[0]);
        }
        const size_t mod_ram_bytes =
            std::clamp<size_t>(kv_pool_bytes_ > 0 ? kv_pool_bytes_ : (64ULL << 20), 32ULL << 20, 256ULL << 20);
        modular_kv_store_ = std::make_unique<ModularKvStore>(mod_ram_bytes, kv_disk_cache_.get());
    }
    slot_t_start_.assign(n_slots_, std::chrono::steady_clock::time_point{});
    slot_t_after_prefill_.assign(n_slots_, std::chrono::steady_clock::time_point{});
    {
        std::lock_guard<std::mutex> tl(telemetry_mutex_);
        live_telemetry_.model_name = metadata_.model_name;
        live_telemetry_.architecture = metadata_.architecture;
        live_telemetry_.backend = [&]() -> const char* {
            if (!(effective_gpu_layers_ > 0 && llama_supports_gpu_offload())) {
                return "CPU + llama.cpp";
            }
#if defined(PHOLLAMA_HAS_CUDA)
            return "CUDA + llama.cpp";
#elif defined(__APPLE__)
            return "Metal + llama.cpp";
#elif defined(PHOLLAMA_HAS_HIP)
            return "ROCm + llama.cpp";
#elif defined(PHOLLAMA_HAS_SYCL)
            return "SYCL + llama.cpp";
#elif defined(PHOLLAMA_HAS_VULKAN)
            return "Vulkan + llama.cpp";
#else
            return "GPU + llama.cpp";
#endif
        }();
        live_telemetry_.quantization = metadata_.quantization;
        live_telemetry_.is_photon = false;
        live_telemetry_.n_slots = n_slots_;
        live_telemetry_.n_ctx_per_slot = n_ctx_per_slot_;
        live_telemetry_.n_threads = effective_threads_;
        live_telemetry_.n_gpu_layers = effective_gpu_layers_;
        live_telemetry_.cache_type_k = effective_cache_type_k_str_;
        live_telemetry_.cache_type_v = effective_cache_type_v_str_;
        live_telemetry_.kv_bytes = kv_pool_bytes_;
        live_telemetry_.radix_capacity = radix_capacity_;
        live_telemetry_.disk_kv_enabled = (kv_disk_cache_ != nullptr);
        live_telemetry_.disk_kv_dir = kv_disk_cache_ ? kv_disk_cache_->cache_dir() : "";
        live_telemetry_.disk_kv_max_bytes = opts_.kv_cache_max_mib * 1024ULL * 1024ULL;
        live_telemetry_.moe_offload_active = moe_offload_active_;
        live_telemetry_.moe_cache_bytes = effective_moe_cache_bytes_;
        live_telemetry_.moe_cache_bias = (effective_moe_cache_bytes_ > 0 && !opts_.moe_cache_aware)
                                             ? std::clamp(opts_.moe_cache_bias, 0.0f, 5.0f)
                                             : 0.0f;
        live_telemetry_.moe_quant = resolved_moe_quant;
        live_telemetry_.dense_quant = resolved_dense_quant;
        live_telemetry_.mtp_enabled = (mtp_ctx_ != nullptr);
        live_telemetry_.spec_ngram = opts_.spec_ngram;
        live_telemetry_.draft_model_enabled = (draft_ctx_ != nullptr);
#if defined(PHOLLAMA_HAS_MTMD)
        live_telemetry_.vision_enabled = (mtmd_ctx_ != nullptr) || vision_available_;
#endif
        live_telemetry_.active_gpu_count = std::max<int32_t>(1, active_gpu_count_);
        live_telemetry_.slots.resize(n_slots_);
        for (uint32_t s = 0; s < n_slots_; ++s) {
            live_telemetry_.slots[s].seq_id = static_cast<int32_t>(s);
            live_telemetry_.slots[s].n_ctx_slot = n_ctx_per_slot_;
            live_telemetry_.slots[s].phase = SlotPhase::Idle;
        }
    }

    scheduler_thread_ = std::thread(&LlamaEngine::scheduler_loop, this);
}

LlamaEngine::~LlamaEngine() {
    request_shutdown();
    if (scheduler_thread_.joinable()) {
        scheduler_thread_.join();
    }
    if (vkv_session_) {
        vkv_session_->shutdown_prefetch();
    }
    if (ctx_) {
        llama_set_vkv_callbacks(ctx_, nullptr);
    }
    hybrid_radix_entries_.clear();
    {
        std::lock_guard<std::mutex> kl(kv_writer_mutex_);
        stop_kv_writer_ = true;
    }
    kv_writer_cv_.notify_all();
    if (kv_writer_thread_.joinable()) {
        kv_writer_thread_.join();
    }
    for (auto& sl : slots_) {
        if (sl.sampler) {
            llama_sampler_free(sl.sampler);
            sl.sampler = nullptr;
        }
        if (sl.filter_sampler) {
            llama_sampler_free(sl.filter_sampler);
            sl.filter_sampler = nullptr;
        }
    }
    if (mtp_ctx_) {
        llama_free(mtp_ctx_);
        mtp_ctx_ = nullptr;
        mtp_n_ctx_per_slot_ = 0u;
    }
    if (draft_ctx_) {
        llama_free(draft_ctx_);
        draft_ctx_ = nullptr;
    }
    if (draft_vocab_) {
        entity_vocab_tables_release(draft_vocab_);
    }
    if (vocab_) {
        entity_vocab_tables_release(vocab_);
    }
    if (draft_model_) {
        llama_model_free(draft_model_);
        draft_model_ = nullptr;
    }
    if (ctx_) {
        llama_set_vkv_callbacks(ctx_, nullptr);
        llama_set_moe_coactivation_callbacks(ctx_, nullptr);
    }
    if (prefill_ctx_) {
        llama_free(prefill_ctx_);
        prefill_ctx_ = nullptr;
    }
    if (prefill_model_) {
        llama_model_free(prefill_model_);
        prefill_model_ = nullptr;
    }
    if (coactivation_tracker_ && !opts_.moe_coactivation_path.empty()) {
        coactivation_tracker_->save_to_file(opts_.moe_coactivation_path);
    }
#if defined(PHOLLAMA_HAS_MTMD)
    if (mtmd_ctx_) {
        mtmd_free(mtmd_ctx_);
        mtmd_ctx_ = nullptr;
    }
    if (!ephemeral_mmproj_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(ephemeral_mmproj_path_, ec);
        ephemeral_mmproj_path_.clear();
    }
#endif
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (vkv_session_) {
        vkv_session_.reset();
    }
    if (nvme_kv_store_) {
        nvme_kv_store_->close();
        nvme_kv_store_.reset();
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
}

void LlamaEngine::request_abort_async_safe() noexcept {
    abort_requested_.store(true, std::memory_order_relaxed);
}

void LlamaEngine::request_shutdown() {
    abort_requested_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        stop_scheduler_ = true;
    }
    sched_cv_.notify_all();
    cache_cv_.notify_all();
}

void LlamaEngine::clear_prefix_cache() const {
    std::unique_lock<std::mutex> lock(sched_mutex_);
    clear_cache_requested_ = true;
    sched_cv_.notify_all();
    cache_cv_.wait(lock, [this]() { return !clear_cache_requested_ || stop_scheduler_; });
}

size_t LlamaEngine::radix_cache_entry_count() const {
    return radix_entry_count_atomic_.load(std::memory_order_relaxed);
}

void LlamaEngine::cancel_active_requests() const {
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        for (auto& sl : slots_) {
            if (sl.req && sl.req->params.cancel_flag) {
                sl.req->params.cancel_flag->store(true, std::memory_order_release);
            }
        }
        for (auto& req : pending_queue_) {
            if (req && req->params.cancel_flag) {
                req->params.cancel_flag->store(true, std::memory_order_release);
            }
        }
    }
    sched_cv_.notify_all();
}

IdleKvCompressResult LlamaEngine::compress_idle_kv(
    float retain_ratio,
    size_t min_tokens,
    const std::shared_ptr<std::atomic<bool>>& cancel_flag) const {
    IdleKvCompressResult out;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        out.preempted = true;
        return out;
    }
    auto task = std::make_shared<SchedulerTask>();
    task->kind = SchedulerTask::Kind::CompressIdleKv;
    task->retain_ratio = std::clamp(retain_ratio, 0.10f, 1.0f);
    task->min_tokens = std::max<size_t>(32u, min_tokens);
    task->cancel_flag = cancel_flag;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            out.preempted = true;
            return out;
        }
        sched_tasks_.push_back(task);
    }
    sched_cv_.notify_one();
    std::unique_lock<std::mutex> tl(task->mtx);
    task->cv.wait(tl, [&task]() { return task->done; });
    return task->compress_result;
}

size_t LlamaEngine::prewarm_workspace_tokens(
    const std::vector<uint32_t>& file_tokens,
    const std::shared_ptr<std::atomic<bool>>& cancel_flag) const {
    if (file_tokens.size() < 48 || !opts_.enable_modular_kv || !supports_partial_seq_rm_) {
        return 0;
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return 0;
    }
    auto task = std::make_shared<SchedulerTask>();
    task->kind = SchedulerTask::Kind::PrewarmWorkspace;
    task->tokens = file_tokens;
    task->cancel_flag = cancel_flag;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            return 0;
        }
        sched_tasks_.push_back(task);
    }
    sched_cv_.notify_one();
    std::unique_lock<std::mutex> tl(task->mtx);
    task->cv.wait(tl, [&task]() { return task->done; });
    return task->out_size;
}

bool LlamaEngine::kv_branch_create(const std::string& branch_id,
                                   const std::vector<uint32_t>& tokens,
                                   std::string* err_out) const {
    if (branch_id.empty()) {
        if (err_out) *err_out = "branch_id must not be empty";
        return false;
    }
    if (!supports_partial_seq_rm_) {
        return InferenceEngine::kv_branch_create(branch_id, tokens, err_out);
    }
    if (tokens.size() >= n_ctx_per_slot_) {
        if (err_out) *err_out = "Branch prompt length exceeds per-slot context window";
        return false;
    }
    auto task = std::make_shared<SchedulerTask>();
    task->kind = SchedulerTask::Kind::BranchCreate;
    task->branch_id = branch_id;
    task->tokens = tokens;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            if (err_out) *err_out = "LlamaEngine is shutting down";
            return false;
        }
        sched_tasks_.push_back(task);
    }
    sched_cv_.notify_one();
    std::unique_lock<std::mutex> tl(task->mtx);
    task->cv.wait(tl, [&task]() { return task->done; });
    if (!task->ok && err_out) *err_out = task->error;
    return task->ok;
}

bool LlamaEngine::kv_branch_fork(const std::string& parent_id,
                                 const std::string& child_id,
                                 int64_t at_token,
                                 KvBranchSnapshotInfo* out_info,
                                 std::string* err_out) const {
    if (!supports_partial_seq_rm_) {
        return InferenceEngine::kv_branch_fork(parent_id, child_id, at_token, out_info, err_out);
    }
    if (parent_id.empty() || child_id.empty()) {
        if (err_out) *err_out = "parent_branch and branch_id must not be empty";
        return false;
    }
    auto task = std::make_shared<SchedulerTask>();
    task->kind = SchedulerTask::Kind::BranchFork;
    task->parent_id = parent_id;
    task->branch_id = child_id;
    task->at_token = at_token;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            if (err_out) *err_out = "LlamaEngine is shutting down";
            return false;
        }
        sched_tasks_.push_back(task);
    }
    sched_cv_.notify_one();
    std::unique_lock<std::mutex> tl(task->mtx);
    task->cv.wait(tl, [&task]() { return task->done; });
    if (!task->ok) {
        if (err_out) *err_out = task->error;
        return false;
    }
    if (out_info) *out_info = task->branch_info;
    return true;
}

bool LlamaEngine::kv_branch_rewind(const std::string& branch_id,
                                   size_t to_token,
                                   size_t* out_new_tokens,
                                   std::string* err_out) const {
    if (!supports_partial_seq_rm_) {
        return InferenceEngine::kv_branch_rewind(branch_id, to_token, out_new_tokens, err_out);
    }
    auto task = std::make_shared<SchedulerTask>();
    task->kind = SchedulerTask::Kind::BranchRewind;
    task->branch_id = branch_id;
    task->to_token = to_token;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            if (err_out) *err_out = "LlamaEngine is shutting down";
            return false;
        }
        sched_tasks_.push_back(task);
    }
    sched_cv_.notify_one();
    std::unique_lock<std::mutex> tl(task->mtx);
    task->cv.wait(tl, [&task]() { return task->done; });
    if (!task->ok) {
        if (err_out) *err_out = task->error;
        return false;
    }
    if (out_new_tokens) *out_new_tokens = task->out_size;
    return true;
}

KvSquashMergeResult LlamaEngine::kv_branch_squash_merge(
    const std::string& source_id,
    const std::string& target_id,
    const std::vector<uint32_t>& summary_tokens,
    bool delete_source,
    bool prefill_now) const {
    if (!supports_partial_seq_rm_) {
        return InferenceEngine::kv_branch_squash_merge(
            source_id, target_id, summary_tokens, delete_source, prefill_now);
    }
    auto task = std::make_shared<SchedulerTask>();
    task->kind = SchedulerTask::Kind::BranchSquashMerge;
    task->parent_id = source_id;
    task->branch_id = target_id;
    task->tokens = summary_tokens;
    task->delete_source = delete_source;
    task->prefill_now = prefill_now;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            KvSquashMergeResult err;
            err.error = "LlamaEngine is shutting down";
            return err;
        }
        sched_tasks_.push_back(task);
    }
    sched_cv_.notify_one();
    std::unique_lock<std::mutex> tl(task->mtx);
    task->cv.wait(tl, [&task]() { return task->done; });
    return task->merge_result;
}

bool LlamaEngine::kv_branch_delete(const std::string& branch_id) const {
    if (!supports_partial_seq_rm_) {
        return InferenceEngine::kv_branch_delete(branch_id);
    }
    auto task = std::make_shared<SchedulerTask>();
    task->kind = SchedulerTask::Kind::BranchDelete;
    task->branch_id = branch_id;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            return false;
        }
        sched_tasks_.push_back(task);
    }
    sched_cv_.notify_one();
    std::unique_lock<std::mutex> tl(task->mtx);
    task->cv.wait(tl, [&task]() { return task->done; });
    return task->ok;
}

bool LlamaEngine::kv_branch_get(const std::string& branch_id,
                                KvBranchSnapshotInfo& out_info,
                                std::vector<uint32_t>* out_tokens) const {
    if (!supports_partial_seq_rm_) {
        return InferenceEngine::kv_branch_get(branch_id, out_info, out_tokens);
    }
    std::lock_guard<std::mutex> lock(sched_mutex_);
    auto it = kv_branches_.find(branch_id);
    if (it == kv_branches_.end()) return false;
    out_info = it->second.info;
    if (out_tokens) *out_tokens = it->second.tokens;
    return true;
}

std::vector<KvBranchSnapshotInfo> LlamaEngine::kv_branch_list() const {
    if (!supports_partial_seq_rm_) {
        return InferenceEngine::kv_branch_list();
    }
    std::lock_guard<std::mutex> lock(sched_mutex_);
    std::vector<KvBranchSnapshotInfo> out;
    out.reserve(kv_branches_.size());
    for (const auto& [_, rec] : kv_branches_) {
        out.push_back(rec.info);
    }
    return out;
}

EngineTelemetry LlamaEngine::telemetry_snapshot() const {
    EngineTelemetry snap;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> tl(telemetry_mutex_);
        snap = live_telemetry_;
        uint32_t active = 0;
        for (size_t i = 0; i < snap.slots.size(); ++i) {
            auto& s = snap.slots[i];
            if (s.phase == SlotPhase::Prefill) {
                ++active;
                if (i < slot_t_start_.size() && slot_t_start_[i] != std::chrono::steady_clock::time_point{}) {
                    double ms = std::chrono::duration<double, std::milli>(now - slot_t_start_[i]).count();
                    s.prefill_ms = ms;
                    if (ms > 0.0) {
                        snap.last_prefill_ms = ms;
                    }
                    size_t done_new = (s.prefill_done_tokens > s.cached_prompt_tokens)
                                          ? (s.prefill_done_tokens - s.cached_prompt_tokens)
                                          : 0;
                    if (ms > 1.0 && done_new > 0) {
                        s.current_tok_per_sec = static_cast<double>(done_new) * 1000.0 / ms;
                    }
                }
            } else if (s.phase == SlotPhase::Decode) {
                ++active;
                if (i < slot_t_after_prefill_.size() && slot_t_after_prefill_[i] != std::chrono::steady_clock::time_point{}) {
                    double ms = std::chrono::duration<double, std::milli>(now - slot_t_after_prefill_[i]).count();
                    s.decode_ms = ms;
                    if (ms > 1.0 && s.decoded_tokens > 0) {
                        s.current_tok_per_sec = static_cast<double>(s.decoded_tokens) * 1000.0 / ms;
                    }
                }
            }
            if (s.phase != SlotPhase::Idle && s.drafted_tokens > 0) {
                snap.total_drafted_tokens += s.drafted_tokens;
                snap.total_accepted_draft_tokens += s.accepted_draft_tokens;
            }
        }
        snap.active_slots = active;
    }
    snap.pending_requests = pending_count_atomic_.load(std::memory_order_relaxed);
    snap.radix_entries = radix_entry_count_atomic_.load(std::memory_order_relaxed);
    if (kv_disk_cache_) {
        std::lock_guard<std::mutex> dl(disk_kv_snap_mutex_);
        const uint64_t gen = kv_disk_cache_->mutation_gen();
        if (gen != cached_disk_kv_gen_) {
            cached_disk_kv_entries_ = kv_disk_cache_->entry_count();
            cached_disk_kv_bytes_ = kv_disk_cache_->total_bytes();
            auto disk_entries = kv_disk_cache_->list_entries(24);
            cached_disk_kv_list_.clear();
            cached_disk_kv_list_.reserve(disk_entries.size());
            for (const auto& de : disk_entries) {
                cached_disk_kv_list_.push_back({de.filename, de.tokens.size(), de.file_bytes, de.is_hybrid_recurrent});
            }
            cached_disk_kv_gen_ = gen;
        }
        snap.disk_kv_entries = cached_disk_kv_entries_;
        snap.disk_kv_bytes = cached_disk_kv_bytes_;
        snap.disk_kv_list = cached_disk_kv_list_;
    }
    snap.vkv_enabled = kv_virtual_active_;
    snap.vkv_recall_events = vkv_recall_events_;
    snap.vkv_recall_blocks = vkv_recall_blocks_;
    snap.vkv_recall_us = vkv_recall_us_;
    snap.vkv_gpu_bytes = (vkv_gpu_bytes_actual_ > 0)
                             ? vkv_gpu_bytes_actual_
                             : kv_pool_bytes_;
    if (nvme_kv_store_) {
        const auto vst = nvme_kv_store_->stats();
        snap.vkv_nvme_bytes = vst.active_bytes;
        snap.vkv_cold_blocks = vst.total_physical_blocks - vst.free_physical_blocks;
        snap.vkv_refresh_hits = vst.refresh_hits;
        snap.vkv_refresh_misses = vst.refresh_misses;
        snap.vkv_pread_ms = static_cast<double>(vst.pread_us) / 1000.0;
    }
    return snap;
}

void LlamaEngine::kv_writer_loop() const {
    while (true) {
        KvSaveJob job;
        {
            std::unique_lock<std::mutex> lk(kv_writer_mutex_);
            kv_writer_cv_.wait(lk, [this]() { return stop_kv_writer_ || !kv_writer_queue_.empty(); });
            if (kv_writer_queue_.empty()) {
                if (stop_kv_writer_) break;
                continue;
            }
            job = std::move(kv_writer_queue_.front());
            kv_writer_queue_.pop_front();
        }
        if (kv_disk_cache_ && !job.tokens.empty() && !job.payload.empty()) {
            if (job.is_modular_chunk) {
                (void)kv_disk_cache_->save_modular_chunk(job.tokens, job.orig_start_pos, job.hkvd_offset,
                                                         job.hkvd_len, job.payload);
            } else {
                (void)kv_disk_cache_->save_entry(job.tokens, job.payload, job.is_hybrid_recurrent);
            }
        }
    }
}

void LlamaEngine::enqueue_modular_chunk_save(std::vector<uint32_t> tokens,
                                             uint32_t orig_start_pos,
                                             uint16_t hkvd_offset,
                                             uint16_t hkvd_len,
                                             std::vector<uint8_t> chunk_blob) const {
    if (!kv_disk_cache_ || tokens.empty() || chunk_blob.empty()) return;
    {
        std::lock_guard<std::mutex> lk(kv_writer_mutex_);
        if (stop_kv_writer_ || kv_writer_queue_.size() >= 64) {
            return;
        }
        KvSaveJob job;
        job.tokens = std::move(tokens);
        job.payload = std::move(chunk_blob);
        job.is_modular_chunk = true;
        job.orig_start_pos = orig_start_pos;
        job.hkvd_offset = hkvd_offset;
        job.hkvd_len = hkvd_len;
        kv_writer_queue_.push_back(std::move(job));
    }
    kv_writer_cv_.notify_one();
}

void LlamaEngine::enqueue_kv_disk_save(std::vector<uint32_t> tokens,
                                       std::vector<uint8_t> payload,
                                       bool is_hybrid_recurrent) const {
    if (!kv_disk_cache_ || tokens.empty() || payload.empty()) return;
    {
        std::lock_guard<std::mutex> lk(kv_writer_mutex_);
        if (stop_kv_writer_ || kv_writer_queue_.size() >= 8) {
            return;
        }
        kv_writer_queue_.push_back(KvSaveJob{std::move(tokens), std::move(payload), is_hybrid_recurrent});
    }
    kv_writer_cv_.notify_one();
}

size_t LlamaEngine::find_prefill_checkpoint_pos(const std::vector<uint32_t>& prompt) const {
    const size_t min_tail = std::max<size_t>(2u, static_cast<size_t>(n_rs_seq_) + 2u);
    if (prompt.size() < 64 + min_tail) return 0;
    std::vector<size_t> candidates;
    for (size_t i = 0; i < prompt.size(); ++i) {
        int32_t tok = static_cast<int32_t>(prompt[i]);
        if (std::find(turn_end_token_ids_.begin(), turn_end_token_ids_.end(), tok) != turn_end_token_ids_.end()) {
            size_t b = i + 1;
            if (b < prompt.size() && newline_token_id_ >= 0 && static_cast<int32_t>(prompt[b]) == newline_token_id_) {
                ++b;
            }
            if (b >= 64 && b + min_tail <= prompt.size()) {
                if (candidates.empty() || candidates.back() != b) {
                    candidates.push_back(b);
                }
            }
        }
    }
    if (candidates.size() >= 2) {
        return candidates[candidates.size() - 2];
    }
    if (candidates.size() == 1) {
        return candidates[0];
    }
    if (!supports_partial_seq_rm_ && prompt.size() >= 128 + min_tail) {
        return prompt.size() - (min_tail - 1);
    }
    return 0;
}

std::vector<uint32_t> LlamaEngine::tokenize(std::string_view text, bool add_bos) const {
    if (text.empty()) {
        if (add_bos) {
            llama_token bos = llama_vocab_bos(vocab_);
            if (bos != LLAMA_TOKEN_NULL && llama_vocab_get_add_bos(vocab_)) {
                return {static_cast<uint32_t>(bos)};
            }
        }
        return {};
    }

    int32_t text_len = static_cast<int32_t>(text.size());
    int32_t guess = text_len + 8;
    std::vector<llama_token> buf(static_cast<size_t>(guess));
    int32_t n = llama_tokenize(vocab_, text.data(), text_len, buf.data(), guess, add_bos, true);
    if (n < 0) {
        int32_t needed = -n;
        buf.resize(static_cast<size_t>(needed));
        n = llama_tokenize(vocab_, text.data(), text_len, buf.data(), needed, add_bos, true);
    }
    if (n < 0) {
        throw std::runtime_error("llama_tokenize failed");
    }

    std::vector<uint32_t> out(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        out[static_cast<size_t>(i)] = static_cast<uint32_t>(buf[static_cast<size_t>(i)]);
    }
    return out;
}

std::string LlamaEngine::detokenize(const std::vector<uint32_t>& ids, bool skip_special) const {
    if (ids.empty()) return "";
    std::vector<llama_token> toks(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        toks[i] = static_cast<llama_token>(ids[i]);
    }
    int32_t cap = static_cast<int32_t>(ids.size() * 16 + 64);
    std::string out(static_cast<size_t>(cap), '\0');
    int32_t n = llama_detokenize(vocab_,
                                 toks.data(),
                                 static_cast<int32_t>(toks.size()),
                                 out.data(),
                                 cap,
                                 skip_special,
                                 !skip_special);
    if (n < 0) {
        cap = -n;
        out.resize(static_cast<size_t>(cap));
        n = llama_detokenize(vocab_,
                             toks.data(),
                             static_cast<int32_t>(toks.size()),
                             out.data(),
                             cap,
                             skip_special,
                             !skip_special);
    }
    if (n < 0) return "";
    out.resize(static_cast<size_t>(n));
    return out;
}

std::string LlamaEngine::format_chat(const std::vector<ChatMessage>& messages,
                                     const JsonArray& tools,
                                     bool add_generation_prompt) const {
    const ModelChatProfile& profile = get_model_chat_profile(metadata_.architecture);
    const ModelChatCapabilities caps{
        metadata_.tool_call_format,
        metadata_.uses_xml_tool_calls,
        metadata_.uses_tool_response_tag,
    };
    const std::vector<OwnedChatMessage> owned =
        prepare_chat_messages_for_profile(profile, caps, messages, tools);

    if (is_harmony_chat_template(chat_template_)) {
        return format_harmony_chat(owned, chat_template_, add_generation_prompt);
    }

    if (!profile.bypass_llama_chat_template() && !chat_template_.empty()) {
        std::vector<llama_chat_message> c_msgs;
        c_msgs.reserve(owned.size());
        size_t total_chars = 0;
        for (const auto& om : owned) {
            c_msgs.push_back({om.role.c_str(), om.content.c_str()});
            total_chars += om.role.size() + om.content.size() + 32;
        }

        std::string buf(std::max<size_t>(256, total_chars * 2 + 128), '\0');
        int32_t res = llama_chat_apply_template(chat_template_.c_str(),
                                                c_msgs.data(),
                                                c_msgs.size(),
                                                add_generation_prompt,
                                                buf.data(),
                                                static_cast<int32_t>(buf.size()));
        if (res > static_cast<int32_t>(buf.size())) {
            buf.resize(static_cast<size_t>(res) + 16);
            res = llama_chat_apply_template(chat_template_.c_str(),
                                            c_msgs.data(),
                                            c_msgs.size(),
                                            add_generation_prompt,
                                            buf.data(),
                                            static_cast<int32_t>(buf.size()));
        }
        if (res >= 0) {
            buf.resize(static_cast<size_t>(res));
            profile.postprocess_prompt(buf, chat_template_, add_generation_prompt);
            return buf;
        }
    }

    const bool vocab_adds_bos = (!vocab_ || llama_vocab_get_add_bos(vocab_));
    return profile.format_fallback_chat(owned, chat_template_, add_generation_prompt, vocab_adds_bos);
}

ParsedAssistantReply LlamaEngine::parse_assistant_output(std::string_view raw_text) const {
    return parse_assistant_output_text(raw_text);
}

std::vector<std::string> LlamaEngine::default_stop_sequences() const {
    return {"<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<turn|>", "<|return|>", "<｜end▁of▁sentence｜>", "</s>"};
}

GenerationResult LlamaEngine::generate(
    const std::vector<uint32_t>& prompt_tokens,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {

    auto req = std::make_shared<ActiveRequest>();
    req->prompt = prompt_tokens;
    if (req->prompt.empty()) {
        llama_token bos = llama_vocab_bos(vocab_);
        req->prompt.push_back((bos != LLAMA_TOKEN_NULL) ? static_cast<uint32_t>(bos) : 0u);
    }

    if (req->prompt.size() >= n_ctx_per_slot_) {
        // F5: allow logical prompts up to 4x n_ctx_per_slot_ when a KVzip-compressed prefix fits physically.
        bool kvzip_can_fit = false;
        if (opts_.enable_kvzip_daemon && supports_partial_seq_rm_) {
            const size_t max_logical = std::min<size_t>(
                std::max<size_t>(n_ctx_train_, n_ctx_per_slot_) * 4u,
                static_cast<size_t>(n_ctx_per_slot_) * 4u);
            if (req->prompt.size() < max_logical) {
                std::lock_guard<std::mutex> lock(sched_mutex_);
                for (const auto& e : radix_entries_) {
                    if (!e.is_kvzip_compressed || e.physical_cells == 0) continue;
                    size_t lcp = 0;
                    const size_t lim = std::min(e.tokens.size(), req->prompt.size());
                    while (lcp < lim && e.tokens[lcp] == req->prompt[lcp]) ++lcp;
                    if (lcp >= 16 &&
                        e.physical_cells + (req->prompt.size() - lcp) + 4 < n_ctx_per_slot_) {
                        kvzip_can_fit = true;
                        break;
                    }
                }
            }
        }
        if (!kvzip_can_fit) {
            throw std::runtime_error("Prompt length (" + std::to_string(req->prompt.size()) +
                                     ") must be smaller than per-slot context window (" +
                                     std::to_string(n_ctx_per_slot_) + ")");
        }
    }

    req->params = params;
    if (!req->params.cancel_flag) {
        req->params.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    }
    req->on_token = on_token;
    req->result.stats.mode = InferenceMode::RecGen;
    req->result.stats.prompt_tokens = req->prompt.size();
    req->result.stats.is_photon = false;
    req->result.stats.backend = "llama.cpp";
    req->result.stats.architecture = metadata_.architecture;
    req->result.stats.kv_cache_type_k = effective_cache_type_k_str_;
    req->result.stats.kv_cache_type_v = effective_cache_type_v_str_;

    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            throw std::runtime_error("LlamaEngine is shutting down");
        }
        if (req->params.cancel_flag->load(std::memory_order_relaxed)) {
            throw std::runtime_error("Client disconnected");
        }
        pending_queue_.push_back(req);
        pending_count_atomic_.store(pending_queue_.size(), std::memory_order_relaxed);
    }
    sched_cv_.notify_one();

    std::unique_lock<std::mutex> rl(req->mtx);
    req->cv.wait(rl, [&req]() { return req->done; });
    if (!req->error_msg.empty()) {
        throw std::runtime_error(req->error_msg);
    }
    return std::move(req->result);
}

bool LlamaEngine::is_eog_token(uint32_t token_id) const {
    return vocab_ != nullptr && llama_vocab_is_eog(vocab_, static_cast<llama_token>(token_id));
}

bool LlamaEngine::eval_next_logits(const std::vector<uint32_t>& context_tokens,
                                   std::vector<float>& logits_out,
                                   double* step_ms_out,
                                   size_t* cached_tokens_out,
                                   const std::atomic<bool>* cancel_flag) const {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto req = std::make_shared<ActiveRequest>();
    req->prompt = context_tokens;
    if (req->prompt.empty()) {
        llama_token bos = llama_vocab_bos(vocab_);
        req->prompt.push_back((bos != LLAMA_TOKEN_NULL) ? static_cast<uint32_t>(bos) : 0u);
    }
    if (req->prompt.size() >= n_ctx_per_slot_) {
        // F5: allow logical prompts up to 4x n_ctx_per_slot_ when a KVzip-compressed prefix fits physically.
        bool kvzip_can_fit = false;
        if (opts_.enable_kvzip_daemon && supports_partial_seq_rm_) {
            const size_t max_logical = std::min<size_t>(
                std::max<size_t>(n_ctx_train_, n_ctx_per_slot_) * 4u,
                static_cast<size_t>(n_ctx_per_slot_) * 4u);
            if (req->prompt.size() < max_logical) {
                std::lock_guard<std::mutex> lock(sched_mutex_);
                for (const auto& e : radix_entries_) {
                    if (!e.is_kvzip_compressed || e.physical_cells == 0) continue;
                    size_t lcp = 0;
                    const size_t lim = std::min(e.tokens.size(), req->prompt.size());
                    while (lcp < lim && e.tokens[lcp] == req->prompt[lcp]) ++lcp;
                    if (lcp >= 16 &&
                        e.physical_cells + (req->prompt.size() - lcp) + 4 < n_ctx_per_slot_) {
                        kvzip_can_fit = true;
                        break;
                    }
                }
            }
        }
        if (!kvzip_can_fit) {
            throw std::runtime_error("Prompt length (" + std::to_string(req->prompt.size()) +
                                     ") must be smaller than per-slot context window (" +
                                     std::to_string(n_ctx_per_slot_) + ")");
        }
    }
    req->capture_logits_only = true;
    req->params.max_tokens = 1;
    req->params.enable_speculative = false;
    if (cancel_flag) {
        req->params.cancel_flag = std::shared_ptr<std::atomic<bool>>(
            const_cast<std::atomic<bool>*>(cancel_flag), [](std::atomic<bool>*) {});
    } else {
        req->params.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    }
    req->result.stats.mode = InferenceMode::RecGen;
    req->result.stats.prompt_tokens = req->prompt.size();
    req->result.stats.is_photon = false;
    req->result.stats.backend = "llama.cpp";
    req->result.stats.architecture = metadata_.architecture;

    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            throw std::runtime_error("LlamaEngine is shutting down");
        }
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            return false;
        }
        pending_queue_.push_back(req);
        pending_count_atomic_.store(pending_queue_.size(), std::memory_order_relaxed);
    }
    sched_cv_.notify_one();

    std::unique_lock<std::mutex> rl(req->mtx);
    req->cv.wait(rl, [&req]() { return req->done; });
    if (!req->error_msg.empty()) {
        throw std::runtime_error(req->error_msg);
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (step_ms_out) {
        *step_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    if (cached_tokens_out) {
        *cached_tokens_out = req->result.stats.cached_prompt_tokens;
    }
    logits_out = std::move(req->captured_logits);
    return !logits_out.empty();
}

namespace {

inline float resolve_mtp_p_min(bool moe_offload_active, float temperature) {
    float p_min = moe_offload_active
        ? ((temperature > 0.0f) ? 0.10f : 0.20f)
        : ((temperature >= 0.25f) ? 0.55f : 0.25f);
    if (const char* env_p = std::getenv("PHOLLAMA_MTP_P_MIN"); env_p != nullptr && *env_p != '\0') {
        try {
            p_min = std::clamp(std::stof(env_p), 0.0f, 0.99f);
        } catch (...) {
        }
    }
    return p_min;
}

// Two-stage SIMD argmax + 16-wide masked expf + early-break Top-1 confidence over large (150k-256k) vocabularies
inline float fast_top1_and_confidence(const float* d_logits,
                                      int32_t n_vocab,
                                      float p_min,
                                      int32_t& out_best_id,
                                      llama_token suppressed_tid = LLAMA_TOKEN_NULL,
                                      llama_token suppressed_tid2 = LLAMA_TOKEN_NULL) {
    if (n_vocab <= 0) {
        out_best_id = 0;
        return 0.0f;
    }
    int32_t best_id = -1;
    float best_val = d_logits[0];
#if defined(__APPLE__)
    vDSP_Length v_idx = 0;
    vDSP_maxvi(d_logits, 1, &best_val, &v_idx, static_cast<vDSP_Length>(n_vocab));
    best_id = static_cast<int32_t>(v_idx);
    if (((suppressed_tid >= 0 && best_id == suppressed_tid) ||
         (suppressed_tid2 >= 0 && best_id == suppressed_tid2)) &&
        n_vocab > 1) {
        best_id = -1;
        best_val = -std::numeric_limits<float>::infinity();
        for (int32_t j = 0; j < n_vocab; ++j) {
            if (j != suppressed_tid && j != suppressed_tid2 && d_logits[j] > best_val) {
                best_val = d_logits[j];
                best_id = j;
            }
        }
        if (best_id < 0) best_id = 0;
    }
#else
    int32_t v = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (n_vocab >= 16 && suppressed_tid == LLAMA_TOKEN_NULL && suppressed_tid2 == LLAMA_TOKEN_NULL) {
        float32x4_t m0 = vld1q_f32(d_logits);
        float32x4_t m1 = vld1q_f32(d_logits + 4);
        float32x4_t m2 = vld1q_f32(d_logits + 8);
        float32x4_t m3 = vld1q_f32(d_logits + 12);
        v = 16;
        for (; v + 16 <= n_vocab; v += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(d_logits + v));
            m1 = vmaxq_f32(m1, vld1q_f32(d_logits + v + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(d_logits + v + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(d_logits + v + 12));
        }
        best_val = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    } else if ((suppressed_tid != LLAMA_TOKEN_NULL || suppressed_tid2 != LLAMA_TOKEN_NULL) && n_vocab > 1) {
        best_val = -std::numeric_limits<float>::infinity();
    }
#endif
    for (; v < n_vocab; ++v) {
        if (v != suppressed_tid && v != suppressed_tid2 && d_logits[v] > best_val) {
            best_val = d_logits[v];
        }
    }
#endif
    if (p_min <= 0.0f) {
        if (best_id < 0) {
            best_id = 0;
            for (int32_t j = 0; j < n_vocab; ++j) {
                if (j != suppressed_tid && j != suppressed_tid2 && d_logits[j] >= best_val) { best_id = j; break; }
            }
        }
        out_best_id = best_id;
        return 1.0f;
    }

    const double inv_p_min = 1.0 / static_cast<double>(p_min);
    double sum_exp = 0.0;
    const float cutoff = best_val - 16.0f;
    int32_t i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t vcut = vdupq_n_f32(cutoff);
    for (; i + 16 <= n_vocab; i += 16) {
        uint32x4_t c0 = vcgtq_f32(vld1q_f32(d_logits + i),      vcut);
        uint32x4_t c1 = vcgtq_f32(vld1q_f32(d_logits + i + 4),  vcut);
        uint32x4_t c2 = vcgtq_f32(vld1q_f32(d_logits + i + 8),  vcut);
        uint32x4_t c3 = vcgtq_f32(vld1q_f32(d_logits + i + 12), vcut);
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3))) != 0u) {
            for (int32_t j = i; j < i + 16; ++j) {
                if (j == suppressed_tid || j == suppressed_tid2) continue;
                const float lv = d_logits[j];
                if (lv > cutoff) {
                    if (best_id < 0 && lv >= best_val) {
                        best_id = j;
                    }
                    sum_exp += static_cast<double>(std::exp(lv - best_val));
                    if (best_id >= 0 && sum_exp > inv_p_min) {
                        out_best_id = best_id;
                        return 0.0f;
                    }
                }
            }
        }
    }
#endif
    for (; i < n_vocab; ++i) {
        if (i == suppressed_tid || i == suppressed_tid2) continue;
        const float lv = d_logits[i];
        if (lv > cutoff) {
            if (best_id < 0 && lv >= best_val) {
                best_id = i;
            }
            sum_exp += static_cast<double>(std::exp(lv - best_val));
            if (best_id >= 0 && sum_exp > inv_p_min) {
                out_best_id = best_id;
                return 0.0f;
            }
        }
    }
    if (best_id < 0) {
        best_id = 0;
        for (int32_t j = 0; j < n_vocab; ++j) {
            if (j != suppressed_tid && j != suppressed_tid2 && d_logits[j] >= best_val) { best_id = j; break; }
        }
    }
    out_best_id = best_id;
    return (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 1.0f;
}

inline bool build_mtp_draft_proposal(const float* d_logits,
                                     int32_t n_vocab,
                                     const SamplingParams& params,
                                     llama_sampler* d_filter,
                                     std::vector<llama_token_data>& cand_scratch,
                                     std::mt19937_64& rng,
                                     float p_min,
                                     int32_t& out_tok,
                                     bool& out_is_point_mass,
                                     float& out_q_selected,
                                     std::vector<TokenProb>& out_q_probs,
                                     float& out_conf,
                                     llama_token suppressed_tid = LLAMA_TOKEN_NULL,
                                     llama_token suppressed_tid2 = LLAMA_TOKEN_NULL) {
    if (!d_logits || n_vocab <= 0) {
        return false;
    }
    if (params.temperature <= 0.0f || d_filter == nullptr) {
        int32_t best_id = 0;
        out_conf = fast_top1_and_confidence(d_logits, n_vocab, p_min, best_id, suppressed_tid, suppressed_tid2);
        out_tok = best_id;
        out_is_point_mass = true;
        out_q_selected = 1.0f;
        out_q_probs.clear();
        return true;
    }
    compute_sparse_filtered_probs(
        d_filter, d_logits, n_vocab, params, cand_scratch, out_q_probs, suppressed_tid, nullptr, 0, suppressed_tid2);
    if (out_q_probs.empty()) {
        return false;
    }
    out_tok = sample_from_sparse_weights(out_q_probs, rng);
    out_is_point_mass = false;
    out_q_selected = lookup_sparse_prob(out_q_probs, out_tok);
    float max_q = 0.0f;
    for (const auto& tp : out_q_probs) {
        if (tp.p > max_q) max_q = tp.p;
    }
    out_conf = max_q;
    return true;
}

inline uint64_t hash_ngram_tokens(const uint32_t* p, uint32_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(n) * 0xBF58476D1CE4E5B9ULL);
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t x = static_cast<uint64_t>(p[i]) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h ^= x + (h << 6) + (h >> 2);
    }
    return h;
}

inline uint32_t effective_mtp_neural_cap(bool moe_offload_active) {
    uint32_t cap = moe_offload_active ? 4u : 6u;
    if (const char* env_md = std::getenv("PHOLLAMA_MTP_MAX_DRAFT"); env_md != nullptr && *env_md != '\0') {
        try {
            cap = std::clamp<uint32_t>(static_cast<uint32_t>(std::stoul(env_md)), 1u, 8u);
        } catch (...) {
        }
    }
    return cap;
}

} // namespace

bool LlamaEngine::mtp_catchup_tokens(Slot& sl,
                                     llama_batch_ext* mtp_batch,
                                     const uint32_t* toks,
                                     size_t n_toks,
                                     size_t start_pos,
                                     const float* h_rows,
                                     bool fuse_next_step0,
                                     int32_t next_tok_for_step0) const {
    sl.mtp_prop0_ready = false;
    if (!mtp_ctx_ || !mtp_batch || mtp_n_embd_ == 0 || n_toks == 0 || !toks || !h_rows) {
        return true;
    }
    if (mtp_n_ctx_per_slot_ > 0 &&
        start_pos + n_toks + (fuse_next_step0 ? 1u : 0u) >= mtp_n_ctx_per_slot_) {
        sl.mtp_kv_synced = false;
        return false;
    }
    if (sl.mtp_pending_h.size() != mtp_n_embd_) {
        sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
    }

    llama_memory_t mtp_mem = llama_get_memory(mtp_ctx_);
    if (!llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(start_pos), -1)) {
        llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
    }

    const size_t step_limit = std::max<size_t>(1u, llama_n_batch(mtp_ctx_));
    size_t done = 0;
    int32_t fused_step0_bidx = -1;
    while (done < n_toks) {
        const size_t chunk = std::min(step_limit, n_toks - done);
        const bool is_last_chunk = (done + chunk == n_toks);
        const bool attach_step0 = fuse_next_step0 && is_last_chunk && (chunk + 1 <= step_limit);

        llama_batch_ext_clear(mtp_batch);
        for (size_t j = 0; j < chunk; ++j) {
            const size_t k = done + j;
            const int32_t bidx = llama_batch_ext_add_token(
                mtp_batch, sl.seq_id, static_cast<llama_token>(toks[k]));
            if (bidx < 0) {
                return false;
            }
            const llama_pos p = static_cast<llama_pos>(start_pos + k);
            const llama_pos pos_arr[4] = {p, p, p, 0};
            llama_batch_ext_set_pos(mtp_batch, bidx, pos_arr);
            const float* h_ptr = (k == 0)
                                     ? sl.mtp_pending_h.data()
                                     : (h_rows + (k - 1) * static_cast<size_t>(mtp_n_embd_));
            llama_batch_ext_set_embd_state(
                mtp_batch, bidx, llama_embd{h_ptr, 1, static_cast<size_t>(mtp_n_embd_)});
            llama_batch_ext_set_output_logits(mtp_batch, bidx, false);
        }

        if (attach_step0) {
            const int32_t sbidx = llama_batch_ext_add_token(
                mtp_batch, sl.seq_id, static_cast<llama_token>(next_tok_for_step0));
            if (sbidx >= 0) {
                const llama_pos p0 = static_cast<llama_pos>(start_pos + n_toks);
                const llama_pos pos_arr[4] = {p0, p0, p0, 0};
                llama_batch_ext_set_pos(mtp_batch, sbidx, pos_arr);
                const float* h_last = h_rows + (n_toks - 1) * static_cast<size_t>(mtp_n_embd_);
                llama_batch_ext_set_embd_state(
                    mtp_batch, sbidx, llama_embd{h_last, 1, static_cast<size_t>(mtp_n_embd_)});
                llama_batch_ext_set_output_logits(mtp_batch, sbidx, true);
                fused_step0_bidx = sbidx;
            }
        }

        if (llama_process(mtp_ctx_, LLAMA_PROCESS_TYPE_DECODE, mtp_batch) != 0) {
            sl.mtp_kv_synced = false;
            return false;
        }
        done += chunk;
    }

    std::memcpy(sl.mtp_pending_h.data(),
                h_rows + (n_toks - 1) * static_cast<size_t>(mtp_n_embd_),
                static_cast<size_t>(mtp_n_embd_) * sizeof(float));
    sl.mtp_pos = start_pos + n_toks;

    if (fused_step0_bidx >= 0) {
        sl.mtp_step0_cached = true;
        const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
        const float* d_logits = llama_get_logits_ith(mtp_ctx_, fused_step0_bidx);
        if (d_logits != nullptr && n_vocab > 0) {
            const SamplingParams default_sp{};
            const SamplingParams& params = sl.req ? sl.req->params : default_sp;
            const float req_temp = params.temperature;
            const float p_min = resolve_mtp_p_min(moe_offload_active_, req_temp);
            SamplerPtr owned_filter(nullptr, llama_sampler_free);
            const llama_token sup_tid =
                (sl.suppress_think_open && think_token_id_ >= 0) ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL;
            const llama_token sup_close_tid =
                (sl.think_closed && close_think_token_id_ >= 0) ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL;
            llama_sampler* d_filter = resolve_draft_filter_chain(
                vocab_, vocab_, params, sl.filter_sampler, owned_filter,
                think_token_id_ >= 0 ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL,
                &sl.suppress_think_open,
                close_think_token_id_ >= 0 ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL,
                &sl.think_closed);
            DraftProposal prop0;
            float conf0 = 0.0f;
            std::vector<llama_token_data> cand_scratch;
            if (build_mtp_draft_proposal(d_logits, n_vocab, params, d_filter, cand_scratch, sl.spec_rng, p_min,
                                         prop0.token, prop0.is_point_mass, prop0.q_selected, prop0.q_probs, conf0,
                                         sup_tid, sup_close_tid)) {
                sl.mtp_prop0_tok = prop0.token;
                sl.mtp_prop0_conf = conf0;
                sl.mtp_prop0_is_point_mass = prop0.is_point_mass;
                sl.mtp_prop0_q_selected = prop0.q_selected;
                sl.mtp_prop0_q_probs = std::move(prop0.q_probs);
                sl.mtp_prop0_input_tok = next_tok_for_step0;
                sl.mtp_prop0_pos = start_pos + n_toks;
                const float* h_next = llama_get_embeddings_nextn_ith(mtp_ctx_, fused_step0_bidx);
                if (h_next != nullptr) {
                    sl.mtp_prop0_next_h.assign(h_next, h_next + mtp_n_embd_);
                } else {
                    sl.mtp_prop0_next_h.clear();
                }
                sl.mtp_prop0_ready = true;
                const char* env_p_min_raw = std::getenv("PHOLLAMA_MTP_P_MIN");
                const bool has_env_p_min = (env_p_min_raw != nullptr && *env_p_min_raw != '\0');
                const float ple_conf_thresh = (req_temp > 0.0f && !has_env_p_min)
                                                  ? (moe_offload_active_ ? std::min(p_min, 0.10f) : 0.05f)
                                                  : p_min;
                if (model_ && sl.req && sl.has_next_token && conf0 >= ple_conf_thresh) {
                    std::vector<int32_t> ple_window;
                    build_ple_tail_window(sl, ple_window, 1);
                    if (!ple_window.empty()) {
                        ple_window.push_back(prop0.token);
                        llama_model_prefetch_ple_ngrams(model_, ple_window.data(), ple_window.size(), 1);
                    }
                }
            }
        }
    }
    return true;
}

bool LlamaEngine::mtp_catchup_embds(Slot& sl,
                                    llama_batch_ext* mtp_batch,
                                    const float* embd_rows,
                                    const std::array<int32_t, 4>* pos4,
                                    size_t n_rows,
                                    const float* h_rows,
                                    int32_t end_pos) const {
    sl.mtp_prop0_ready = false;
    if (!mtp_ctx_ || !mtp_batch || mtp_n_embd_ == 0 || n_rows == 0 || !embd_rows || !pos4 || !h_rows) {
        return true;
    }
    if (mtp_n_ctx_per_slot_ > 0 &&
        static_cast<uint32_t>(std::max<int32_t>(0, end_pos)) + 2u >= mtp_n_ctx_per_slot_) {
        sl.mtp_kv_synced = false;
        return false;
    }
    if (sl.mtp_pending_h.size() != mtp_n_embd_) {
        sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
    }

    llama_memory_t mtp_mem = llama_get_memory(mtp_ctx_);
    if (!llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(pos4[0][0]), -1)) {
        llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
    }

    const size_t step_limit = std::max<size_t>(1u, llama_n_batch(mtp_ctx_));
    size_t done = 0;
    while (done < n_rows) {
        const size_t chunk = std::min(step_limit, n_rows - done);
        llama_batch_ext_clear(mtp_batch);
        for (size_t j = 0; j < chunk; ++j) {
            const size_t k = done + j;
            const float* e_ptr = embd_rows + k * static_cast<size_t>(n_embd_inp_);
            const int32_t bidx = llama_batch_ext_add_embd(
                mtp_batch, sl.seq_id, llama_embd{e_ptr, 1, static_cast<size_t>(n_embd_inp_)});
            if (bidx < 0) {
                sl.mtp_kv_synced = false;
                return false;
            }
            const llama_pos pos_arr[4] = {pos4[k][0], pos4[k][1], pos4[k][2], pos4[k][3]};
            llama_batch_ext_set_pos(mtp_batch, bidx, pos_arr);
            const float* h_ptr = (k == 0)
                                     ? sl.mtp_pending_h.data()
                                     : (h_rows + (k - 1) * static_cast<size_t>(mtp_n_embd_));
            llama_batch_ext_set_embd_state(
                mtp_batch, bidx, llama_embd{h_ptr, 1, static_cast<size_t>(mtp_n_embd_)});
            llama_batch_ext_set_output_logits(mtp_batch, bidx, false);
        }
        if (llama_process(mtp_ctx_, LLAMA_PROCESS_TYPE_DECODE, mtp_batch) != 0) {
            sl.mtp_kv_synced = false;
            return false;
        }
        done += chunk;
    }

    std::memcpy(sl.mtp_pending_h.data(),
                h_rows + (n_rows - 1) * static_cast<size_t>(mtp_n_embd_),
                static_cast<size_t>(mtp_n_embd_) * sizeof(float));
    sl.mtp_pos = static_cast<size_t>(std::max<int32_t>(0, end_pos));
    sl.mtp_kv_synced = true;
    return true;
}

void LlamaEngine::build_ple_tail_window(const Slot& sl,
                                          std::vector<int32_t>& ple_window,
                                          size_t reserve_extra) {
    ple_window.clear();
    if (!sl.req || !sl.has_next_token) {
        return;
    }
    constexpr size_t kPleCtx = 8;
    if (!sl.cached_tokens.empty()) {
        const size_t n = sl.cached_tokens.size();
        const size_t beg = (n > kPleCtx) ? (n - kPleCtx) : 0;
        ple_window.reserve((n - beg) + 1 + reserve_extra);
        for (size_t i = beg; i < n; ++i) {
            if (vision_sched::is_media_sentinel(sl.cached_tokens[i])) {
                ple_window.clear();
                continue;
            }
            ple_window.push_back(static_cast<int32_t>(sl.cached_tokens[i]));
        }
    } else {
        const size_t p_end = std::min(sl.prompt_cursor, sl.req->prompt.size());
        const size_t g_cnt = sl.req->result.token_ids.size();
        const size_t tot = p_end + g_cnt;
        const size_t beg = (tot > kPleCtx) ? (tot - kPleCtx) : 0;
        ple_window.reserve((tot - beg) + 1 + reserve_extra);
        for (size_t i = beg; i < tot; ++i) {
            const uint32_t tok = (i < p_end) ? sl.req->prompt[i] : sl.req->result.token_ids[i - p_end];
            if (vision_sched::is_media_sentinel(tok)) {
                ple_window.clear();
                continue;
            }
            ple_window.push_back(static_cast<int32_t>(tok));
        }
        if (!ple_window.empty() && ple_window.back() == sl.next_token) {
            ple_window.pop_back();
        }
    }
    ple_window.push_back(sl.next_token);
}

void LlamaEngine::prefetch_ple_for_slot_next_token(const Slot& sl) const {
    if (!model_ || !sl.req || !sl.has_next_token) {
        return;
    }
    std::vector<int32_t> ple_window;
    build_ple_tail_window(sl, ple_window, 0);
    if (!ple_window.empty()) {
        llama_model_prefetch_ple_ngrams(model_, ple_window.data(), ple_window.size(), 1);
    }
}

std::vector<LlamaEngine::DraftProposal> LlamaEngine::propose_mtp_tokens(
    Slot& sl,
    llama_batch_ext* mtp_batch,
    uint32_t max_draft) const {

    std::vector<DraftProposal> proposals;
    if (!mtp_ctx_ || !mtp_batch || mtp_n_embd_ == 0 || max_draft == 0 ||
        !sl.req || !sl.has_next_token || !sl.mtp_kv_synced ||
        sl.mtp_pending_h.size() != mtp_n_embd_) {
        return proposals;
    }
    if (mtp_n_ctx_per_slot_ > 0 &&
        sl.n_pos + max_draft + 2u >= mtp_n_ctx_per_slot_) {
        return proposals;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    if (n_vocab <= 0) {
        return proposals;
    }

    const SamplingParams& params = sl.req->params;
    const float req_temp = params.temperature;
    const float p_min = resolve_mtp_p_min(moe_offload_active_, req_temp);
    const char* env_p_min = std::getenv("PHOLLAMA_MTP_P_MIN");
    const bool has_env_p_min = (env_p_min != nullptr && *env_p_min != '\0');
    const float p_min_step0 = (req_temp > 0.0f && !has_env_p_min)
                                  ? (moe_offload_active_ ? std::min(p_min, 0.10f) : 0.05f)
                                  : p_min;
    const char* env_max_draft = std::getenv("PHOLLAMA_MTP_MAX_DRAFT");
    const bool has_env_max_draft = (env_max_draft != nullptr && *env_max_draft != '\0');
    float p_min_later = (req_temp > 0.0f && !has_env_p_min)
                            ? (moe_offload_active_ ? std::max(p_min, 0.18f) : (has_env_max_draft ? 0.55f : 0.85f))
                            : p_min;
    if (const char* env_p_later = std::getenv("PHOLLAMA_MTP_P_MIN_LATER");
        env_p_later != nullptr && *env_p_later != '\0') {
        try {
            p_min_later = std::clamp(std::stof(env_p_later), 0.0f, 0.99f);
        } catch (...) {
        }
    }
    float p_min_chain = moe_offload_active_ ? 0.18f : 0.55f;
    if (const char* env_p_chain = std::getenv("PHOLLAMA_MTP_P_CHAIN");
        env_p_chain != nullptr && *env_p_chain != '\0') {
        try {
            p_min_chain = std::clamp(std::stof(env_p_chain), 0.0f, 0.99f);
        } catch (...) {
        }
    }
    const bool stateful = has_stateful_filters(params);
    const llama_token sup_tid =
        (sl.suppress_think_open && think_token_id_ >= 0) ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL;
    const llama_token sup_close_tid =
        (sl.think_closed && close_think_token_id_ >= 0) ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL;
    SamplerPtr owned_filter(nullptr, llama_sampler_free);
    llama_sampler* d_filter = resolve_draft_filter_chain(
        vocab_, vocab_, params, sl.filter_sampler, owned_filter,
        think_token_id_ >= 0 ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL,
        &sl.suppress_think_open,
        close_think_token_id_ >= 0 ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL,
        &sl.think_closed);
    std::vector<llama_token_data> cand_scratch;

    const bool prop0_cache_hit =
        sl.mtp_prop0_ready &&
        sl.mtp_prop0_input_tok == sl.next_token &&
        sl.mtp_prop0_pos == sl.n_pos;

    // Build tail token window for asynchronous PLE SSD prefetch during MTP GPU steps.
    std::vector<int32_t> ple_window;
    if (!prop0_cache_hit) {
        build_ple_tail_window(sl, ple_window, max_draft);
        if (!ple_window.empty()) {
            llama_model_prefetch_ple_ngrams(model_, ple_window.data(), ple_window.size(), 1);
        }
    }

    llama_memory_t mtp_mem = llama_get_memory(mtp_ctx_);
    std::vector<float> cur_h;
    llama_token cur_tok = static_cast<llama_token>(sl.next_token);
    uint32_t start_step = 0;

    if (sl.mtp_prop0_ready &&
        sl.mtp_prop0_input_tok == sl.next_token &&
        sl.mtp_prop0_pos == sl.n_pos) {
        sl.mtp_prop0_ready = false;
        sl.mtp_step0_cached = true;
        llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos + 1), -1);

        if (sl.mtp_prop0_conf < p_min_step0) {
            sl.mtp_prop0_q_probs.clear();
            return proposals;
        }
        DraftProposal prop0;
        prop0.token = sl.mtp_prop0_tok;
        prop0.is_point_mass = sl.mtp_prop0_is_point_mass;
        prop0.q_selected = sl.mtp_prop0_q_selected;
        prop0.q_probs = std::move(sl.mtp_prop0_q_probs);
        const llama_token chosen0 = static_cast<llama_token>(prop0.token);
        if (d_filter != nullptr && stateful) {
            llama_sampler_accept(d_filter, chosen0);
        }
        proposals.push_back(std::move(prop0));

        if (llama_vocab_is_eog(vocab_, chosen0) || max_draft <= 1 ||
            sl.mtp_prop0_conf < p_min_chain ||
            sl.mtp_prop0_next_h.size() != mtp_n_embd_) {
            return proposals;
        }
        if (ple_window.empty()) {
            build_ple_tail_window(sl, ple_window, max_draft);
        }
        ple_window.push_back(chosen0);
        llama_model_prefetch_ple_ngrams(model_, ple_window.data(), ple_window.size(), 1);
        cur_h = sl.mtp_prop0_next_h;
        cur_tok = chosen0;
        start_step = 1;
    } else {
        sl.mtp_prop0_ready = false;
        sl.mtp_prop0_q_probs.clear();
        sl.mtp_step0_cached = false;
        llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
        cur_h = sl.mtp_pending_h;
    }

    for (uint32_t step = start_step; step < max_draft; ++step) {
        llama_batch_ext_clear(mtp_batch);
        const int32_t bidx = llama_batch_ext_add_token(mtp_batch, sl.seq_id, cur_tok);
        if (bidx < 0) break;

        const llama_pos p = static_cast<llama_pos>(sl.n_pos + step);
        const llama_pos pos_arr[4] = {p, p, p, 0};
        llama_batch_ext_set_pos(mtp_batch, bidx, pos_arr);
        llama_batch_ext_set_embd_state(
            mtp_batch, bidx, llama_embd{cur_h.data(), 1, static_cast<size_t>(mtp_n_embd_)});
        llama_batch_ext_set_output_logits(mtp_batch, bidx, true);

        if (llama_process(mtp_ctx_, LLAMA_PROCESS_TYPE_DECODE, mtp_batch) != 0) {
            break;
        }
        if (step == 0) {
            sl.mtp_step0_cached = true;
        }

        const float* d_logits = llama_get_logits_ith(mtp_ctx_, bidx);
        if (!d_logits) {
            break;
        }

        DraftProposal prop;
        float conf = 0.0f;
        if (!build_mtp_draft_proposal(d_logits, n_vocab, params, d_filter, cand_scratch, sl.spec_rng, p_min,
                                      prop.token, prop.is_point_mass, prop.q_selected, prop.q_probs, conf,
                                      sup_tid, sup_close_tid)) {
            break;
        }
        const float step_p_min = (step == 0) ? p_min_step0 : p_min_later;
        if (conf < step_p_min) {
            break;
        }

        const llama_token chosen = static_cast<llama_token>(prop.token);
        if (d_filter != nullptr && stateful) {
            llama_sampler_accept(d_filter, chosen);
        }
        proposals.push_back(std::move(prop));

        const bool is_eog = llama_vocab_is_eog(vocab_, chosen);
        if (!is_eog) {
            if (ple_window.empty()) {
                build_ple_tail_window(sl, ple_window, max_draft);
            }
            ple_window.push_back(chosen);
            llama_model_prefetch_ple_ngrams(model_, ple_window.data(), ple_window.size(), 1);
        }
        if (is_eog || step + 1 >= max_draft || conf < p_min_chain) {
            break;
        }

        const float* h_next = llama_get_embeddings_nextn_ith(mtp_ctx_, bidx);
        if (!h_next) {
            break;
        }
        std::memcpy(cur_h.data(), h_next, static_cast<size_t>(mtp_n_embd_) * sizeof(float));
        cur_tok = chosen;
    }

    return proposals;
}

std::vector<LlamaEngine::DraftProposal> LlamaEngine::propose_l1_self_spec_tokens(
    Slot& sl,
    llama_batch_ext* l1_batch,
    uint32_t max_draft) const {

    std::vector<DraftProposal> proposals;
    if (max_draft == 0 || !sl.req || !sl.has_next_token || l1_batch == nullptr || ctx_ == nullptr) {
        return proposals;
    }

    llama_memory_t mem = llama_get_memory(ctx_);
    const size_t orig_pos = sl.n_pos;
    if (!llama_memory_draft_checkpoint(mem, sl.seq_id, static_cast<llama_pos>(orig_pos))) {
        return proposals;
    }

    struct MoeReadonlyGuard {
        llama_context* c;
        explicit MoeReadonlyGuard(llama_context* ctx) : c(ctx) {
            llama_set_moe_cache_readonly(c, true);
        }
        ~MoeReadonlyGuard() {
            llama_set_moe_cache_readonly(c, false);
        }
    } ro_guard(ctx_);

    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    const llama_token sup_tid =
        (sl.suppress_think_open && think_token_id_ >= 0) ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL;
    const llama_token sup_close_tid =
        (sl.think_closed && close_think_token_id_ >= 0) ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL;
    SamplerPtr owned_filter(nullptr, llama_sampler_free);
    llama_sampler* d_filter = resolve_draft_filter_chain(
        vocab_, vocab_, sl.req->params, sl.filter_sampler, owned_filter,
        think_token_id_ >= 0 ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL,
        &sl.suppress_think_open,
        close_think_token_id_ >= 0 ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL,
        &sl.think_closed);
    std::vector<llama_token_data> cand_scratch;
    proposals.reserve(max_draft);

    uint32_t steps_run = 0;
    for (uint32_t step = 0; step < max_draft; ++step) {
        const int32_t tok = (step == 0) ? sl.next_token : proposals.back().token;
        llama_batch_ext_clear(l1_batch);
        int32_t bidx = llama_batch_ext_add_token(l1_batch, sl.seq_id, static_cast<llama_token>(tok));
        if (bidx < 0) {
            break;
        }
        const llama_pos dpos = static_cast<llama_pos>(orig_pos + step);
        llama_pos pos_arr[4] = {dpos, dpos, dpos, 0};
        llama_batch_ext_set_pos(l1_batch, bidx, pos_arr);
        llama_batch_ext_set_output_logits(l1_batch, bidx, true);
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, l1_batch) != 0) {
            break;
        }
        ++steps_run;
        const float* d_logits = llama_get_logits_ith(ctx_, bidx);
        if (!d_logits) {
            break;
        }

        DraftProposal prop;
        if (sl.req->params.temperature <= 0.0f || !d_filter) {
            prop.token = (n_vocab > 0) ? fast_greedy_argmax(d_logits, n_vocab, sup_tid, sup_close_tid) : 0;
            prop.is_point_mass = true;
            prop.q_selected = 1.0f;
        } else {
            compute_sparse_filtered_probs(
                d_filter, d_logits, n_vocab, sl.req->params, cand_scratch, prop.q_probs, sup_tid, nullptr, 0, sup_close_tid);
            prop.token = sample_from_sparse_weights(prop.q_probs, sl.spec_rng);
            prop.is_point_mass = false;
            prop.q_selected = lookup_sparse_prob(prop.q_probs, prop.token);
            if (owned_filter) llama_sampler_accept(d_filter, prop.token);
        }
        proposals.push_back(std::move(prop));
        if (llama_vocab_is_eog(vocab_, proposals.back().token)) {
            break;
        }
    }

    if (steps_run > 0 && !llama_memory_draft_rollback(mem, sl.seq_id, static_cast<llama_pos>(orig_pos))) {
        std::fprintf(stderr, "[phollama] ERROR: L1 draft rollback failed at pos %zu\n", orig_pos);
        proposals.clear();
    }
    return proposals;
}

bool LlamaEngine::dspark_inject_rows(
    Slot& sl,
    llama_batch_ext* d_batch,
    const int32_t* target_bidxs,
    size_t start_pos,
    size_t count) const {
    if (!draft_is_dflash_family_ || !draft_ctx_ || !d_batch || !target_bidxs || count == 0) {
        return false;
    }
    llama_memory_t dmem = llama_get_memory(draft_ctx_);
    if (!dmem) return false;
    if (start_pos + count > draft_n_ctx_per_slot_) {
        llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
        return false;
    }
    llama_memory_seq_rm(dmem, sl.seq_id, static_cast<llama_pos>(start_pos), -1);

    const size_t n_tids = dspark_target_layer_ids_.size();
    const size_t n_embd_enc = n_tids * static_cast<size_t>(dspark_n_embd_tgt_);
    const size_t ubatch_max = std::max<size_t>(1, draft_n_batch_);

    for (size_t offset = 0; offset < count; offset += ubatch_max) {
        const size_t chunk = std::min(ubatch_max, count - offset);
        llama_batch_ext_clear(d_batch);
        if (dspark_use_dev_features_) {
            for (size_t i = 0; i < chunk; ++i) {
                const llama_pos p = static_cast<llama_pos>(start_pos + offset + i);
                const llama_pos pos_arr[4] = {p, p, p, 0};
                const int32_t dbidx = llama_batch_ext_add_embd_row(d_batch, sl.seq_id, target_bidxs[offset + i]);
                if (dbidx < 0) return false;
                llama_batch_ext_set_pos(d_batch, dbidx, pos_arr);
                llama_batch_ext_set_output_logits(d_batch, dbidx, false);
            }
        } else {
            if (n_embd_enc == 0) return false;
            dspark_features_scratch_.resize(chunk * n_embd_enc);
            for (size_t k = 0; k < n_tids; ++k) {
                const float* layer = llama_get_embeddings_layer_inp(
                    ctx_, static_cast<uint32_t>(dspark_target_layer_ids_[k]));
                if (!layer) return false;
                for (size_t i = 0; i < chunk; ++i) {
                    const int32_t row = target_bidxs[offset + i];
                    float* dst = dspark_features_scratch_.data() + i * n_embd_enc + k * static_cast<size_t>(dspark_n_embd_tgt_);
                    const float* src = layer + static_cast<size_t>(row) * static_cast<size_t>(dspark_n_embd_tgt_);
                    std::memcpy(dst, src, static_cast<size_t>(dspark_n_embd_tgt_) * sizeof(float));
                }
            }
            for (size_t i = 0; i < chunk; ++i) {
                const llama_pos p = static_cast<llama_pos>(start_pos + offset + i);
                const llama_pos pos_arr[4] = {p, p, p, 0};
                struct llama_embd embd {
                    dspark_features_scratch_.data() + i * n_embd_enc,
                    1,
                    n_embd_enc
                };
                const int32_t dbidx = llama_batch_ext_add_embd(d_batch, sl.seq_id, embd);
                if (dbidx < 0) return false;
                llama_batch_ext_set_pos(d_batch, dbidx, pos_arr);
                llama_batch_ext_set_output_logits(d_batch, dbidx, false);
            }
        }
        const int32_t rc = llama_process(draft_ctx_, LLAMA_PROCESS_TYPE_DECODE, d_batch);
        if (rc != 0) {
            llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
            return false;
        }
    }
    return true;
}

std::vector<LlamaEngine::DraftProposal> LlamaEngine::propose_dspark_tokens(
    Slot& sl,
    llama_batch_ext* draft_batch,
    uint32_t max_draft) const {
    std::vector<DraftProposal> proposals;
    if (!draft_is_dspark_ || !draft_ctx_ || !draft_batch || !sl.req || !sl.has_next_token || !sl.dspark_synced) {
        return proposals;
    }
    const uint32_t max_slots = dspark_sample_from_anchor_ ? dspark_block_size_ : std::max<uint32_t>(1u, dspark_block_size_ - 1u);
    const uint32_t n_draft = std::min(max_draft, max_slots);
    const uint32_t n_block = std::min<uint32_t>(
        dspark_block_size_,
        dspark_sample_from_anchor_ ? n_draft : (n_draft + 1u));
    if (n_draft == 0 || n_block == 0 || sl.n_pos + n_block > draft_n_ctx_per_slot_ || n_block > draft_n_batch_) {
        return proposals;
    }

    llama_memory_t dmem = llama_get_memory(draft_ctx_);
    if (!dmem) return proposals;
    llama_memory_seq_rm(dmem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);

    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    const SamplingParams& params = sl.req->params;
    const bool stateful = has_stateful_filters(params);

    const int draft_mode = []() {
        const char* e = std::getenv("PHOLLAMA_DSPARK_DRAFT_MODE");
        if (!e || !*e) return 3; // 3: in-graph stochastic draw, 0: host hybrid, 1: greedy, 2: unguarded stochastic
        return std::clamp(std::atoi(e), 0, 3);
    }();
    static std::atomic<int> prof_conf_calls{0};
    const bool prof_on = []() {
        const char* e1 = std::getenv("PHOLLAMA_PROFILE_DECODE");
        const char* e2 = std::getenv("PHOLLAMA_PROF_DECODE");
        return (e1 != nullptr && e1[0] == '1') || (e2 != nullptr && e2[0] == '1');
    }();
    const bool log_conf_call = prof_on && (prof_conf_calls.fetch_add(1, std::memory_order_relaxed) < 5);

    const bool want_greedy = (params.temperature <= 0.0f) || (draft_mode == 1);
    bool use_in_graph_draw = (draft_mode == 3 || draft_mode == 1) && !stateful &&
                             (dspark_n_embd_dec_ >= 131u);
    std::vector<float> block_state;
    if (use_in_graph_draw) {
        block_state.assign(static_cast<size_t>(n_block) * static_cast<size_t>(dspark_n_embd_dec_), 0.0f);
    }

    llama_batch_ext_clear(draft_batch);
    std::vector<int32_t> blk_bidxs;
    blk_bidxs.reserve(n_block);
    std::uniform_real_distribution<double> draw_udist(0.0, 1.0);
    for (uint32_t i = 0; i < n_block; ++i) {
        const llama_token tok = (i == 0) ? static_cast<llama_token>(sl.next_token) : dspark_mask_token_;
        const int32_t bidx = llama_batch_ext_add_token(draft_batch, sl.seq_id, tok);
        if (bidx < 0) return proposals;
        const llama_pos p = static_cast<llama_pos>(sl.n_pos + i);
        const llama_pos pos_arr[4] = {p, p, p, 0};
        llama_batch_ext_set_pos(draft_batch, bidx, pos_arr);
        llama_batch_ext_set_output_logits(draft_batch, bidx, !use_in_graph_draw);
        if (use_in_graph_draw) {
            float* row = block_state.data() + static_cast<size_t>(i) * static_cast<size_t>(dspark_n_embd_dec_);
            if (want_greedy) {
                row[0] = 0.0f;
                row[1] = 0.0f;
            } else {
                const float u = static_cast<float>(draw_udist(sl.spec_rng));
                row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                row[1] = 1.0f / params.temperature;
            }
            if (!llama_batch_ext_set_embd_state(
                    draft_batch, bidx, {row, 1, static_cast<size_t>(dspark_n_embd_dec_)})) {
                static std::atomic<bool> warned_state{false};
                if (!warned_state.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "[phollama] WARNING: llama_batch_ext_set_embd_state failed; falling back to host DSpark draft\n");
                }
                use_in_graph_draw = false;
                llama_batch_ext_clear(draft_batch);
                blk_bidxs.clear();
                for (uint32_t j = 0; j < n_block; ++j) {
                    const llama_token jtok = (j == 0) ? static_cast<llama_token>(sl.next_token) : dspark_mask_token_;
                    const int32_t jbidx = llama_batch_ext_add_token(draft_batch, sl.seq_id, jtok);
                    if (jbidx < 0) return proposals;
                    const llama_pos jp = static_cast<llama_pos>(sl.n_pos + j);
                    const llama_pos jpos_arr[4] = {jp, jp, jp, 0};
                    llama_batch_ext_set_pos(draft_batch, jbidx, jpos_arr);
                    llama_batch_ext_set_output_logits(draft_batch, jbidx, true);
                    blk_bidxs.push_back(jbidx);
                }
                break;
            }
        }
        blk_bidxs.push_back(bidx);
    }

    if (llama_process(draft_ctx_, LLAMA_PROCESS_TYPE_DECODE, draft_batch) != 0) {
        llama_memory_seq_rm(dmem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
        return proposals;
    }

    const uint32_t i_draft_beg = dspark_sample_from_anchor_ ? 0u : 1u;
    const bool cost_aware_gate = !dspark_p_min_explicit_ && (moe_offload_active_ || llama_has_ext_moe_cache(ctx_));
    auto should_stop_conf = [&](float conf_val, size_t prop_count, float& cum_surv) -> bool {
        if (conf_val < 0.0f) {
            return false;
        }
        if (cost_aware_gate) {
            // Expected-value draft cutoff for external-storage MoE:
            // drafting an extra token adds marginal cold-expert load latency (~0.35-0.42x single-token step),
            // so stop extending once marginal survival probability falls below the break-even ratio.
            cum_surv *= conf_val;
            const float step_min = (prop_count == 0) ? 0.35f : ((prop_count <= 2) ? 0.32f : 0.40f);
            return (conf_val < step_min) || (cum_surv < 0.25f);
        }
        return (dspark_p_min_ > 0.0f && conf_val < dspark_p_min_);
    };

    if (use_in_graph_draw) {
        float cum_surv = 1.0f;
        for (uint32_t i = i_draft_beg; i < n_block && proposals.size() < n_draft; ++i) {
            const float* row = llama_get_embeddings_nextn_ith(draft_ctx_, blk_bidxs[i]);
            if (!row) break;
            const llama_token drawn_tok = static_cast<llama_token>(row[0]);
            const int32_t n_cand = static_cast<int32_t>(row[1]);
            if (want_greedy && n_cand == 0) {
                DraftProposal prop;
                prop.token = drawn_tok;
                prop.is_point_mass = true;
                prop.q_selected = 1.0f;
                proposals.push_back(std::move(prop));
                if (llama_vocab_is_eog(vocab_, proposals.back().token)) {
                    break;
                }
                continue;
            }
            if (n_cand <= 0 || static_cast<size_t>(2 + 2 * n_cand) >= static_cast<size_t>(dspark_n_embd_dec_)) {
                break;
            }
            const float conf_val = row[2 + 2 * n_cand];
            if (log_conf_call) {
                std::fprintf(stderr, "[dspark-draw] pos=%zu slot=%u conf=%.4f tok=%d n_cand=%d\n",
                             sl.n_pos + i, i, conf_val, drawn_tok, n_cand);
            }
            if (should_stop_conf(conf_val, proposals.size(), cum_surv)) {
                break;
            }
            DraftProposal prop;
            prop.token = drawn_tok;
            if (want_greedy) {
                prop.is_point_mass = true;
                prop.q_selected = 1.0f;
            } else {
                prop.is_point_mass = false;
                prop.q_probs.reserve(static_cast<size_t>(n_cand));
                for (int32_t k = 0; k < n_cand; ++k) {
                    const float p = row[2 + n_cand + k];
                    if (p > 0.0f) {
                        prop.q_probs.emplace_back(static_cast<int32_t>(row[2 + k]), p);
                    }
                }
                std::sort(prop.q_probs.begin(), prop.q_probs.end(),
                          [](const TokenProb& a, const TokenProb& b) {
                              return a.id < b.id;
                          });
                prop.q_selected = lookup_sparse_prob(prop.q_probs, prop.token);
            }
            proposals.push_back(std::move(prop));
            if (llama_vocab_is_eog(vocab_, proposals.back().token)) {
                break;
            }
        }
        return proposals;
    }

    SamplerPtr owned_filter(nullptr, llama_sampler_free);
    llama_sampler* d_filter = nullptr;
    const llama_token dspark_sup_tid =
        (sl.suppress_think_open && think_token_id_ >= 0 &&
         (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
            ? static_cast<llama_token>(think_token_id_)
            : LLAMA_TOKEN_NULL;
    const llama_token dspark_sup_close_tid =
        (sl.think_closed && close_think_token_id_ >= 0 &&
         (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
            ? static_cast<llama_token>(close_think_token_id_)
            : LLAMA_TOKEN_NULL;
    if (!want_greedy) {
        d_filter = resolve_draft_filter_chain(
            vocab_, draft_vocab_ ? draft_vocab_ : vocab_, params, sl.filter_sampler, owned_filter,
            think_token_id_ >= 0 ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL,
            &sl.suppress_think_open,
            close_think_token_id_ >= 0 ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL,
            &sl.think_closed);
    }

    std::vector<llama_token_data> cand_scratch;
    float cum_surv = 1.0f;
    for (uint32_t i = i_draft_beg; i < n_block && proposals.size() < n_draft; ++i) {
        const int32_t bidx = blk_bidxs[i];
        const float* conf_row = (dspark_p_min_ > 0.0f || cost_aware_gate || log_conf_call)
            ? llama_get_embeddings_nextn_ith(draft_ctx_, bidx)
            : nullptr;
        const float conf_val = conf_row ? conf_row[0] : -1.0f;
        const float* d_logits = llama_get_logits_ith(draft_ctx_, bidx);
        if (!d_logits) break;

        const int32_t best_id = (n_vocab > 0) ? fast_greedy_argmax(d_logits, n_vocab, dspark_sup_tid, dspark_sup_close_tid) : 0;
        float eff_conf = conf_val;
        if (eff_conf < 0.0f && (dspark_p_min_ > 0.0f || cost_aware_gate || log_conf_call) && n_vocab > 0) {
            float max_l = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (v == dspark_sup_tid || v == dspark_sup_close_tid) continue;
                if (d_logits[v] > max_l) max_l = d_logits[v];
            }
            if (std::isfinite(max_l)) {
                double sum_exp = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    if (v == dspark_sup_tid || v == dspark_sup_close_tid) continue;
                    sum_exp += std::exp(static_cast<double>(d_logits[v] - max_l));
                }
                if (sum_exp > 0.0) {
                    eff_conf = static_cast<float>(
                        std::exp(static_cast<double>(d_logits[best_id] - max_l)) / std::max(sum_exp, 1e-12));
                }
            }
        }
        if (log_conf_call) {
            std::fprintf(stderr, "[dspark-conf] pos=%zu slot=%u conf=%.4f best_id=%d\n",
                         sl.n_pos + i, i, eff_conf, best_id);
        }
        if (eff_conf >= 0.0f && should_stop_conf(eff_conf, proposals.size(), cum_surv)) {
            break;
        }

        DraftProposal prop;
        if (want_greedy || !d_filter) {
            prop.token = best_id;
            prop.is_point_mass = true;
            prop.q_selected = 1.0f;
            proposals.push_back(std::move(prop));
        } else {
            compute_sparse_filtered_probs(
                d_filter, d_logits, n_vocab, params, cand_scratch, prop.q_probs, dspark_sup_tid, nullptr, 0, dspark_sup_close_tid);
            prop.token = sample_from_sparse_weights(prop.q_probs, sl.spec_rng);
            prop.is_point_mass = false;
            prop.q_selected = lookup_sparse_prob(prop.q_probs, prop.token);
            if (stateful) {
                llama_sampler_accept(d_filter, prop.token);
            }
            proposals.push_back(std::move(prop));
            if (llama_vocab_is_eog(vocab_, proposals.back().token)) {
                break;
            }
            // Non-RNN DSpark Markov head always conditions slot i+1 on argmax(col_i) inside the graph.
            // Stop drafting if stochastic draw diverges from argmax so subsequent slots do not condition on the wrong prefix.
            if ((draft_mode == 0 || draft_mode == 3) && proposals.back().token != best_id) {
                break;
            }
            continue;
        }
        if (llama_vocab_is_eog(vocab_, proposals.back().token)) {
            break;
        }
    }
    return proposals;
}

std::vector<LlamaEngine::DraftProposal> LlamaEngine::propose_dflash_tokens(
    Slot& sl,
    llama_batch_ext* draft_batch,
    uint32_t max_draft) const {
    std::vector<DraftProposal> proposals;
    if (!draft_is_dflash_family_ || draft_is_dspark_ || !draft_ctx_ || !draft_batch ||
        !sl.req || !sl.has_next_token || !sl.dspark_synced) {
        return proposals;
    }
    static const bool env_tree_enabled = []() {
        const char* e = std::getenv("PHOLLAMA_DFLASH_TREE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const uint32_t max_linear_slots = std::max<uint32_t>(1u, dspark_block_size_ - 1u);
    const bool can_use_tree = env_tree_enabled && draft_is_dflash2_ &&
                              metadata_.architecture == "qwen4exp" && dspark_block_size_ >= 3u;
    const bool want_stochastic_tree =
        can_use_tree && sl.req->params.temperature > 0.0f && sl.filter_sampler != nullptr;
    const uint32_t max_slots = can_use_tree ? (want_stochastic_tree ? 7u : 15u) : max_linear_slots;
    const uint32_t n_draft = std::min(max_draft, max_slots);
    const uint32_t n_block = std::min<uint32_t>(dspark_block_size_, std::min(n_draft, max_linear_slots) + 1u);
    if (n_draft == 0 || n_block < 2 || sl.n_pos + n_block > draft_n_ctx_per_slot_ || n_block > draft_n_batch_) {
        return proposals;
    }

    llama_memory_t dmem = llama_get_memory(draft_ctx_);
    if (!dmem) return proposals;
    llama_memory_seq_rm(dmem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);

    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    const SamplingParams& params = sl.req->params;
    const bool stateful = has_stateful_filters(params);

    llama_batch_ext_clear(draft_batch);
    std::vector<int32_t> blk_bidxs;
    blk_bidxs.reserve(n_block);
    for (uint32_t i = 0; i < n_block; ++i) {
        const llama_token tok = (i == 0) ? static_cast<llama_token>(sl.next_token) : dspark_mask_token_;
        const int32_t bidx = llama_batch_ext_add_token(draft_batch, sl.seq_id, tok);
        if (bidx < 0) return proposals;
        const llama_pos p = static_cast<llama_pos>(sl.n_pos + i);
        const llama_pos pos_arr[4] = {p, p, p, 0};
        llama_batch_ext_set_pos(draft_batch, bidx, pos_arr);
        // DFlash2 reads the selector lattice from h_nextn; standard DFlash reads logits at positions 1..n_block-1.
        llama_batch_ext_set_output_logits(draft_batch, bidx, (!draft_is_dflash2_) && (i > 0));
        blk_bidxs.push_back(bidx);
    }

    if (llama_process(draft_ctx_, LLAMA_PROCESS_TYPE_DECODE, draft_batch) != 0) {
        llama_memory_seq_rm(dmem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
        return proposals;
    }

    if (draft_is_dflash2_) {
        const int32_t top_k = dflash2_selector_top_k_;
        if (top_k <= 0 ||
            static_cast<size_t>(top_k) + static_cast<size_t>(top_k) * static_cast<size_t>(top_k) >
                static_cast<size_t>(dspark_n_embd_dec_)) {
            return proposals;
        }
        const llama_token sup_tid =
            (sl.suppress_think_open && think_token_id_ >= 0 &&
             (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
                ? static_cast<llama_token>(think_token_id_)
                : LLAMA_TOKEN_NULL;
        const llama_token sup_close_tid =
            (sl.think_closed && close_think_token_id_ >= 0 &&
             (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
                ? static_cast<llama_token>(close_think_token_id_)
                : LLAMA_TOKEN_NULL;

        auto compute_dflash2_filtered_q = [&](const float* row,
                                              int32_t prev_k,
                                              int32_t cand_top_k,
                                              const int32_t* excluded_tids,
                                              size_t n_excluded,
                                              std::vector<TokenProb>& out_q_probs,
                                              std::vector<float>& out_k_probs,
                                              float& out_p_max_t1,
                                              float& out_top_q,
                                              float& out_p1_tail) -> bool {
            out_q_probs.clear();
            out_k_probs.clear();
            out_p_max_t1 = 0.0f;
            out_top_q = 0.0f;
            out_p1_tail = 0.0f;
            if (!row || cand_top_k <= 0) return false;
            const float* scores = row + cand_top_k + static_cast<size_t>(prev_k) * static_cast<size_t>(cand_top_k);
            struct Cand {
                int32_t k;
                int32_t tid;
                float score;
            };
            std::vector<Cand> cands;
            cands.reserve(static_cast<size_t>(cand_top_k));
            for (int32_t k = 0; k < cand_top_k; ++k) {
                const int32_t tid = static_cast<int32_t>(row[k]);
                const float s = scores[k];
                if (tid < 0 || tid >= n_vocab || tid == sup_tid || tid == sup_close_tid || !std::isfinite(s)) continue;
                bool dup = false;
                for (auto& existing : cands) {
                    if (existing.tid == tid) {
                        if (s > existing.score) {
                            existing.score = s;
                            existing.k = k;
                        }
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    cands.push_back(Cand{k, tid, s});
                }
            }
            if (cands.empty()) return false;
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.k < b.k;
            });
            if (params.top_k > 0 && cands.size() > static_cast<size_t>(params.top_k)) {
                cands.resize(static_cast<size_t>(params.top_k));
            }
            const float max_s1 = cands[0].score;
            std::vector<double> p1(cands.size(), 0.0);
            double sum_s1 = 0.0;
            for (size_t i = 0; i < cands.size(); ++i) {
                const double e = std::exp(static_cast<double>(cands[i].score - max_s1));
                p1[i] = e;
                sum_s1 += e;
            }
            if (sum_s1 <= 0.0 || !std::isfinite(sum_s1)) return false;
            for (double& v : p1) {
                v /= sum_s1;
            }
            out_p_max_t1 = static_cast<float>(p1[0]);

            size_t keep_n = cands.size();
            if (params.top_p > 0.0f && params.top_p < 1.0f) {
                double cum = 0.0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    cum += p1[i];
                    if (cum >= static_cast<double>(params.top_p)) {
                        keep_n = i + 1u;
                        break;
                    }
                }
                keep_n = std::max<size_t>(1u, std::min(keep_n, cands.size()));
            }
            cands.resize(keep_n);
            p1.resize(keep_n);

            if (params.min_p > 0.0f) {
                const double min_thr = p1[0] * static_cast<double>(params.min_p);
                size_t widx = 1u;
                for (size_t i = 1u; i < cands.size(); ++i) {
                    if (p1[i] >= min_thr) {
                        cands[widx] = cands[i];
                        p1[widx] = p1[i];
                        ++widx;
                    }
                }
                cands.resize(widx);
                p1.resize(widx);
            }

            if (excluded_tids && n_excluded > 0) {
                size_t widx = 0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    bool excluded = false;
                    for (size_t ei = 0; ei < n_excluded; ++ei) {
                        if (cands[i].tid == excluded_tids[ei]) {
                            excluded = true;
                            break;
                        }
                    }
                    if (!excluded) {
                        cands[widx] = cands[i];
                        p1[widx] = p1[i];
                        ++widx;
                    }
                }
                cands.resize(widx);
                p1.resize(widx);
            }
            if (cands.empty()) return false;
            double p1_tail = 0.0;
            for (double pv : p1) {
                p1_tail += pv;
            }
            out_p1_tail = static_cast<float>(std::clamp(p1_tail, 0.0, 1.0));

            const float max_rem = cands[0].score;
            const double inv_t = 1.0 / std::max(static_cast<double>(params.temperature), 1e-5);
            std::vector<double> w(cands.size(), 0.0);
            double sum_w = 0.0;
            for (size_t i = 0; i < cands.size(); ++i) {
                const double e = std::exp(static_cast<double>(cands[i].score - max_rem) * inv_t);
                w[i] = e;
                sum_w += e;
            }
            if (sum_w <= 0.0 || !std::isfinite(sum_w)) return false;

            out_k_probs.assign(static_cast<size_t>(cand_top_k), 0.0f);
            out_q_probs.reserve(cands.size());
            float top_q = 0.0f;
            for (size_t i = 0; i < cands.size(); ++i) {
                const float q = static_cast<float>(w[i] / sum_w);
                if (q > 0.0f && std::isfinite(q)) {
                    out_k_probs[static_cast<size_t>(cands[i].k)] = q;
                    out_q_probs.push_back(TokenProb{cands[i].tid, q});
                    if (q > top_q) top_q = q;
                }
            }
            if (out_q_probs.empty()) return false;
            out_top_q = top_q;
            std::sort(out_q_probs.begin(), out_q_probs.end(),
                      [](const TokenProb& a, const TokenProb& b) { return a.id < b.id; });
            return true;
        };

        const bool use_tree = can_use_tree && n_draft >= 2 && n_block >= 3;
        if (use_tree && want_stochastic_tree) {
            const uint32_t max_nodes = std::min<uint32_t>(n_draft, 7u);
            const bool moe_verify_io = moe_offload_active_ || llama_has_ext_moe_cache(ctx_);
            std::vector<const float*> depth_rows(n_block, nullptr);
            uint32_t eff_block = 1;
            for (uint32_t i = 1; i < n_block; ++i) {
                const float* row = llama_get_embeddings_nextn_ith(draft_ctx_, blk_bidxs[i]);
                if (!row) break;
                depth_rows[i] = row;
                eff_block = i + 1;
            }
            if (eff_block >= 2) {
                struct StochTreeNode {
                    int32_t parent = -1;
                    int32_t depth = 0;
                    int32_t cand_k = 0;
                    int32_t token = 0;
                    int32_t sibling_round = 0;
                    float q_selected = 1.0f;
                    float pred_raw_gain = 0.0f;
                    std::vector<TokenProb> q_probs;
                    float reach_prob = 1.0f;
                    float rem_reach_prob = 1.0f;
                    int32_t next_round = 0;
                    int32_t subtree_size = 1;
                    bool is_eog = false;
                    std::vector<int32_t> children;
                    std::vector<int32_t> sampled_child_tids;
                    bool round_ready = false;
                    bool round_valid = false;
                    float round_p_max_t1 = 0.0f;
                    float round_top_q = 0.0f;
                    float round_p1_tail = 0.0f;
                    float round_raw_gain = -1.0f;
                    float round_expected_gain = -1.0f;
                    std::vector<TokenProb> round_q_probs;
                    std::vector<float> round_k_probs;
                };

                std::vector<StochTreeNode> sel;
                sel.reserve(max_nodes + 1u);
                StochTreeNode root;
                root.parent = -1;
                root.depth = 0;
                root.cand_k = 0;
                root.token = static_cast<int32_t>(sl.next_token);
                root.sibling_round = 0;
                root.reach_prob = 1.0f;
                root.rem_reach_prob = 1.0f;
                sel.push_back(std::move(root));

                const bool io_heavy = moe_verify_io || ple_stream_active_;
                const double kappa = (sl.dflash_tree_pred_ema > 0.05)
                                         ? std::clamp(sl.dflash_tree_acc_ema / sl.dflash_tree_pred_ema, 0.45, 1.45)
                                         : 0.90;
                const double prior_p = 2.0;
                const double kappa_head = (sl.dflash_tree_head_pred_ema > 0.0)
                                              ? std::clamp((prior_p * kappa + sl.dflash_tree_head_acc_ema) /
                                                               (prior_p + sl.dflash_tree_head_pred_ema),
                                                           0.45, 1.45)
                                              : kappa;
                const double kappa_tail = (sl.dflash_tree_tail_pred_ema > 0.0)
                                              ? std::clamp((prior_p * kappa + sl.dflash_tree_tail_acc_ema) /
                                                               (prior_p + sl.dflash_tree_tail_pred_ema),
                                                           0.35, 1.35)
                                              : kappa;
                const double default_crel = io_heavy ? 0.18 : 0.055;
                const double c_rel = (sl.dflash_c_rel_ema > 0.0)
                                         ? std::clamp(sl.dflash_c_rel_ema, 0.035, io_heavy ? 0.45 : 0.135)
                                         : default_crel;
                const double t_d = (sl.dflash_draft_ms_ema > 0.0)
                                       ? std::clamp(sl.dflash_draft_ms_ema, 4.0, 20.0)
                                       : 10.0;
                const double t_0 = (sl.dflash_t0_ms_ema > 0.0)
                                       ? std::clamp(sl.dflash_t0_ms_ema, 24.0, io_heavy ? 250.0 : 62.0)
                                       : (io_heavy ? 75.0 : 38.0);
                const double min_thr = io_heavy ? 0.085 : 0.060;

                auto prepare_next_round = [&](int32_t u_idx) {
                    StochTreeNode& u = sel[static_cast<size_t>(u_idx)];
                    if (u.round_ready) return;
                    u.round_ready = true;
                    u.round_valid = false;
                    u.round_raw_gain = -1.0f;
                    u.round_expected_gain = -1.0f;
                    if (u.is_eog) return;
                    const uint32_t nd = static_cast<uint32_t>(u.depth + 1);
                    if (nd >= eff_block) return;
                    const float* row = depth_rows[nd];
                    const int32_t prev_k = (u.depth == 0) ? 0 : u.cand_k;
                    if (!compute_dflash2_filtered_q(
                            row, prev_k, top_k,
                            u.sampled_child_tids.data(), u.sampled_child_tids.size(),
                            u.round_q_probs, u.round_k_probs,
                            u.round_p_max_t1, u.round_top_q, u.round_p1_tail)) {
                        return;
                    }
                    if (u.next_round == 0) {
                        if (dspark_p_min_explicit_) {
                            if (dspark_p_min_ > 0.0f && u.round_p_max_t1 < dspark_p_min_) {
                                return;
                            }
                        } else {
                            const float min_pmax = (max_nodes >= 7u)
                                                   ? ((sel.size() == 1u) ? 0.05f : 0.005f)
                                                   : ((sel.size() >= 5u) ? 0.005f
                                                      : ((u.depth == 0) ? 0.05f : (moe_verify_io ? 0.09f : 0.06f)));
                            if (u.round_p_max_t1 < min_pmax) {
                                return;
                            }
                        }
                    }
                    const float est_acc = std::clamp(0.06f + 0.90f * u.round_top_q, 0.02f, 0.96f);
                    u.round_raw_gain = u.rem_reach_prob * est_acc;
                    u.round_expected_gain = static_cast<float>(kappa) * u.round_raw_gain;
                    u.round_valid = true;
                };

                std::vector<int32_t> sorted_idx(static_cast<size_t>(top_k), 0);
                std::uniform_real_distribution<double> udist(0.0, 1.0);
                double sum_expected_gain = 0.0;
                double sum_raw_gain_head = 0.0;
                double sum_raw_gain_tail = 0.0;
                static const double env_b8_min = []() {
                    const char* e = std::getenv("PHOLLAMA_B8_MIN_GAIN");
                    return (e && *e) ? std::atof(e) : -1.0;
                }();
                static const bool env_b8_rel_explicit = []() {
                    const char* e = std::getenv("PHOLLAMA_B8_REL_E4");
                    return (e != nullptr && *e != '\0');
                }();
                static const double env_b8_rel = []() {
                    const char* e = std::getenv("PHOLLAMA_B8_REL_E4");
                    return (e && *e) ? std::atof(e) : 0.15;
                }();
                const bool use_io_rate_b8 = io_heavy && max_nodes >= 7u && env_b8_min <= 0.0 && !env_b8_rel_explicit;
                bool has_e4 = false;

                while (sel.size() - 1u < max_nodes) {
                    int32_t best_u = -1;
                    float best_gain = -1.0f;
                    for (int32_t u_idx = 0; u_idx < static_cast<int32_t>(sel.size()); ++u_idx) {
                        prepare_next_round(u_idx);
                        const StochTreeNode& u = sel[static_cast<size_t>(u_idx)];
                        if (u.round_valid && u.round_expected_gain > best_gain) {
                            best_gain = u.round_expected_gain;
                            best_u = u_idx;
                        }
                    }
                    if (best_u < 0) break;
                    if (sel.size() == 1u && best_gain < 0.05f) break;
                    if (max_nodes >= 7u) {
                        if (use_io_rate_b8) {
                            if (sel.size() == 4u) {
                                has_e4 = true;
                            }
                            if (sel.size() >= 4u && best_gain < 0.03f) {
                                break;
                            }
                        } else if (sel.size() == 4u) {
                            const double e4 = 1.0 + sum_expected_gain;
                            const double min_g = (env_b8_min > 0.0) ? env_b8_min : (io_heavy ? 0.32 : 0.22);
                            const double bucket8_thr = std::max(min_g, env_b8_rel * e4);
                            if (static_cast<double>(best_gain) < bucket8_thr) {
                                break;
                            }
                        }
                    } else if (sel.size() >= 2u) {
                        const double cur_m = static_cast<double>(sel.size() - 1u);
                        const double cur_rate = (1.0 + sum_expected_gain) / (t_d + t_0 * (1.0 + c_rel * cur_m));
                        const double dinkelbach_thr = cur_rate * (c_rel * t_0);
                        if (static_cast<double>(best_gain) < std::max(min_thr, dinkelbach_thr)) {
                            break;
                        }
                    }

                    StochTreeNode& u = sel[static_cast<size_t>(best_u)];
                    const int32_t child_depth = u.depth + 1;
                    const float* row = depth_rows[static_cast<size_t>(child_depth)];
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[static_cast<size_t>(k)] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) {
                        if (row[a] != row[b]) return row[a] < row[b];
                        return a < b;
                    });
                    int32_t picked_k = -1;
                    int32_t last_nonzero_k = -1;
                    double draw = udist(sl.spec_rng);
                    for (const int32_t k : sorted_idx) {
                        const float pk = u.round_k_probs[static_cast<size_t>(k)];
                        if (pk <= 0.0f) continue;
                        last_nonzero_k = k;
                        draw -= static_cast<double>(pk);
                        if (draw < 0.0) {
                            picked_k = k;
                            break;
                        }
                    }
                    if (picked_k < 0) picked_k = last_nonzero_k;
                    if (picked_k < 0) {
                        u.round_valid = false;
                        u.round_expected_gain = -1.0f;
                        continue;
                    }

                    const float q_sel = u.round_k_probs[static_cast<size_t>(picked_k)];
                    const int32_t r = u.next_round;
                    const int32_t tok = static_cast<int32_t>(row[picked_k]);
                    const float child_acc = std::clamp(0.05f + 0.91f * q_sel, 0.02f, 0.96f);
                    const float child_reach = u.rem_reach_prob * child_acc;

                    StochTreeNode child;
                    child.parent = best_u;
                    child.depth = child_depth;
                    child.cand_k = picked_k;
                    child.token = tok;
                    child.sibling_round = r;
                    child.q_selected = q_sel;
                    child.pred_raw_gain = std::max(0.0f, u.round_raw_gain);
                    child.q_probs = std::move(u.round_q_probs);
                    child.reach_prob = child_reach;
                    child.rem_reach_prob = child_reach;
                    child.is_eog = llama_vocab_is_eog(vocab_, tok);

                    sum_expected_gain += static_cast<double>(best_gain);
                    if (sel.size() < 4u) {
                        sum_raw_gain_head += static_cast<double>(std::max(0.0f, u.round_raw_gain));
                    } else {
                        sum_raw_gain_tail += static_cast<double>(std::max(0.0f, u.round_raw_gain));
                    }
                    u.rem_reach_prob *= (1.0f - child_acc);
                    u.next_round = r + 1;
                    u.sampled_child_tids.push_back(tok);
                    u.round_ready = false;
                    u.round_valid = false;
                    u.round_raw_gain = -1.0f;
                    u.round_k_probs.clear();

                    const int32_t new_idx = static_cast<int32_t>(sel.size());
                    sel.push_back(std::move(child));
                    sel[static_cast<size_t>(best_u)].children.push_back(new_idx);
                }

                if (use_io_rate_b8 && has_e4 && sel.size() == 8u) {
                    const double e4_cal = 1.0 + kappa_head * sum_raw_gain_head;
                    const double e8_cal = e4_cal + kappa_tail * sum_raw_gain_tail;
                    bool choose_b8 = false;
                    if (params.temperature > 0.0f && sl.dflash_tree_steps >= 2u) {
                        if (sl.dflash_obs_high_ms <= 0.0) {
                            // Warm probe bucket 8 first so cache warming never inverts obs_high_ms <= obs_low_ms
                            choose_b8 = true;
                        } else if (sl.dflash_obs_low_ms <= 0.0) {
                            // Warm probe bucket 4 second
                            choose_b8 = false;
                        } else if ((sl.dflash_tree_steps - sl.dflash_b4_last_step) >= 16u) {
                            // Periodically refresh stale bucket-4 timing EMA
                            choose_b8 = false;
                        } else if ((sl.dflash_tree_steps - sl.dflash_b8_last_step) >= 16u && e8_cal > e4_cal + 0.05) {
                            // Periodically refresh stale bucket-8 timing EMA when tail has non-trivial gain
                            choose_b8 = true;
                        } else {
                            const bool obs_monotonic = (sl.dflash_obs_high_ms > sl.dflash_obs_low_ms);
                            const double cost4 = obs_monotonic
                                                     ? (t_d + sl.dflash_obs_low_ms)
                                                     : (t_d + t_0 * (1.0 + 3.0 * c_rel));
                            const double cost8 = obs_monotonic
                                                     ? (t_d + sl.dflash_obs_high_ms)
                                                     : (t_d + t_0 * (1.0 + 7.0 * c_rel));
                            choose_b8 = (e8_cal / std::max(1.0, cost8)) >= (e4_cal / std::max(1.0, cost4));
                        }
                    } else {
                        // Cold steps 0..1 or greedy temp==0 (Invariant D1): use model prior
                        const double cost4 = t_d + t_0 * (1.0 + 3.0 * c_rel);
                        const double cost8 = t_d + t_0 * (1.0 + 7.0 * c_rel);
                        choose_b8 = (e8_cal / std::max(1.0, cost8)) >= (e4_cal / std::max(1.0, cost4));
                    }
                    if (!choose_b8) {
                        sel.resize(4u);
                        for (auto& node : sel) {
                            node.children.erase(
                                std::remove_if(node.children.begin(), node.children.end(),
                                               [](int32_t c) { return c >= 4; }),
                                node.children.end());
                        }
                    }
                }

                // Enforce {1, 4, 8} verify bucket sizes when max_nodes >= 7 so ctx_ hits either
                // sched_tg_short (n_tokens=4) or sched (n_tokens=8) with zero graph rebuilds.
                if (max_nodes >= 7u) {
                    if (sel.size() > 4u && sel.size() < 8u) {
                        sel.resize(4u);
                        for (auto& node : sel) {
                            node.children.erase(
                                std::remove_if(node.children.begin(), node.children.end(),
                                               [](int32_t c) { return c >= 4; }),
                                node.children.end());
                        }
                    } else if (sel.size() > 1u && sel.size() < 4u) {
                        sel.resize(1u);
                        sel[0].children.clear();
                    }
                }

                if (sel.size() >= 2u) {
                    // Horton-Strahler ordering: keep max_live_regs <= floor(log2(N)).
                    for (int32_t u = static_cast<int32_t>(sel.size()) - 1; u >= 0; --u) {
                        int32_t sz = 1;
                        for (const int32_t ch : sel[static_cast<size_t>(u)].children) {
                            sz += sel[static_cast<size_t>(ch)].subtree_size;
                        }
                        sel[static_cast<size_t>(u)].subtree_size = sz;
                    }
                    for (auto& node : sel) {
                        std::sort(node.children.begin(), node.children.end(),
                                  [&sel](int32_t a, int32_t b) {
                                      const auto& na = sel[static_cast<size_t>(a)];
                                      const auto& nb = sel[static_cast<size_t>(b)];
                                      if (na.subtree_size != nb.subtree_size) {
                                          return na.subtree_size < nb.subtree_size;
                                      }
                                      return na.q_selected < nb.q_selected;
                                  });
                    }
                    proposals.reserve(sel.size() - 1u);
                    std::function<void(int32_t, int32_t)> dfs = [&](int32_t u_idx, int32_t dfs_parent_idx) {
                        StochTreeNode& u = sel[static_cast<size_t>(u_idx)];
                        int32_t my_dfs_idx = 0;
                        if (u_idx != 0) {
                            my_dfs_idx = static_cast<int32_t>(proposals.size() + 1u);
                            DraftProposal prop;
                            prop.token = u.token;
                            prop.is_point_mass = false;
                            prop.q_selected = u.q_selected;
                            prop.q_probs = std::move(u.q_probs);
                            prop.tree_parent = dfs_parent_idx;
                            prop.tree_depth = u.depth;
                            prop.sibling_round = u.sibling_round;
                            prop.pred_raw_gain = u.pred_raw_gain;
                            prop.sel_rank = static_cast<uint8_t>(u_idx);
                            proposals.push_back(std::move(prop));
                        }
                        for (const int32_t ch : u.children) {
                            dfs(ch, my_dfs_idx);
                        }
                    };
                    dfs(0, -1);
                    return proposals;
                }
            }
        } else if (use_tree) {
            const uint32_t max_nodes = std::min<uint32_t>(n_draft, 15u);
            const float eff_temp = (params.temperature <= 0.0f) ? 0.5f : std::clamp(params.temperature, 0.5f, 1.2f);
            const double kappa = (sl.dflash_tree_pred_ema > 0.05)
                                     ? std::clamp(sl.dflash_tree_acc_ema / sl.dflash_tree_pred_ema, 0.55, 1.35)
                                     : 0.85;
            const bool io_heavy_greedy = moe_offload_active_ || llama_has_ext_moe_cache(ctx_) || ple_stream_active_;
            const double td = (sl.dflash_draft_ms_ema > 0.0) ? std::clamp(sl.dflash_draft_ms_ema, 4.0, 18.0) : 10.5;
            const double t0 = (sl.dflash_t0_ms_ema > 0.0) ? std::clamp(sl.dflash_t0_ms_ema, 30.0, io_heavy_greedy ? 250.0 : 62.0) : (io_heavy_greedy ? 75.0 : 44.0);
            std::vector<const float*> depth_rows(n_block, nullptr);
            uint32_t eff_block = 1;
            for (uint32_t i = 1; i < n_block; ++i) {
                const float* row = llama_get_embeddings_nextn_ith(draft_ctx_, blk_bidxs[i]);
                if (!row) break;
                depth_rows[i] = row;
                eff_block = i + 1;
            }
            if (eff_block >= 2) {
                struct TreeNode {
                    int32_t parent = -1;
                    int32_t depth = 0;
                    int32_t cand_k = 0;
                    int32_t token = 0;
                    float edge_prob = 1.0f;
                    float utility = 1.0f;
                    int32_t subtree_size = 1;
                    bool is_eog = false;
                    std::vector<int32_t> children;
                };
                struct FrontierEdge {
                    int32_t parent = 0;
                    int32_t depth = 1;
                    int32_t cand_k = 0;
                    int32_t token = 0;
                    float edge_prob = 0.0f;
                    float utility = 0.0f;
                };
                std::vector<TreeNode> sel;
                sel.reserve(max_nodes + 1u);
                sel.push_back(TreeNode{-1, 0, 0, static_cast<int32_t>(sl.next_token), 1.0f, 1.0f, 1, false, {}});

                std::vector<FrontierEdge> frontier;
                frontier.reserve(static_cast<size_t>(top_k) * 4u);
                std::vector<float> p_buf(static_cast<size_t>(top_k), 0.0f);

                auto expand_node = [&](int32_t u_idx) {
                    const TreeNode& u = sel[static_cast<size_t>(u_idx)];
                    if (u.is_eog) return;
                    const uint32_t nd = static_cast<uint32_t>(u.depth + 1);
                    if (nd >= eff_block) return;
                    const float* row = depth_rows[nd];
                    const int32_t prev_k = (u.depth == 0) ? 0 : u.cand_k;
                    const float* scores = row + top_k + static_cast<size_t>(prev_k) * static_cast<size_t>(top_k);
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (int32_t k = 0; k < top_k; ++k) {
                        const int32_t tid = static_cast<int32_t>(row[k]);
                        if (tid < 0 || tid >= n_vocab || tid == sup_tid || tid == sup_close_tid) continue;
                        if (std::isfinite(scores[k]) && scores[k] > max_s) {
                            max_s = scores[k];
                        }
                    }
                    if (!std::isfinite(max_s)) return;
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        const int32_t tid = static_cast<int32_t>(row[k]);
                        if (tid < 0 || tid >= n_vocab || tid == sup_tid || tid == sup_close_tid || !std::isfinite(scores[k])) {
                            p_buf[static_cast<size_t>(k)] = 0.0f;
                            continue;
                        }
                        const float w = std::exp((scores[k] - max_s) / eff_temp);
                        p_buf[static_cast<size_t>(k)] = w;
                        sum += w;
                    }
                    if (sum <= 0.0f || !std::isfinite(sum)) return;
                    const float inv_sum = 1.0f / sum;
                    for (int32_t k = 0; k < top_k; ++k) {
                        const float p = p_buf[static_cast<size_t>(k)] * inv_sum;
                        if (p <= 0.0f) continue;
                        const int32_t tid = static_cast<int32_t>(row[k]);
                        const float util = u.utility * p;
                        if (util >= 0.01f) {
                            frontier.push_back(FrontierEdge{u_idx, static_cast<int32_t>(nd), k, tid, p, util});
                        }
                    }
                };

                expand_node(0);
                double cur_E = 1.0;
                std::vector<double> cum_E;
                cum_E.reserve(max_nodes + 1u);
                cum_E.push_back(cur_E);
                while (sel.size() - 1u < max_nodes && !frontier.empty()) {
                    size_t best_fi = 0;
                    for (size_t fi = 1; fi < frontier.size(); ++fi) {
                        if (frontier[fi].utility > frontier[best_fi].utility) {
                            best_fi = fi;
                        }
                    }
                    const FrontierEdge best = frontier[best_fi];
                    frontier[best_fi] = frontier.back();
                    frontier.pop_back();
                    const double gain = kappa * static_cast<double>(best.utility);
                    if (sel.size() == 1u) {
                        if (gain < 0.08) {
                            break;
                        }
                    } else if (gain < 0.075) {
                        break;
                    }
                    bool dup = false;
                    for (const int32_t ch : sel[static_cast<size_t>(best.parent)].children) {
                        if (sel[static_cast<size_t>(ch)].token == best.token) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const int32_t new_idx = static_cast<int32_t>(sel.size());
                    const bool is_eog = llama_vocab_is_eog(vocab_, best.token);
                    sel.push_back(TreeNode{best.parent, best.depth, best.cand_k, best.token, best.edge_prob, best.utility, 1, is_eog, {}});
                    sel[static_cast<size_t>(best.parent)].children.push_back(new_idx);
                    cur_E += gain;
                    cum_E.push_back(cur_E);
                    expand_node(new_idx);
                }

                if (sel.size() >= 2u) {
                    // Global rate maximization over Apple Silicon 8x8 MMA 2-tile cost curve.
                    const size_t max_m = sel.size() - 1u;
                    size_t m_star = 1u;
                    double best_rate = -1.0;
                    for (size_t M = 1u; M <= max_m; ++M) {
                        const double rel_extra =
                            0.115 * static_cast<double>(M) + (M >= 8u ? 0.72 : 0.0);
                        const double cost_M = td + t0 * (1.0 + rel_extra);
                        const double rate_M = cum_E[M] / cost_M;
                        if (rate_M > best_rate) {
                            best_rate = rate_M;
                            m_star = M;
                        }
                    }
                    sel.resize(1u + m_star);
                    const int32_t keep_sz = static_cast<int32_t>(sel.size());
                    for (auto& node : sel) {
                        node.children.erase(
                            std::remove_if(node.children.begin(), node.children.end(),
                                           [keep_sz](int32_t ch) { return ch >= keep_sz; }),
                            node.children.end());
                    }

                    // Horton-Strahler ordering: compute subtree_size bottom-up and sort children by
                    // ascending subtree_size (tie-break ascending edge_prob) so the heaviest subtree
                    // is visited LAST in pre-order DFS. Guarantees max_live_regs(N) <= floor(log2(N)) = 4
                    // for all N <= 16 trees.
                    for (int32_t u = static_cast<int32_t>(sel.size()) - 1; u >= 0; --u) {
                        int32_t sz = 1;
                        for (const int32_t ch : sel[static_cast<size_t>(u)].children) {
                            sz += sel[static_cast<size_t>(ch)].subtree_size;
                        }
                        sel[static_cast<size_t>(u)].subtree_size = sz;
                    }
                    for (auto& node : sel) {
                        std::sort(node.children.begin(), node.children.end(),
                                  [&sel](int32_t a, int32_t b) {
                                      const auto& na = sel[static_cast<size_t>(a)];
                                      const auto& nb = sel[static_cast<size_t>(b)];
                                      if (na.subtree_size != nb.subtree_size) {
                                          return na.subtree_size < nb.subtree_size;
                                      }
                                      return na.edge_prob < nb.edge_prob;
                                  });
                    }
                    proposals.reserve(sel.size() - 1u);
                    std::function<void(int32_t, int32_t)> dfs = [&](int32_t u_idx, int32_t dfs_parent_idx) {
                        const TreeNode& u = sel[static_cast<size_t>(u_idx)];
                        int32_t my_dfs_idx = 0;
                        if (u_idx != 0) {
                            my_dfs_idx = static_cast<int32_t>(proposals.size() + 1u);
                            DraftProposal prop;
                            prop.token = u.token;
                            prop.is_point_mass = true;
                            prop.q_selected = u.edge_prob;
                            prop.tree_parent = dfs_parent_idx;
                            prop.tree_depth = u.depth;
                            proposals.push_back(std::move(prop));
                        }
                        for (const int32_t ch : u.children) {
                            dfs(ch, my_dfs_idx);
                        }
                    };
                    dfs(0, -1);
                    return proposals;
                }
            }
        }
        const bool want_greedy = (params.temperature <= 0.0f) || !sl.filter_sampler;
        std::vector<float> probs(static_cast<size_t>(top_k), 0.0f);
        std::vector<TokenProb> filtered_q;
        std::vector<int32_t> sorted_idx(static_cast<size_t>(top_k), 0);
        std::uniform_real_distribution<double> udist(0.0, 1.0);

        int32_t predecessor = 0;
        const bool moe_verify_io = moe_offload_active_ || llama_has_ext_moe_cache(ctx_);
        for (uint32_t i = 1; i < n_block && proposals.size() < std::min(n_draft, max_linear_slots); ++i) {
            const float* row = llama_get_embeddings_nextn_ith(draft_ctx_, blk_bidxs[i]);
            if (!row) break;
            const float* scores = row + top_k + static_cast<size_t>(predecessor) * static_cast<size_t>(top_k);
            const int32_t prev_k = predecessor;
            predecessor = static_cast<int32_t>(
                std::distance(scores, std::max_element(scores, scores + top_k)));

            float p_max_t1 = 1.0f;
            float top_q_unused = 0.0f;
            float p1_tail_unused = 0.0f;
            if (!want_greedy) {
                if (!compute_dflash2_filtered_q(
                        row, prev_k, top_k, nullptr, 0,
                        filtered_q, probs, p_max_t1, top_q_unused, p1_tail_unused)) {
                    break;
                }
                if (dspark_p_min_explicit_) {
                    if (dspark_p_min_ > 0.0f && p_max_t1 < dspark_p_min_) {
                        break;
                    }
                } else if (p_max_t1 < (i == 1 ? 0.06f : (moe_verify_io ? 0.10f : 0.07f))) {
                    break;
                }
            } else if (dspark_p_min_ > 0.0f || !dspark_p_min_explicit_) {
                float sum_t1 = 0.0f;
                for (int32_t k = 0; k < top_k; ++k) {
                    const float diff = scores[k] - scores[predecessor];
                    sum_t1 += std::exp(diff);
                }
                if (sum_t1 <= 0.0f || !std::isfinite(sum_t1)) {
                    break;
                }
                p_max_t1 = 1.0f / sum_t1;
                if (dspark_p_min_explicit_) {
                    if (dspark_p_min_ > 0.0f && p_max_t1 < dspark_p_min_) {
                        break;
                    }
                } else if (p_max_t1 < (i == 1 ? 0.06f : (moe_verify_io ? 0.10f : 0.07f))) {
                    break;
                }
            }

            DraftProposal prop;
            if (want_greedy) {
                prop.token = static_cast<int32_t>(row[predecessor]);
                prop.is_point_mass = true;
                prop.q_selected = 1.0f;
            } else {
                for (int32_t k = 0; k < top_k; ++k) {
                    sorted_idx[static_cast<size_t>(k)] = k;
                }
                std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) {
                    if (row[a] != row[b]) return row[a] < row[b];
                    return a < b;
                });
                int32_t picked_k = -1;
                int32_t last_nonzero_k = -1;
                double u = udist(sl.spec_rng);
                for (const int32_t k : sorted_idx) {
                    const float pk = probs[static_cast<size_t>(k)];
                    if (pk <= 0.0f) continue;
                    last_nonzero_k = k;
                    u -= static_cast<double>(pk);
                    if (u < 0.0) {
                        picked_k = k;
                        break;
                    }
                }
                if (picked_k < 0) picked_k = last_nonzero_k;
                if (picked_k < 0) break;
                predecessor = picked_k;
                prop.token = static_cast<int32_t>(row[predecessor]);
                prop.is_point_mass = false;
                prop.q_probs = std::move(filtered_q);
                prop.q_selected = probs[static_cast<size_t>(predecessor)];
            }
            if (prop.token < 0 || prop.token >= n_vocab) {
                break;
            }
            proposals.push_back(std::move(prop));
            if (llama_vocab_is_eog(vocab_, proposals.back().token)) {
                break;
            }
        }
        return proposals;
    }

    // Standard DFlash v1: read block logits at positions 1..n_block-1
    const bool want_greedy = (params.temperature <= 0.0f);
    SamplerPtr owned_filter(nullptr, llama_sampler_free);
    llama_sampler* d_filter = nullptr;
    const llama_token sup_tid =
        (sl.suppress_think_open && think_token_id_ >= 0 &&
         (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
            ? static_cast<llama_token>(think_token_id_)
            : LLAMA_TOKEN_NULL;
    const llama_token sup_close_tid =
        (sl.think_closed && close_think_token_id_ >= 0 &&
         (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
            ? static_cast<llama_token>(close_think_token_id_)
            : LLAMA_TOKEN_NULL;
    if (!want_greedy) {
        d_filter = resolve_draft_filter_chain(
            vocab_, draft_vocab_ ? draft_vocab_ : vocab_, params, sl.filter_sampler, owned_filter,
            think_token_id_ >= 0 ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL,
            &sl.suppress_think_open,
            close_think_token_id_ >= 0 ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL,
            &sl.think_closed);
    }

    std::vector<llama_token_data> cand_scratch;
    for (uint32_t i = 1; i < n_block && proposals.size() < n_draft; ++i) {
        const float* d_logits = llama_get_logits_ith(draft_ctx_, blk_bidxs[i]);
        if (!d_logits || n_vocab <= 0) break;

        DraftProposal prop;
        if (want_greedy || !d_filter) {
            const int32_t best_id = fast_greedy_argmax(d_logits, n_vocab, sup_tid, sup_close_tid);
            if (dspark_p_min_ > 0.0f) {
                const float max_l = d_logits[best_id];
                double sum_e = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    if (v == sup_tid || v == sup_close_tid) continue;
                    sum_e += std::exp(static_cast<double>(d_logits[v] - max_l));
                }
                if (sum_e <= 0.0 || (1.0 / sum_e) < static_cast<double>(dspark_p_min_)) {
                    break;
                }
            }
            prop.token = best_id;
            prop.is_point_mass = true;
            prop.q_selected = 1.0f;
        } else {
            compute_sparse_filtered_probs(
                d_filter, d_logits, n_vocab, params, cand_scratch, prop.q_probs, sup_tid, nullptr, 0, sup_close_tid);
            if (prop.q_probs.empty()) break;
            if (dspark_p_min_ > 0.0f) {
                float pmax = 0.0f;
                for (const auto& tp : prop.q_probs) {
                    if (tp.p > pmax) pmax = tp.p;
                }
                if (pmax < dspark_p_min_) break;
            }
            prop.token = sample_from_sparse_weights(prop.q_probs, sl.spec_rng);
            prop.is_point_mass = false;
            prop.q_selected = lookup_sparse_prob(prop.q_probs, prop.token);
            if (stateful) {
                llama_sampler_accept(d_filter, prop.token);
            }
        }
        proposals.push_back(std::move(prop));
        if (llama_vocab_is_eog(vocab_, proposals.back().token)) {
            break;
        }
    }
    return proposals;
}

std::vector<LlamaEngine::DraftProposal> LlamaEngine::propose_draft_tokens(
    Slot& sl,
    llama_batch_ext* draft_batch,
    llama_batch_ext* mtp_batch,
    uint32_t max_draft,
    llama_batch_ext* l1_batch) const {

    std::vector<DraftProposal> proposals;
    sl.last_draft_was_pure_ngram = false;
    if (max_draft == 0 || !sl.req || !sl.has_next_token || !supports_spec_rollback_) {
        return proposals;
    }

    const bool use_ngram = opts_.spec_ngram || sl.req->params.spec_ngram_override;

    // 0. Built-in MTP Self-Speculative Proposer (GPU-resident draft layer, 0 SSD reads)
    if (mtp_ctx_ != nullptr && mtp_batch != nullptr) {
        uint32_t neural_cap = std::min<uint32_t>(max_draft, effective_mtp_neural_cap(moe_offload_active_));
        const char* env_md = std::getenv("PHOLLAMA_MTP_MAX_DRAFT");
        if (sl.req->params.temperature > 0.0f && (env_md == nullptr || *env_md == '\0')) {
            uint32_t stoch_cap = 1u;
            if (moe_offload_active_) {
                stoch_cap = (sl.spec_acc_ema >= 0.55) ? 4u : 3u;
            }
            neural_cap = std::min<uint32_t>(max_draft, stoch_cap);
        }
        proposals = propose_mtp_tokens(sl, mtp_batch, neural_cap);
        if (!proposals.empty()) {
            if ((moe_offload_active_ && proposals.size() >= 2) || !use_ngram || proposals.size() >= max_draft ||
                llama_vocab_is_eog(vocab_, static_cast<llama_token>(proposals.back().token))) {
                return proposals;
            }
        }
    }

    // 0B. Native DSpark Semi-Autoregressive Speculative Proposer (3-layer drafter + Confidence Head)
    if (proposals.empty() && draft_is_dspark_ && draft_ctx_ != nullptr && draft_batch != nullptr) {
        proposals = propose_dspark_tokens(sl, draft_batch, max_draft);
        if (!proposals.empty()) {
            return proposals;
        }
    }

    // 0C. Standard DFlash / DFlash2 Block-Diffusion Speculative Proposer
    if (proposals.empty() && draft_is_dflash_family_ && !draft_is_dspark_ &&
        draft_ctx_ != nullptr && draft_batch != nullptr) {
        proposals = propose_dflash_tokens(sl, draft_batch, max_draft);
        if (!proposals.empty()) {
            return proposals;
        }
    }

    // Build full logical token sequence up to and including sl.next_token
    std::vector<uint32_t> history;
    if (!sl.cached_tokens.empty()) {
        history = sl.cached_tokens;
    } else {
        history.assign(sl.req->prompt.begin(),
                       sl.req->prompt.begin() + std::min(sl.prompt_cursor, sl.req->prompt.size()));
        for (uint32_t gt : sl.req->result.token_ids) {
            history.push_back(gt);
        }
        if (!history.empty() && static_cast<int32_t>(history.back()) == sl.next_token) {
            history.pop_back();
        }
    }
    history.push_back(static_cast<uint32_t>(sl.next_token));

    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    const bool history_has_media = vision_sched::contains_media_sentinel(history);

    // 1. Companion Draft GGUF Model Speculative Proposer
    if (proposals.empty() && !history_has_media && !draft_is_dflash_family_ && supports_partial_seq_rm_ &&
        draft_ctx_ != nullptr && draft_batch != nullptr &&
        history.size() + max_draft < draft_n_ctx_per_slot_) {
        llama_memory_t dmem = llama_get_memory(draft_ctx_);
        size_t lcp = longest_common_prefix(sl.draft_cached_tokens, history);
        if (lcp == history.size() && lcp > 0) {
            --lcp; // Re-evaluate the final token so draft_ctx_ outputs fresh logits
        }

        if (lcp < sl.draft_cached_tokens.size()) {
            if (!llama_memory_seq_rm(dmem, sl.seq_id, static_cast<llama_pos>(lcp), -1)) {
                llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
                lcp = 0;
            }
            sl.draft_cached_tokens.resize(lcp);
        }

        bool draft_ok = true;
        int32_t last_out_bidx = -1;
        size_t cur = lcp;
        while (cur < history.size()) {
            llama_batch_ext_clear(draft_batch);
            size_t take = std::min<size_t>(history.size() - cur, draft_n_batch_);
            for (size_t j = 0; j < take; ++j) {
                size_t p = cur + j;
                int32_t bidx = llama_batch_ext_add_token(
                    draft_batch, sl.seq_id, static_cast<llama_token>(history[p]));
                if (bidx < 0) {
                    draft_ok = false;
                    break;
                }
                llama_pos pos_arr[4] = {
                    static_cast<llama_pos>(p),
                    static_cast<llama_pos>(p),
                    static_cast<llama_pos>(p),
                    0};
                llama_batch_ext_set_pos(draft_batch, bidx, pos_arr);
                bool is_final = (p + 1 == history.size());
                llama_batch_ext_set_output_logits(draft_batch, bidx, is_final);
                if (is_final) last_out_bidx = bidx;
            }
            if (!draft_ok) break;

            int32_t rc = llama_process(draft_ctx_, LLAMA_PROCESS_TYPE_DECODE, draft_batch);
            if (rc != 0) {
                llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
                sl.draft_cached_tokens.clear();
                draft_ok = false;
                break;
            }
            for (size_t j = 0; j < take; ++j) {
                sl.draft_cached_tokens.push_back(history[cur + j]);
            }
            cur += take;
        }

        if (draft_ok && last_out_bidx >= 0) {
            const llama_token companion_sup_tid =
                (sl.suppress_think_open && think_token_id_ >= 0 &&
                 (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
                    ? static_cast<llama_token>(think_token_id_)
                    : LLAMA_TOKEN_NULL;
            const llama_token companion_sup_close_tid =
                (sl.think_closed && close_think_token_id_ >= 0 &&
                 (draft_vocab_ == nullptr || draft_vocab_ == vocab_))
                    ? static_cast<llama_token>(close_think_token_id_)
                    : LLAMA_TOKEN_NULL;
            SamplerPtr owned_filter(nullptr, llama_sampler_free);
            llama_sampler* d_filter = resolve_draft_filter_chain(
                vocab_, draft_vocab_, sl.req->params, sl.filter_sampler, owned_filter,
                think_token_id_ >= 0 ? static_cast<llama_token>(think_token_id_) : LLAMA_TOKEN_NULL,
                &sl.suppress_think_open,
                close_think_token_id_ >= 0 ? static_cast<llama_token>(close_think_token_id_) : LLAMA_TOKEN_NULL,
                &sl.think_closed);
            std::vector<llama_token_data> cand_scratch;

            for (uint32_t step = 0; step < max_draft; ++step) {
                const float* d_logits = llama_get_logits_ith(draft_ctx_, last_out_bidx);
                if (!d_logits) break;

                DraftProposal prop;
                if (sl.req->params.temperature <= 0.0f || !d_filter) {
                    prop.token = (n_vocab > 0) ? fast_greedy_argmax(d_logits, n_vocab, companion_sup_tid, companion_sup_close_tid) : 0;
                    prop.is_point_mass = true;
                    prop.q_selected = 1.0f;
                } else {
                    compute_sparse_filtered_probs(
                        d_filter, d_logits, n_vocab, sl.req->params, cand_scratch, prop.q_probs, companion_sup_tid, nullptr, 0, companion_sup_close_tid);
                    prop.token = sample_from_sparse_weights(prop.q_probs, sl.spec_rng);
                    prop.is_point_mass = false;
                    prop.q_selected = lookup_sparse_prob(prop.q_probs, prop.token);
                    if (owned_filter) llama_sampler_accept(d_filter, prop.token);
                }

                proposals.push_back(std::move(prop));
                int32_t chosen_dtok = proposals.back().token;

                if (llama_vocab_is_eog(vocab_, chosen_dtok) || step + 1 == max_draft) {
                    break;
                }

                // Advance draft model by 1 token
                llama_batch_ext_clear(draft_batch);
                size_t dpos = sl.draft_cached_tokens.size();
                int32_t nbidx = llama_batch_ext_add_token(draft_batch, sl.seq_id, chosen_dtok);
                if (nbidx < 0) break;
                llama_pos pos_arr[4] = {
                    static_cast<llama_pos>(dpos),
                    static_cast<llama_pos>(dpos),
                    static_cast<llama_pos>(dpos),
                    0};
                llama_batch_ext_set_pos(draft_batch, nbidx, pos_arr);
                llama_batch_ext_set_output_logits(draft_batch, nbidx, true);
                if (llama_process(draft_ctx_, LLAMA_PROCESS_TYPE_DECODE, draft_batch) != 0) {
                    break;
                }
                sl.draft_cached_tokens.push_back(static_cast<uint32_t>(chosen_dtok));
                last_out_bidx = nbidx;
            }

            if (!proposals.empty()) {
                return proposals;
            }
        }
    }

    // 1B. L1-VRAM-only Zero-I/O Self-Speculative Proposer (shared target model KV/weights, readonly MoE L1)
    if (proposals.empty() && l1_self_spec_enabled_ && l1_batch != nullptr) {
        proposals = propose_l1_self_spec_tokens(sl, l1_batch, max_draft);
        if (!proposals.empty()) {
            return proposals;
        }
    }

    // 2. O(1) Rolling-Hash Suffix N-gram Proposer & MTP+N-gram Hybrid Tail Chainer
    if (use_ngram && proposals.size() < max_draft && history.size() >= std::max<size_t>(2, opts_.spec_ngram_min + 1)) {
        const size_t H_real = history.size();

        // Incrementally maintain per-slot O(1) 4-way recent-position hash table over history[0 .. H_real - 1]
        uint64_t sig = 0xCBF29CE484222325ULL;
        const size_t sig_n = std::min<size_t>(H_real, 8);
        for (size_t i = 0; i < sig_n; ++i) {
            sig = (sig ^ static_cast<uint64_t>(history[i])) * 0x100000001B3ULL;
        }
        if (sl.ngram_buckets.size() != Slot::kNgramBuckets ||
            sl.ngram_indexed_len > H_real ||
            sl.ngram_prefix_sig != sig) {
            sl.ngram_buckets.assign(Slot::kNgramBuckets, Slot::NgramBucket{});
            sl.ngram_indexed_len = 0;
            sl.ngram_prefix_sig = sig;
        }

        const uint32_t idx_n_min = std::max<uint32_t>(1u, std::min<uint32_t>(opts_.spec_ngram_min, 4u));
        const uint32_t idx_n_max = std::min<uint32_t>(std::max<uint32_t>(idx_n_min, opts_.spec_ngram_max), 4u);
        // Index all positions pos whose n-gram PLUS at least 1 continuation token lies inside history[0..H_real-1]
        for (uint32_t n = idx_n_min; n <= idx_n_max; ++n) {
            if (H_real <= n) continue;
            const size_t max_pos = H_real - n; // pos < max_pos guarantees pos + n < H_real
            const size_t start_pos = (sl.ngram_indexed_len > n) ? (sl.ngram_indexed_len - n) : 0;
            for (size_t pos = start_pos; pos < max_pos; ++pos) {
                bool has_sent = false;
                for (uint32_t j = 0; j <= n; ++j) {
                    if (vision_sched::is_media_sentinel(history[pos + j])) {
                        has_sent = true;
                        break;
                    }
                }
                if (has_sent) continue;
                const uint64_t h = hash_ngram_tokens(history.data() + pos, n);
                auto& b = sl.ngram_buckets[h & (Slot::kNgramBuckets - 1)];
                // Avoid duplicate insertion when re-visiting the overlap boundary
                bool dup = false;
                for (uint8_t c = 0; c < b.count; ++c) {
                    if (b.pos[c] == static_cast<uint32_t>(pos)) { dup = true; break; }
                }
                if (!dup) {
                    b.pos[b.head & 3u] = static_cast<uint32_t>(pos);
                    b.head = static_cast<uint8_t>((b.head + 1u) & 3u);
                    if (b.count < 4u) ++b.count;
                }
            }
        }
        sl.ngram_indexed_len = H_real;

        // If MTP already drafted k > 0 tokens, append them virtually to form the lookup suffix
        const size_t existing_mtp = proposals.size();
        if (existing_mtp > 0) {
            for (const auto& mp : proposals) {
                history.push_back(static_cast<uint32_t>(mp.token));
            }
        }
        const size_t H_virt = history.size();

        uint32_t n_min = std::max<uint32_t>(1u, opts_.spec_ngram_min);
        uint32_t n_max = std::max<uint32_t>(n_min, opts_.spec_ngram_max);
        // Require >=3-gram high-precision suffix match when chaining onto MTP or after 2 consecutive 2-gram misses
        if (existing_mtp > 0 && n_max >= 3u) {
            n_min = std::max<uint32_t>(n_min, 3u);
        } else if (existing_mtp == 0 && n_min == 2u && n_max >= 3u && sl.ngram_consec_rejects >= 2u) {
            n_min = 3u;
        }

        if (H_virt > n_min) {
            const uint32_t upper_n = static_cast<uint32_t>(std::min<size_t>(n_max, H_virt - 1));
            const size_t rem_budget = max_draft - existing_mtp;

            for (uint32_t n = upper_n; n >= n_min; --n) {
                const uint32_t* needle = history.data() + (H_virt - n);
                int64_t matched_pos = -1;

                if (n <= 4u) {
                    const uint64_t h = hash_ngram_tokens(needle, n);
                    const auto& b = sl.ngram_buckets[h & (Slot::kNgramBuckets - 1)];
                    // Probe from newest to oldest recorded occurrence
                    for (uint8_t step = 0; step < b.count; ++step) {
                        const uint8_t slot_idx = static_cast<uint8_t>((b.head + 4u - 1u - step) & 3u);
                        const size_t cand_pos = b.pos[slot_idx];
                        if (cand_pos + n < H_real &&
                            std::memcmp(history.data() + cand_pos, needle, n * sizeof(uint32_t)) == 0) {
                            matched_pos = static_cast<int64_t>(cand_pos);
                            break;
                        }
                    }
                } else if (H_real > n) {
                    const size_t max_scan = std::min<size_t>(H_real - n, 4096u);
                    const size_t floor_pos = (H_real - n) - max_scan;
                    for (size_t pos = H_real - n; pos > floor_pos;) {
                        --pos;
                        bool has_sent = false;
                        for (uint32_t j = 0; j <= n; ++j) {
                            if (vision_sched::is_media_sentinel(history[pos + j])) {
                                has_sent = true;
                                break;
                            }
                        }
                        if (has_sent) continue;
                        if (std::memcmp(history.data() + pos, needle, n * sizeof(uint32_t)) == 0) {
                            matched_pos = static_cast<int64_t>(pos);
                            break;
                        }
                    }
                }

                if (matched_pos >= 0) {
                    const size_t cont_start = static_cast<size_t>(matched_pos) + n;
                    size_t burst_cap = rem_budget;
                    if (existing_mtp == 0 && n == 2u && sl.ngram_hit_streak == 0u) {
                        burst_cap = std::min<size_t>(burst_cap, 4u);
                    }
                    const size_t avail = std::min<size_t>(burst_cap, H_real - cont_start);
                    for (size_t k = 0; k < avail; ++k) {
                        const uint32_t raw_dtok = history[cont_start + k];
                        if (vision_sched::is_media_sentinel(raw_dtok) ||
                            raw_dtok >= static_cast<uint32_t>(n_vocab)) {
                            break;
                        }
                        const int32_t dtok = static_cast<int32_t>(raw_dtok);
                        DraftProposal prop;
                        prop.token = dtok;
                        prop.is_point_mass = true;
                        prop.q_selected = 1.0f;
                        proposals.push_back(std::move(prop));
                        if (llama_vocab_is_eog(vocab_, dtok)) break;
                    }
                    if (proposals.size() > existing_mtp) {
                        if (existing_mtp == 0) {
                            sl.last_draft_was_pure_ngram = true;
                        }
                        const size_t ple_ctx_beg = (H_real > 8) ? (H_real - 8) : 0;
                        std::vector<llama_token> ng_ple;
                        ng_ple.reserve((H_real - ple_ctx_beg) + proposals.size());
                        for (size_t i = ple_ctx_beg; i < H_real; ++i) {
                            ng_ple.push_back(static_cast<llama_token>(history[i]));
                        }
                        const size_t add_n = proposals.size() - existing_mtp;
                        for (size_t i = existing_mtp; i < proposals.size(); ++i) {
                            ng_ple.push_back(static_cast<llama_token>(proposals[i].token));
                        }
                        llama_model_prefetch_ple_ngrams(model_, ng_ple.data(), ng_ple.size(), add_n);
                        break;
                    }
                }
                if (n == n_min) break;
            }
        }
    }

    return proposals;
}

bool LlamaEngine::try_grow_kv_context(uint32_t needed_total_ctx) const {
    if (!kv_grow_enabled_ || !ctx_ || n_ctx_total_ >= n_ctx_max_total_) {
        return false;
    }
    const uint32_t next_cap = compute_kv_grow_next_ctx(n_ctx_total_, needed_total_ctx, n_ctx_max_total_);
    if (next_cap <= n_ctx_total_) {
        return false;
    }
    const uint32_t old_cap = n_ctx_total_;
    if (!llama_context_kv_grow(ctx_, next_cap)) {
        return false;
    }
    n_ctx_total_ = llama_n_ctx(ctx_);
    {
        size_t head_dim = (n_head_ > 0 && n_embd_ > 0) ? static_cast<size_t>(n_embd_ / n_head_) : 64u;
        size_t n_kv_elems = static_cast<size_t>(std::max<int32_t>(1, n_head_kv_)) * head_dim;
        size_t layers_cnt = static_cast<size_t>(std::max<int32_t>(1, n_layer_));
        size_t row_k = ggml_row_size(static_cast<ggml_type>(effective_type_k_), static_cast<int64_t>(n_kv_elems));
        size_t row_v = ggml_row_size(static_cast<ggml_type>(effective_type_v_), static_cast<int64_t>(n_kv_elems));
        kv_pool_bytes_ = static_cast<size_t>(n_ctx_total_) * layers_cnt * (row_k + row_v);
    }
    llama_kv_runtime_stats kvs{};
    if (llama_get_kv_runtime_stats(ctx_, &kvs)) {
        kv_grow_events_ = kvs.kv_grow_events;
        if (kvs.kv_vram_bytes > 0) {
            vkv_gpu_bytes_actual_ = static_cast<size_t>(kvs.kv_vram_bytes);
        }
        if (kvs.kv_vram_bytes + kvs.kv_host_bytes > 0) {
            kv_pool_bytes_ = static_cast<size_t>(kvs.kv_vram_bytes + kvs.kv_host_bytes);
        }
    } else {
        kv_grow_events_++;
    }
    {
        std::lock_guard<std::mutex> tl(telemetry_mutex_);
        live_telemetry_.kv_bytes = kv_pool_bytes_;
    }
    if (!is_quiet_log()) {
        std::ostringstream oss;
        oss << "[phollama] KV cache grown: " << old_cap << " -> " << n_ctx_total_
            << " cells (max=" << n_ctx_max_total_ << ", event #" << kv_grow_events_ << ")\n";
        if (is_log_capture_enabled()) {
            push_engine_log(oss.str());
        } else {
            std::cerr << oss.str() << std::flush;
        }
    }
    return true;
}

void LlamaEngine::refresh_kv_runtime_stats_locked() const {
    if (!ctx_) return;
    llama_kv_runtime_stats kvs{};
    if (llama_get_kv_runtime_stats(ctx_, &kvs)) {
        kv_grow_events_ = kvs.kv_grow_events;
    }
}

JsonObject LlamaEngine::kv_runtime_stats_json() const {
    JsonObject o;
    llama_kv_runtime_stats kvs{};
    const bool ok = ctx_ && llama_get_kv_runtime_stats(ctx_, &kvs);
    o["kv_streaming"] = ok ? kvs.kv_streaming_enabled : kv_streaming_active_;
    o["kv_resident_layers"] = static_cast<int64_t>(ok ? kvs.kv_resident_layers : kv_resident_layers_actual_);
    o["kv_streamed_layers"] = static_cast<int64_t>(ok ? kvs.kv_streamed_layers : kv_streamed_layers_actual_);
    o["kv_grow"] = kv_grow_enabled_;
    o["kv_cur_capacity"] = static_cast<int64_t>(ok ? kvs.kv_cur_capacity : n_ctx_total_);
    o["kv_max_capacity"] = static_cast<int64_t>(n_ctx_max_total_);
    o["kv_grow_events"] = static_cast<int64_t>(ok ? kvs.kv_grow_events : kv_grow_events_);
    o["n_rot_k"] = static_cast<int64_t>(ok ? kvs.n_rot_k : kv_rot_k_);
    o["n_rot_v"] = static_cast<int64_t>(ok ? kvs.n_rot_v : kv_rot_v_);
    o["kv_vram_bytes"] = static_cast<int64_t>(ok ? kvs.kv_vram_bytes : 0);
    o["kv_host_bytes"] = static_cast<int64_t>(ok ? kvs.kv_host_bytes : 0);
    o["kv_stage_bytes"] = static_cast<int64_t>(ok ? kvs.kv_stage_bytes : 0);
    o["kv_stream_h2d_bytes"] = static_cast<int64_t>(ok ? kvs.kv_stream_h2d_bytes : 0);
    o["kv_stream_d2h_bytes"] = static_cast<int64_t>(ok ? kvs.kv_stream_d2h_bytes : 0);
    o["kv_stream_calls"] = static_cast<int64_t>(ok ? kvs.kv_stream_calls : 0);
    o["vkv_enabled"] = kv_virtual_active_;
    o["vkv_recall_events"] = static_cast<int64_t>(vkv_recall_events_);
    o["vkv_recall_blocks"] = static_cast<int64_t>(vkv_recall_blocks_);
    o["vkv_recall_us"] = static_cast<int64_t>(vkv_recall_us_);
    if (nvme_kv_store_) {
        const auto vst = nvme_kv_store_->stats();
        o["vkv_nvme_bytes"] = static_cast<int64_t>(vst.active_bytes);
        o["vkv_cold_blocks"] = static_cast<int64_t>(vst.total_physical_blocks - vst.free_physical_blocks);
        o["vkv_refresh_hits"] = static_cast<int64_t>(vst.refresh_hits);
        o["vkv_refresh_misses"] = static_cast<int64_t>(vst.refresh_misses);
        o["vkv_pread_blocks"] = static_cast<int64_t>(vst.pread_blocks);
        o["vkv_pread_us"] = static_cast<int64_t>(vst.pread_us);
    }
    return o;
}

void LlamaEngine::scheduler_loop() const {
    BatchExtGuard batch_guard(ctx_);
    BatchExtGuard draft_batch_guard(draft_ctx_);
    BatchExtGuard mtp_batch_guard(mtp_ctx_);
    BatchExtGuard l1_batch_guard(l1_self_spec_enabled_ ? ctx_ : nullptr);
    llama_batch_ext* batch = batch_guard.batch;
    llama_batch_ext* draft_batch = draft_batch_guard.batch;
    llama_batch_ext* mtp_batch = mtp_batch_guard.batch;
    llama_batch_ext* l1_batch = l1_batch_guard.batch;
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_t draft_mem = draft_ctx_ ? llama_get_memory(draft_ctx_) : nullptr;
    llama_memory_t mtp_mem = mtp_ctx_ ? llama_get_memory(mtp_ctx_) : nullptr;

    const bool prof_decode = []() {
        const char* env = std::getenv("PHOLLAMA_PROFILE_DECODE");
        return env != nullptr && env[0] == '1';
    }();
    const bool adaptive_spec_enabled = []() {
        const char* env = std::getenv("PHOLLAMA_SPEC_ADAPTIVE");
        return !(env != nullptr && env[0] == '0');
    }();
    const uint32_t mtp_cap_cfg = effective_mtp_neural_cap(moe_offload_active_);
    const char* env_md = std::getenv("PHOLLAMA_MTP_MAX_DRAFT");
    const bool has_env_max_draft = (env_md != nullptr && *env_md != '\0');
    const bool use_l1_only = l1_self_spec_enabled_ && mtp_ctx_ == nullptr && draft_ctx_ == nullptr;
    auto effective_wanted_draft = [&](const ActiveRequest& r) -> uint32_t {
        if (use_l1_only && r.params.spec_n_draft < 0) {
            return l1_self_spec_draft_max_;
        }
        uint32_t wanted = (r.params.spec_n_draft >= 0)
                              ? static_cast<uint32_t>(r.params.spec_n_draft)
                              : opts_.spec_draft_max;
        const bool ngram_on = opts_.spec_ngram || r.params.spec_ngram_override;
        if (mtp_ctx_ != nullptr && !ngram_on) {
            wanted = std::min<uint32_t>(wanted, mtp_cap_cfg);
        }
        if (mtp_ctx_ != nullptr && !moe_offload_active_ && r.params.temperature > 0.0f &&
            r.params.spec_n_draft < 0 && !r.params.spec_ngram_override && !has_env_max_draft) {
            wanted = std::min<uint32_t>(wanted, 1u);
        }
        if ((moe_offload_active_ || effective_moe_cache_bytes_ > 0 || llama_has_ext_moe_cache(ctx_)) &&
            mtp_ctx_ == nullptr && draft_ctx_ == nullptr &&
            r.params.spec_n_draft < 0 && !opts_.spec_draft_max_explicit) {
            wanted = std::min<uint32_t>(wanted, 6u);
        }
        if (draft_is_dflash_family_) {
            const uint32_t ds_cap = dspark_sample_from_anchor_ ? dspark_block_size_ : std::max<uint32_t>(1u, dspark_block_size_ - 1u);
            wanted = std::min<uint32_t>(wanted, ds_cap);
            const char* env_max = draft_is_dspark_
                ? std::getenv("PHOLLAMA_DSPARK_MAX_DRAFT")
                : std::getenv("PHOLLAMA_DFLASH_MAX_DRAFT");
            if (env_max != nullptr && *env_max != '\0') {
                const int v = std::atoi(env_max);
                if (v >= 0) {
                    wanted = (r.params.spec_n_draft < 0)
                                 ? std::min<uint32_t>(static_cast<uint32_t>(v), ds_cap)
                                 : std::min<uint32_t>(wanted, static_cast<uint32_t>(v));
                }
            }
        }
        return wanted;
    };

    auto snapshot_to_radix = [&](int32_t src_seq_id,
                                 const std::vector<uint32_t>& tokens,
                                 const std::vector<int32_t>& cell_next_pos = {}) {
        if (!opts_.enable_prefix_cache || !supports_partial_seq_rm_ || tokens.size() < 2) {
            return;
        }
        if (free_radix_seq_ids_.empty() && radix_entries_.empty()) {
            return;
        }
        const int32_t cut_pos = vision_sched::slot_pos_for_cut(cell_next_pos, tokens.size());

        // Check if an existing RadixEntry already covers or is extended by `tokens`
        for (auto& entry : radix_entries_) {
            size_t lcp = longest_common_prefix(entry.tokens, tokens);
            if (lcp == tokens.size() && entry.cell_next_pos == cell_next_pos) {
                entry.last_used_tick = ++radix_tick_;
                return;
            }
            if (lcp == entry.tokens.size() && tokens.size() > entry.tokens.size() &&
                entry.cell_next_pos.size() <= cell_next_pos.size() &&
                (entry.cell_next_pos.empty() ||
                 std::equal(entry.cell_next_pos.begin(), entry.cell_next_pos.end(), cell_next_pos.begin()))) {
                llama_memory_seq_rm(mem, entry.seq_id, -1, -1);
                llama_memory_seq_cp(mem, src_seq_id, entry.seq_id, 0, static_cast<llama_pos>(cut_pos));
                entry.tokens = tokens;
                entry.cell_next_pos = cell_next_pos;
                entry.last_used_tick = ++radix_tick_;
                return;
            }
        }

        int32_t dst_seq = -1;
        if (!free_radix_seq_ids_.empty()) {
            dst_seq = free_radix_seq_ids_.back();
            free_radix_seq_ids_.pop_back();
        } else if (!radix_entries_.empty()) {
            size_t victim_idx = 0;
            for (size_t i = 1; i < radix_entries_.size(); ++i) {
                if (radix_entries_[i].last_used_tick < radix_entries_[victim_idx].last_used_tick) {
                    victim_idx = i;
                }
            }
            dst_seq = radix_entries_[victim_idx].seq_id;
            llama_memory_seq_rm(mem, dst_seq, -1, -1);
            radix_entries_.erase(radix_entries_.begin() + static_cast<ptrdiff_t>(victim_idx));
        }

        if (dst_seq >= 0) {
            llama_memory_seq_rm(mem, dst_seq, -1, -1);
            llama_memory_seq_cp(mem, src_seq_id, dst_seq, 0, static_cast<llama_pos>(cut_pos));
            RadixEntry ne;
            ne.seq_id = dst_seq;
            ne.tokens = tokens;
            ne.cell_next_pos = cell_next_pos;
            ne.last_used_tick = ++radix_tick_;
            radix_entries_.push_back(std::move(ne));
        }
        radix_entry_count_atomic_.store(radix_entries_.size(), std::memory_order_relaxed);
    };

    auto save_hybrid_radix_blob = [&](const std::vector<uint32_t>& tokens,
                                      std::vector<uint8_t> ctx_blob,
                                      std::vector<float> pend_h,
                                      std::vector<uint8_t> mtp_blob,
                                      std::vector<int32_t> cell_next_pos = {},
                                      std::vector<uint8_t> dflash_blob = {},
                                      size_t dflash_kv_min_pos = 0,
                                      bool has_dflash_state = false,
                                      VkvSnapshotHandle vkv_snapshot = {}) {
        if (!opts_.enable_prefix_cache || supports_partial_seq_rm_ || hybrid_radix_capacity_ == 0 ||
            tokens.size() < 8 || ctx_blob.empty() ||
            ctx_blob.size() + dflash_blob.size() > hybrid_radix_max_bytes_) {
            if (prof_decode) {
                std::fprintf(stderr, "[prefix-ckpt] skip save: toks=%zu blob=%zu df=%zu max=%zu cap=%zu\n",
                             tokens.size(), ctx_blob.size(), dflash_blob.size(),
                             hybrid_radix_max_bytes_, hybrid_radix_capacity_);
            }
            return;
        }
        for (auto& e : hybrid_radix_entries_) {
            if (e.tokens == tokens ||
                is_redundant_post_think_hybrid_prefix(e.tokens, tokens, think_token_id_)) {
                e.last_used_tick = ++radix_tick_;
                if (e.tokens == tokens && !e.has_dflash_state && has_dflash_state && !dflash_blob.empty()) {
                    e.dflash_blob = std::move(dflash_blob);
                    e.dflash_kv_min_pos = dflash_kv_min_pos;
                    e.has_dflash_state = true;
                }
                return;
            }
        }
        const size_t new_bytes = ctx_blob.size() + mtp_blob.size() + dflash_blob.size();
        auto calc_total_bytes = [&]() {
            size_t tot = 0;
            for (const auto& e : hybrid_radix_entries_) {
                tot += e.ctx_blob.size() + e.mtp_blob.size() + e.dflash_blob.size();
            }
            return tot;
        };
        std::vector<uint64_t> protected_ids;
        if (!hybrid_radix_entries_.empty() &&
            (hybrid_radix_entries_.size() >= hybrid_radix_capacity_ ||
             calc_total_bytes() + new_bytes > hybrid_radix_max_bytes_)) {
            std::vector<std::shared_ptr<ActiveRequest>> queued_reqs;
            {
                std::lock_guard<std::mutex> qlk(sched_mutex_);
                queued_reqs.assign(pending_queue_.begin(), pending_queue_.end());
            }
            for (const auto& qreq : queued_reqs) {
                if (!qreq || qreq->prompt.size() < 8) continue;
                size_t best_lcp = 0;
                uint64_t best_eid = 0;
                for (const auto& he : hybrid_radix_entries_) {
                    if (he.tokens.size() >= qreq->prompt.size() || he.tokens.size() <= best_lcp) continue;
                    if (longest_common_prefix(he.tokens, qreq->prompt) == he.tokens.size()) {
                        best_lcp = he.tokens.size();
                        best_eid = he.entry_id;
                    }
                }
                if (best_eid != 0) protected_ids.push_back(best_eid);
            }
        }
        while (!hybrid_radix_entries_.empty() &&
               (hybrid_radix_entries_.size() >= hybrid_radix_capacity_ ||
                calc_total_bytes() + new_bytes > hybrid_radix_max_bytes_)) {
            std::vector<uint64_t> eids;
            std::vector<uint64_t> eticks;
            eids.reserve(hybrid_radix_entries_.size());
            eticks.reserve(hybrid_radix_entries_.size());
            for (const auto& he : hybrid_radix_entries_) {
                eids.push_back(he.entry_id);
                eticks.push_back(he.last_used_tick);
            }
            const size_t victim = select_hybrid_radix_victim_index(eids, eticks, protected_ids);
            hybrid_radix_entries_.erase(hybrid_radix_entries_.begin() + static_cast<ptrdiff_t>(victim));
        }

        const size_t saved_sz = ctx_blob.size();
        const size_t saved_df = dflash_blob.size();
        hybrid_radix_entries_.push_back(HybridRadixEntry{
            next_hybrid_radix_entry_id_++,
            tokens, std::move(cell_next_pos), std::move(ctx_blob), std::move(pend_h), std::move(mtp_blob),
            std::move(dflash_blob), dflash_kv_min_pos, has_dflash_state,
            std::move(vkv_snapshot),
            ++radix_tick_});
        radix_entry_count_atomic_.store(hybrid_radix_entries_.size(), std::memory_order_relaxed);
        if (prof_decode) {
            std::fprintf(stderr, "[prefix-ckpt] saved hybrid entry: toks=%zu blob=%zu df=%zu bytes entries=%zu\n",
                         tokens.size(), saved_sz, saved_df, hybrid_radix_entries_.size());
        }
    };

    auto snapshot_prefill_caches = [&](const Slot& sl,
                                       const std::vector<uint32_t>& tokens,
                                       size_t cached_prompt_tokens) {
        if (!opts_.enable_prefix_cache) {
            return;
        }
        bool need_hybrid = false;
        if (!supports_partial_seq_rm_ && hybrid_radix_capacity_ > 0 && tokens.size() >= 8) {
            bool already = false;
            for (auto& entry : hybrid_radix_entries_) {
                if (entry.tokens == tokens ||
                    is_redundant_post_think_hybrid_prefix(entry.tokens, tokens, think_token_id_)) {
                    entry.last_used_tick = ++radix_tick_;
                    already = true;
                    break;
                }
            }
            need_hybrid = !already;
        }

        const bool has_media_sent = vision_sched::contains_media_sentinel(tokens);
        const size_t min_disk_len = supports_partial_seq_rm_ ? 64u : 32u;
        const bool need_disk =
            !has_media_sent &&
            !kv_virtual_active_ &&
            kv_disk_cache_ &&
            tokens.size() >= min_disk_len &&
            tokens.size() >= cached_prompt_tokens + min_disk_len &&
            !kv_disk_cache_->has_exact_entry(tokens);

        // F8: collect chunks (>= 48 tokens) whose KV state is not stored yet.
        std::vector<TokenChunkSpan> missing_mod_spans;
        if (!has_media_sent && opts_.enable_modular_kv && supports_partial_seq_rm_ && modular_kv_store_ &&
            tokens.size() >= 48 && !(sl.req && sl.req->capture_logits_only)) {
            for (const TokenChunkSpan& c : segment_tokens_modular(tokens, structural_break_tids_)) {
                if (c.length < 48) continue;
                if (modular_kv_store_->contains(tokens.data() + c.start, c.length)) continue;
                missing_mod_spans.push_back(c);
                if (missing_mod_spans.size() >= 16) break;
            }
        }

        if (!need_hybrid && !need_disk && missing_mod_spans.empty()) {
            return;
        }

        const size_t seq_sz = llama_state_seq_get_size(ctx_, sl.seq_id);
        if (seq_sz == 0) {
            return;
        }
        std::vector<uint8_t> ctx_blob(seq_sz);
        const size_t got = llama_state_seq_get_data(ctx_, ctx_blob.data(), seq_sz, sl.seq_id);
        if (got != seq_sz) {
            return;
        }

        // F8: slice per-chunk KV states out of the full sequence blob into the modular store.
        for (const TokenChunkSpan& c : missing_mod_spans) {
            std::vector<uint8_t> chunk_blob;
            uint16_t hk_off = 0;
            uint16_t hk_len = 0;
            if (!slice_llama_seq_state_chunk(ctx_blob, static_cast<uint32_t>(c.start),
                                             static_cast<uint32_t>(c.start + c.length), chunk_blob, &hk_off,
                                             &hk_len)) {
                continue;
            }
            std::vector<uint32_t> ctoks(tokens.begin() + static_cast<ptrdiff_t>(c.start),
                                        tokens.begin() + static_cast<ptrdiff_t>(c.start + c.length));
            if (kv_disk_cache_ && !kv_disk_cache_->has_modular_chunk(ctoks.data(), ctoks.size())) {
                enqueue_modular_chunk_save(ctoks, static_cast<uint32_t>(c.start), hk_off, hk_len, chunk_blob);
            }
            modular_kv_store_->put(ctoks, static_cast<uint32_t>(c.start), hk_off, hk_len, std::move(chunk_blob));
        }
        if (!need_hybrid && !need_disk) {
            return;
        }

        std::vector<uint8_t> mtp_blob;
        std::vector<float> pend_h;
        const bool mtp_synced_ok = (mtp_ctx_ && sl.mtp_kv_synced);
        if (mtp_synced_ok) {
            const size_t mtp_sz = llama_state_seq_get_size(mtp_ctx_, sl.seq_id);
            if (mtp_sz > 0) {
                mtp_blob.resize(mtp_sz);
                const size_t mgot = llama_state_seq_get_data(mtp_ctx_, mtp_blob.data(), mtp_sz, sl.seq_id);
                if (mgot != mtp_sz) {
                    mtp_blob.clear();
                }
            }
            if (sl.mtp_pending_h.size() == mtp_n_embd_) {
                pend_h = sl.mtp_pending_h;
            }
        }

        std::vector<uint8_t> dflash_blob;
        size_t dflash_min_pos = 0;
        bool has_dflash_state = false;
        const bool dflash_swa_cov_ok =
            (dspark_swa_win_ == 0) ||
            (sl.dspark_kv_min_pos == 0) ||
            (tokens.size() >= sl.dspark_kv_min_pos + static_cast<size_t>(dspark_swa_win_));
        if (draft_is_dflash_family_ && draft_ctx_ && sl.dspark_synced && dflash_swa_cov_ok &&
            sl.draft_cached_tokens.size() == tokens.size() &&
            std::equal(tokens.begin(), tokens.end(), sl.draft_cached_tokens.begin())) {
            const size_t df_sz = llama_state_seq_get_size(draft_ctx_, sl.seq_id);
            if (df_sz > 0) {
                dflash_blob.resize(df_sz);
                const size_t df_got = llama_state_seq_get_data(draft_ctx_, dflash_blob.data(), df_sz, sl.seq_id);
                if (df_got == df_sz) {
                    dflash_min_pos = sl.dspark_kv_min_pos;
                    has_dflash_state = true;
                } else {
                    dflash_blob.clear();
                }
            }
        }

        if (need_disk) {
            std::vector<uint8_t> disk_payload;
            if (mtp_synced_ok) {
                disk_payload = encode_disk_kv_with_mtp(ctx_blob, sl.mtp_pending_h, mtp_blob);
            } else if (!need_hybrid || seq_sz > hybrid_radix_max_bytes_) {
                disk_payload = std::move(ctx_blob);
                ctx_blob.clear();
            } else {
                disk_payload = ctx_blob;
            }
            if (has_dflash_state && !dflash_blob.empty()) {
                disk_payload = encode_disk_kv_with_dflash(
                    disk_payload, static_cast<uint64_t>(dflash_min_pos), dflash_blob);
            }
            enqueue_kv_disk_save(tokens, std::move(disk_payload), !supports_partial_seq_rm_);
        }

        if (need_hybrid) {
            VkvSnapshotHandle vkv_snapshot;
            if (kv_virtual_active_ && vkv_session_ &&
                ctx_blob.size() + dflash_blob.size() <= hybrid_radix_max_bytes_) {
                vkv_snapshot = vkv_session_->create_snapshot(static_cast<uint32_t>(sl.seq_id));
            }
            save_hybrid_radix_blob(tokens, std::move(ctx_blob), std::move(pend_h), std::move(mtp_blob),
                                   sl.cached_cell_next_pos, std::move(dflash_blob), dflash_min_pos, has_dflash_state,
                                   std::move(vkv_snapshot));
        }
    };

    auto evict_one_cached_sequence = [&]() -> bool {
        if (!radix_entries_.empty()) {
            size_t victim_idx = 0;
            for (size_t i = 1; i < radix_entries_.size(); ++i) {
                if (radix_entries_[i].last_used_tick < radix_entries_[victim_idx].last_used_tick) {
                    victim_idx = i;
                }
            }
            int32_t vseq = radix_entries_[victim_idx].seq_id;
            llama_memory_seq_rm(mem, vseq, -1, -1);
            free_radix_seq_ids_.push_back(vseq);
            radix_entries_.erase(radix_entries_.begin() + static_cast<ptrdiff_t>(victim_idx));
            radix_entry_count_atomic_.store(radix_entries_.size(), std::memory_order_relaxed);
            return true;
        }
        for (auto& sl : slots_) {
            if (!sl.req && !sl.cached_tokens.empty()) {
                llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                sl.cached_tokens.clear();
                sl.cached_cell_next_pos.clear();
                return true;
            }
        }
        return false;
    };

    auto finish_slot = [&](Slot& sl, const std::string& err_msg) {
        auto req = sl.req;
        if (!req) return;
        if (sl.sampler) {
            llama_sampler_free(sl.sampler);
            sl.sampler = nullptr;
        }
        if (sl.filter_sampler) {
            llama_sampler_free(sl.filter_sampler);
            sl.filter_sampler = nullptr;
        }
        sl.forced_tokens.clear();
        sl.forced_is_silent.clear();
        sl.forced_is_interjection.clear();
        sl.next_token_is_silent = false;
        sl.has_next_soft_embd = false;
        sl.next_soft_embd.clear();
        if (req->params.live_control) {
            req->params.live_control->active.store(false, std::memory_order_release);
        }

        auto t_end = std::chrono::steady_clock::now();
        const bool has_decode_phase =
            sl.prefill_done &&
            sl.decoded_count > 0 &&
            sl.t_after_prefill != std::chrono::steady_clock::time_point{};
        req->result.stats.decode_ms =
            has_decode_phase
                ? std::chrono::duration<double, std::milli>(t_end - sl.t_after_prefill).count()
                : 0.0;
        req->result.stats.completion_tokens = req->result.token_ids.size();
        req->result.stats.decode_tokens = sl.decoded_count;
        req->result.stats.has_decode_tokens = true;

        if (err_msg.empty()) {
            if (!sl.stop_triggered && !sl.pending.empty()) {
                const size_t safe = utf8_safe_prefix_len(sl.pending, sl.pending.size());
                if (safe > 0) {
                    const std::string tail = sl.pending.substr(0, safe);
                    sl.emitted_text += tail;
                    if (req->on_token) {
                        req->on_token(static_cast<uint32_t>(sl.last_emitted_tok), tail);
                    }
                }
                sl.pending.clear();
            }
            req->result.text = std::move(sl.emitted_text);

            if (!sl.mtp_deferred_toks.empty()) {
                sl.mtp_deferred_toks.clear();
                sl.mtp_deferred_h.clear();
                sl.mtp_kv_synced = false;
            }
            if (mtp_mem && sl.mtp_pos != sl.n_pos) {
                sl.mtp_kv_synced = false;
            }

            size_t head_dim = (n_head_ > 0 && n_embd_ > 0) ? static_cast<size_t>(n_embd_ / n_head_) : 64u;
            size_t n_kv_elems = static_cast<size_t>(std::max<int32_t>(1, n_head_kv_)) * head_dim;
            size_t layers_cnt = static_cast<size_t>(std::max<int32_t>(1, n_layer_));
            size_t row_k = ggml_row_size(static_cast<ggml_type>(effective_type_k_), static_cast<int64_t>(n_kv_elems));
            size_t row_v = ggml_row_size(static_cast<ggml_type>(effective_type_v_), static_cast<int64_t>(n_kv_elems));
            size_t f16_row_kv = 2ULL * ggml_row_size(GGML_TYPE_F16, static_cast<int64_t>(n_kv_elems));

            size_t actual_kv_bytes = kv_virtual_active_
                                         ? ((kv_virtual_is_qsa_ && vkv_gpu_bytes_actual_ > 0)
                                                ? vkv_gpu_bytes_actual_
                                                : (kv_pool_bytes_ > 0 ? kv_pool_bytes_ : (sl.n_pos * layers_cnt * (row_k + row_v))))
                                         : (sl.n_pos * layers_cnt * (row_k + row_v));
            size_t vanilla_f16_bytes = sl.n_pos * layers_cnt * f16_row_kv;

            req->result.stats.global_kv_bytes = actual_kv_bytes;
            req->result.stats.local_kv_bytes = 0;
            req->result.stats.vanilla_equivalent_kv_bytes = vanilla_f16_bytes;
            req->result.stats.kv_reduction_ratio =
                (actual_kv_bytes > 0)
                    ? (static_cast<double>(vanilla_f16_bytes) / static_cast<double>(actual_kv_bytes))
                    : 1.0;

            // Preserve finished prefix/conversation in the cross-slot Radix pool (capped at F9 soft divergence)
            if (!req->capture_logits_only) {
                // F9: drop soft-embedding KV positions from sl before snapshotting or reusing sl.
                if (sl.soft_diverged_pos != SIZE_MAX && sl.soft_diverged_pos < sl.cached_tokens.size()) {
                    if (supports_partial_seq_rm_) {
                        const int32_t rm_p = vision_sched::slot_pos_for_cut(sl.cached_cell_next_pos, sl.soft_diverged_pos);
                        llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(rm_p), -1);
                        sl.cached_tokens.resize(sl.soft_diverged_pos);
                        if (!sl.cached_cell_next_pos.empty()) {
                            sl.cached_cell_next_pos.resize(std::min(sl.cached_cell_next_pos.size(), sl.soft_diverged_pos));
                        }
                    } else {
                        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                        sl.cached_tokens.clear();
                        sl.cached_cell_next_pos.clear();
                    }
                }
                // F7: update bound KV branch head (sole owner: avoid duplicate Radix copy and clear sl).
                const bool managed_branch =
                    !req->is_multimodal &&
                    !sl.bound_branch_id.empty() && supports_partial_seq_rm_ &&
                    sl.soft_diverged_pos == SIZE_MAX &&
                    kv_branches_.find(sl.bound_branch_id) != kv_branches_.end();
                std::vector<uint32_t> snap_tokens = sl.cached_tokens;
                if (!sl.using_kvzip_prefix && !managed_branch) {
                    snapshot_to_radix(sl.seq_id, snap_tokens, sl.cached_cell_next_pos);
                }
                if (managed_branch) {
                    auto bit = kv_branches_.find(sl.bound_branch_id);
                    if (bit != kv_branches_.end()) {
                        auto& br = bit->second;
                        if (br.info.seq_id >= 0) {
                            llama_memory_seq_rm(mem, br.info.seq_id, -1, -1);
                            llama_memory_seq_cp(mem, sl.seq_id, br.info.seq_id, 0,
                                                static_cast<llama_pos>(sl.n_pos));
                            br.info.resident_in_vram = true;
                        } else {
                            const size_t bsz = llama_state_seq_get_size(ctx_, sl.seq_id);
                            if (bsz > 0) {
                                br.ctx_blob.resize(bsz);
                                if (llama_state_seq_get_data(ctx_, br.ctx_blob.data(), bsz, sl.seq_id) != bsz) {
                                    br.ctx_blob.clear();
                                }
                            }
                        }
                        br.tokens = sl.cached_tokens;
                        br.info.token_count = br.tokens.size();
                        const llama_pos pmax = llama_memory_seq_pos_max(mem, sl.seq_id);
                        br.info.physical_kv_cells = (pmax >= 0) ? static_cast<size_t>(pmax + 1) : 0;
                        br.last_used_tick = ++radix_tick_;
                        if (br.info.seq_id >= 0) {
                            // Clear slot's duplicate copy so release_branch_seq frees 100% of branch cells.
                            llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                            sl.cached_tokens.clear();
                        }
                    }
                }
                if (sl.using_kvzip_prefix) {
                    // Clear sparse KVzip cells from the live slot so future requests never mistake it for a dense prefix.
                    llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                    sl.cached_tokens.clear();
                }
            }
            if (sl.soft_steps > 0) {
                req->result.stats.soft_thinking_steps = sl.soft_steps;
                req->result.stats.soft_thinking_mean_entropy =
                    sl.soft_entropy_accum / static_cast<double>(sl.soft_steps);
                req->result.stats.soft_thinking_converged = sl.soft_thinking_converged;
            }
            if (sl.using_kvzip_prefix) {
                req->result.stats.kvzip_compressed_hit = true;
                req->result.stats.kvzip_physical_cells = sl.kvzip_prefix_physical_cells;
            }
            if (sl.kv_branch_hit) {
                req->result.stats.kv_branch_hit = true;
                req->result.stats.kv_branch_id = sl.bound_branch_id;
            }
        } else {
            llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
            sl.cached_tokens.clear();
            sl.cached_cell_next_pos.clear();
            if (draft_mem) {
                llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
                sl.draft_cached_tokens.clear();
                sl.dspark_kv_min_pos = 0;
            }
            sl.mtp_step0_cached = false;
            sl.mtp_prop0_ready = false;
            sl.mtp_deferred_toks.clear();
            sl.mtp_deferred_h.clear();
            sl.spec_ema_ms_per_tok = 0.0;
            sl.spec_ema_step_ms = 0.0;
            sl.spec_ema_toks = 0.0;
            sl.nospec_ema_ms_per_tok = 0.0;
            sl.spec_acc_ema = 0.75;
            sl.spec_steps_in_window = 0;
            sl.spec_baseline_probes_left = 0;
            sl.spec_pause_remaining = 0;
            sl.spec_pause_length = 12;
            sl.dflash_depth_acc_ema = {
                0.72, 0.68, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54,
                0.52, 0.50, 0.48, 0.46, 0.44, 0.42, 0.40, 0.38
            };
            sl.dflash_draft_ms_ema = 0.0;
            sl.dflash_t0_ms_ema = 0.0;
            sl.dflash_c_rel_ema = 0.0;
            sl.dflash_tree_pred_ema = 0.0;
            sl.dflash_tree_acc_ema = 0.0;
            sl.dflash_tree_head_pred_ema = 0.0;
            sl.dflash_tree_head_acc_ema = 0.0;
            sl.dflash_tree_tail_pred_ema = 0.0;
            sl.dflash_tree_tail_acc_ema = 0.0;
            sl.dflash_tree_steps = 0;
            sl.dflash_b4_last_step = 0;
            sl.dflash_b8_last_step = 0;
            sl.dflash_tau = 0.0;
            sl.dflash_opt_depth = 0;
            sl.dflash_last_all_accepted = 0;
            sl.dflash_obs_low_m = 0.0;
            sl.dflash_obs_low_ms = 0.0;
            sl.dflash_obs_high_m = 0.0;
            sl.dflash_obs_high_ms = 0.0;
            sl.dflash_last_propose_ms = 0.0;
            sl.dflash_cal_steps = 0;
            req->error_msg = err_msg;
        }

        if (prof_decode && sl.prof_steps > 0) {
            if (sl.prof_in_verify_step) {
                sl.prof_verify_cpu_ms += std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - sl.prof_verify_t0)
                                             .count();
                sl.prof_in_verify_step = false;
            }
            const double steps_d = static_cast<double>(sl.prof_steps);
            const double total_prof_ms = sl.prof_propose_ms + sl.prof_target_submit_ms +
                                         sl.prof_target_gpu_wait_ms + sl.prof_verify_cpu_ms +
                                         sl.prof_mtp_catchup_ms;
            std::ostringstream poss;
            poss << std::fixed << std::setprecision(2)
                 << "[profile] steps=" << sl.prof_steps
                 << " gen=" << req->result.token_ids.size()
                 << " sub/st=" << (static_cast<double>(sl.prof_tokens_submitted) / steps_d)
                 << " com/st=" << (static_cast<double>(sl.prof_tokens_committed) / steps_d)
                 << " acc=" << sl.prof_accepted << "/" << sl.prof_drafted
                 << " | sum=" << total_prof_ms << "ms (" << (total_prof_ms / steps_d) << "ms/st)"
                 << " | propose=" << sl.prof_propose_ms << "ms (" << (sl.prof_propose_ms / steps_d) << ")"
                 << " | submit=" << sl.prof_target_submit_ms << "ms (" << (sl.prof_target_submit_ms / steps_d) << ")"
                 << " | gpu_wait=" << sl.prof_target_gpu_wait_ms << "ms (" << (sl.prof_target_gpu_wait_ms / steps_d) << ")"
                 << " | verify_cpu=" << sl.prof_verify_cpu_ms << "ms (" << (sl.prof_verify_cpu_ms / steps_d) << ")"
                 << " | mtp_catchup=" << sl.prof_mtp_catchup_ms << "ms (" << (sl.prof_mtp_catchup_ms / steps_d) << ")\n";
            std::cerr << poss.str() << std::flush;
        }

        if (!is_quiet_log() && !req->capture_logits_only && req->prompt.size() >= 64) {
            const double dec_s = req->result.stats.decode_ms / 1000.0;
            const size_t gen_toks = req->result.token_ids.size();
            const double dec_tps = req->result.stats.tokens_per_sec();
            const std::string& reason = !err_msg.empty()
                                            ? err_msg
                                            : (req->result.finish_reason.empty() ? std::string("stop") : req->result.finish_reason);
            std::ostringstream oss;
            oss << "[phollama] done: gen=" << gen_toks
                << " tok (think=" << req->result.stats.thinking_tokens
                << "), decode=" << std::fixed << std::setprecision(2) << dec_s << "s ("
                << dec_tps << " tok/s), finish=" << reason << "\n";
            if (is_log_capture_enabled()) {
                push_engine_log(oss.str());
            } else {
                std::cerr << oss.str() << std::flush;
            }
        }

        {
            std::lock_guard<std::mutex> tl(telemetry_mutex_);
            if (!req->capture_logits_only) {
                ++live_telemetry_.total_requests;
                live_telemetry_.total_prompt_tokens += req->result.stats.prompt_tokens;
                live_telemetry_.total_cached_tokens += req->result.stats.cached_prompt_tokens;
                if (req->result.stats.disk_kv_cache_hit) ++live_telemetry_.total_disk_kv_hits;
                if (req->result.stats.radix_cache_hit) ++live_telemetry_.total_radix_hits;
                live_telemetry_.total_completion_tokens += req->result.token_ids.size();
                live_telemetry_.total_drafted_tokens += req->result.stats.drafted_tokens;
                live_telemetry_.total_accepted_draft_tokens += req->result.stats.accepted_draft_tokens;
                const double dec_tps = req->result.stats.tokens_per_sec();
                if (dec_tps > 0.0) {
                    live_telemetry_.last_decode_tps = dec_tps;
                }
                if (req->result.stats.prefill_ms > 0.0) {
                    live_telemetry_.last_prefill_ms = req->result.stats.prefill_ms;
                }
            }
            size_t sidx = static_cast<size_t>(sl.seq_id);
            if (sidx < live_telemetry_.slots.size()) {
                SlotTelemetry idle{};
                idle.seq_id = sl.seq_id;
                idle.n_ctx_slot = n_ctx_per_slot_;
                idle.phase = SlotPhase::Idle;
                live_telemetry_.slots[sidx] = idle;
            }
            if (sidx < slot_t_start_.size()) slot_t_start_[sidx] = std::chrono::steady_clock::time_point{};
            if (sidx < slot_t_after_prefill_.size()) slot_t_after_prefill_[sidx] = std::chrono::steady_clock::time_point{};
        }

        sl.bound_branch_id.clear();
        sl.kv_branch_hit = false;
        sl.using_kvzip_prefix = false;
        sl.kvzip_prefix_physical_cells = 0;
        sl.kvzip_prefix_logical_len = 0;
        sl.pending_vkv_cold_recall = false;
        sl.vkv_cold_seq_id = 0;
        sl.extra_token_allowance = 0;
        sl.one_shot_banned_token = -1;
        sl.soft_low_entropy_streak = 0;
        sl.soft_saw_branching = false;
        sl.soft_thinking_converged = false;
        sl.soft_diverged_pos = SIZE_MAX;
        sl.soft_entropy_accum = 0.0;
        sl.soft_steps = 0;
        sl.req.reset();
        {
            std::lock_guard<std::mutex> rl(req->mtx);
            req->done = true;
        }
        req->cv.notify_all();
    };

    auto is_req_cancelled = [](const std::shared_ptr<ActiveRequest>& r) -> bool {
        return r && r->params.cancel_flag && r->params.cancel_flag->load(std::memory_order_relaxed);
    };

    auto effective_max_tokens_for = [&](const Slot& sl) -> size_t {
        if (!sl.req) return 0;
        const size_t base_max = static_cast<size_t>(sl.req->params.max_tokens) + sl.extra_token_allowance;
        const size_t logical_prompt = sl.req->prompt.size();
        const size_t phys_prompt = sl.using_kvzip_prefix
                                       ? (sl.kvzip_prefix_physical_cells +
                                          (logical_prompt > sl.kvzip_prefix_logical_len
                                               ? (logical_prompt - sl.kvzip_prefix_logical_len)
                                               : 0))
                                       : logical_prompt;
        const size_t ctx_cap = (n_ctx_per_slot_ > phys_prompt + 2)
                                   ? (n_ctx_per_slot_ - phys_prompt - 2)
                                   : 0;
        return std::min<size_t>(base_max, ctx_cap);
    };

    auto answer_room_reserve_for = [&](const Slot& sl, size_t eff_max_tokens) -> size_t {
        if (!sl.req || sl.wrapup_tokens_pretokenized.empty()) return 0;
        const size_t desired_room = compute_desired_answer_room_tokens(
            sl.req->params.enable_answer_room,
            sl.req->params.answer_room_tokens,
            sl.req->params.reasoning_budget_tokens,
            eff_max_tokens,
            sl.req->params.max_tokens,
            sl.wrapup_tokens_pretokenized.size());
        return (desired_room > 0) ? (sl.wrapup_tokens_pretokenized.size() + desired_room) : 0;
    };

    // F8: CacheBlend-style composition of non-prefix modular KV chunks before the normal prefill.
    // Invariant: on every exit path sl.seq_id holds exactly the positions [0, sl.n_pos) contiguously
    // (either the original [0, common) or [0, compose_end)), as llama_batch_allocr requires.
    auto compose_modular_for_slot = [&](Slot& sl) {
        if (!sl.req || !batch || !modular_kv_store_ || mod_scratch_seq_id_ < 0 || mod_stage_seq_id_ < 0) return;
        for (const auto& other : slots_) {
            if (&other != &sl && other.req) return; // keep concurrent decode latency jitter-free
        }
        const std::shared_ptr<ActiveRequest> req = sl.req;
        const std::vector<uint32_t>& prompt = req->prompt;
        const size_t common = sl.prompt_cursor;
        if (prompt.size() < common + 48 || prompt.size() < 2) return;
        const bool mod_has_dflash = (draft_is_dflash_family_ && draft_mem != nullptr);
        constexpr size_t kDFlashPreThinkSwaPad = 8u;
        const size_t mod_swa_keep =
            (mod_has_dflash && dspark_swa_win_ > 0) ? (static_cast<size_t>(dspark_swa_win_) + kDFlashPreThinkSwaPad) : 0u;
        const size_t max_compose_end =
            (!mod_has_dflash)
                ? (prompt.size() - 1)
                : ((mod_swa_keep > 0 && prompt.size() > mod_swa_keep)
                       ? std::min(prompt.size() - 1, prompt.size() - mod_swa_keep)
                       : 0u);
        if (mod_has_dflash && max_compose_end < common + 48) return;

        struct Matched {
            size_t start = 0;
            ModularKvStore::Entry entry;
            std::vector<std::pair<size_t, size_t>> copy;
        };
        std::vector<Matched> matched;
        const double ratio = std::clamp<double>(opts_.kv_blend_recompute_ratio, 0.0, 0.5);
        size_t total_reused = 0;
        size_t total_recomputed = 0;
        for (const TokenChunkSpan& c : segment_tokens_modular(prompt, structural_break_tids_)) {
            if (c.start < common || c.length < 48 || c.start + 1 >= prompt.size() || c.start >= max_compose_end) continue;
            const size_t usable_end = std::min(c.start + c.length, max_compose_end);
            const size_t usable_len = usable_end - c.start;
            if (usable_len < 32) continue;
            ModularKvStore::Entry entry;
            if (!modular_kv_store_->get(prompt.data() + c.start, c.length, entry)) continue;
            if (!entry.blob || entry.tokens.size() != c.length) continue;

            size_t R = 0;
            if (!(c.start == 0 && entry.orig_start_pos == 0) && ratio > 0.0) {
                R = std::clamp<size_t>(static_cast<size_t>(std::llround(static_cast<double>(usable_len) * ratio)), 4,
                                       usable_len / 2);
            }
            const size_t b_front = (entry.hkvd_len > 0 && R >= 6) ? ((R * 65 + 50) / 100) : R;
            const size_t b_hkvd = R - b_front;
            Matched m;
            m.start = c.start;
            if (b_hkvd > 0) {
                const size_t hk_start =
                    c.start + std::clamp<size_t>(entry.hkvd_offset, b_front, usable_len - b_hkvd);
                if (c.start + b_front < hk_start) m.copy.emplace_back(c.start + b_front, hk_start);
                if (hk_start + b_hkvd < usable_end) m.copy.emplace_back(hk_start + b_hkvd, usable_end);
            } else if (c.start + b_front < usable_end) {
                m.copy.emplace_back(c.start + b_front, usable_end);
            }
            if (m.copy.empty()) continue;
            for (const auto& r : m.copy) total_reused += r.second - r.first;
            total_recomputed += R;
            m.entry = std::move(entry);
            matched.push_back(std::move(m));
        }
        if (matched.empty() || total_reused < 40) return;

        struct StageGuard {
            llama_memory_t mem;
            int32_t a;
            int32_t b;
            ~StageGuard() {
                llama_memory_seq_rm(mem, a, -1, -1);
                llama_memory_seq_rm(mem, b, -1, -1);
            }
        } stage_guard{mem, mod_scratch_seq_id_, mod_stage_seq_id_};
        llama_memory_seq_rm(mem, mod_stage_seq_id_, -1, -1);
        llama_memory_seq_rm(mem, mod_scratch_seq_id_, -1, -1);

        // Stage phase: load every matched chunk into the scratch sequence, RoPE-shift it to its new
        // position and keep only the reusable sub-ranges in the stage sequence.
        for (const Matched& m : matched) {
            llama_memory_seq_rm(mem, mod_scratch_seq_id_, -1, -1);
            size_t loaded = llama_state_seq_set_data(ctx_, m.entry.blob->data(), m.entry.blob->size(),
                                                     mod_scratch_seq_id_);
            if (loaded == 0) {
                bool evicted = false;
                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    evicted = evict_one_cached_sequence();
                }
                if (evicted) {
                    loaded = llama_state_seq_set_data(ctx_, m.entry.blob->data(), m.entry.blob->size(),
                                                      mod_scratch_seq_id_);
                }
            }
            if (loaded == 0) return; // nothing was committed to sl.seq_id yet
            const int32_t delta = static_cast<int32_t>(m.start) - static_cast<int32_t>(m.entry.orig_start_pos);
            if (delta != 0) {
                llama_memory_seq_add(mem, mod_scratch_seq_id_, -1, -1, delta);
            }
            for (const auto& r : m.copy) {
                llama_memory_seq_cp(mem, mod_scratch_seq_id_, mod_stage_seq_id_, static_cast<llama_pos>(r.first),
                                    static_cast<llama_pos>(r.second));
            }
            llama_memory_seq_rm(mem, mod_scratch_seq_id_, -1, -1);
        }

        std::vector<std::pair<size_t, size_t>> copy_runs;
        for (const Matched& m : matched) {
            for (const auto& r : m.copy) copy_runs.push_back(r);
        }
        const size_t compose_end = copy_runs.back().second;

        struct CancelBind {
            AbortContext* ctx;
            CancelBind(AbortContext* c, const std::atomic<bool>* f) : ctx(c) {
                ctx->req_cancel.store(f, std::memory_order_release);
            }
            ~CancelBind() { ctx->req_cancel.store(nullptr, std::memory_order_release); }
        } cancel_bind(&abort_ctx_, req->params.cancel_flag ? req->params.cancel_flag.get() : nullptr);

        auto cancelled = [&]() {
            return abort_requested_.load(std::memory_order_acquire) || is_req_cancelled(req);
        };
        auto run_recompute = [&](size_t a, size_t b) -> bool {
            size_t cur = a;
            while (cur < b) {
                const size_t step = std::min<size_t>(b - cur, n_batch_);
                llama_batch_ext_clear(batch);
                for (size_t j = 0; j < step; ++j) {
                    const size_t p = cur + j;
                    const int32_t bidx = llama_batch_ext_add_token(batch, sl.seq_id, static_cast<llama_token>(prompt[p]));
                    if (bidx < 0) return false;
                    llama_pos pos_arr[4] = {static_cast<llama_pos>(p), static_cast<llama_pos>(p),
                                            static_cast<llama_pos>(p), 0};
                    llama_batch_ext_set_pos(batch, bidx, pos_arr);
                    llama_batch_ext_set_output_logits(batch, bidx, false);
                }
                int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                for (int tries = 0; rc == 1 && tries < 8 && !cancelled(); ++tries) {
                    bool evicted = false;
                    {
                        std::lock_guard<std::mutex> lock(sched_mutex_);
                        evicted = evict_one_cached_sequence();
                    }
                    if (!evicted) break;
                    rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                }
                if (rc != 0) return false;
                cur += step;
            }
            llama_synchronize(ctx_);
            return true;
        };

        // Compose phase, strictly left to right so sl.seq_id stays contiguous in [0, cursor).
        bool failed = false;
        size_t pos = common;
        for (const auto& r : copy_runs) {
            if (cancelled()) {
                failed = true;
                break;
            }
            if (r.first > pos && !run_recompute(pos, r.first)) {
                failed = true;
                break;
            }
            llama_memory_seq_cp(mem, mod_stage_seq_id_, sl.seq_id, static_cast<llama_pos>(r.first),
                                static_cast<llama_pos>(r.second));
            llama_memory_seq_rm(mem, mod_stage_seq_id_, static_cast<llama_pos>(r.first),
                                static_cast<llama_pos>(r.second));
            pos = r.second;
        }
        if (failed) {
            llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(common), -1);
            return;
        }

        sl.prompt_cursor = compose_end;
        sl.n_pos = compose_end;
        sl.cached_tokens.assign(prompt.begin(), prompt.begin() + static_cast<ptrdiff_t>(compose_end));
        if (mtp_mem) {
            llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
            sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
            sl.mtp_pos = 0;
            sl.mtp_kv_synced = false;
        }
        if (draft_is_dflash_family_ && draft_mem) {
            llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
            sl.draft_cached_tokens.clear();
            sl.dspark_kv_min_pos = 0;
            constexpr size_t kDFlashPreThinkSwaPad = 8u;
            const size_t swa_keep = (dspark_swa_win_ > 0) ? (static_cast<size_t>(dspark_swa_win_) + kDFlashPreThinkSwaPad) : 0u;
            sl.dspark_synced = (swa_keep > 0 && prompt.size() >= compose_end + swa_keep);
        }
        req->result.stats.modular_kv_cache_hit = true;
        req->result.stats.modular_kv_chunks_matched = matched.size();
        req->result.stats.modular_kv_reused_tokens = total_reused;
        req->result.stats.modular_kv_recomputed_tokens = total_recomputed;
        req->result.stats.cached_prompt_tokens = common + total_reused;
        {
            std::lock_guard<std::mutex> tl(telemetry_mutex_);
            const size_t sidx = static_cast<size_t>(sl.seq_id);
            if (sidx < live_telemetry_.slots.size()) {
                auto& st = live_telemetry_.slots[sidx];
                st.cached_prompt_tokens = req->result.stats.cached_prompt_tokens;
                st.prefill_done_tokens = compose_end;
                st.n_pos = sl.n_pos;
            }
        }
    };

    // Unified token emission + stop sequence + thinking budget tracker.
    // Returns true if the slot remains active, or false if the slot finished.
    auto emit_and_track_token = [&](Slot& sl, llama_token tok_id, bool is_forced_wrapup, bool from_prefill = false) -> bool {
        auto req = sl.req;
        if (!req) return false;
        if (abort_requested_.load(std::memory_order_acquire)) {
            finish_slot(sl, stop_scheduler_ ? "LlamaEngine shutting down" : "Generation aborted");
            return false;
        }
        if (is_req_cancelled(req)) {
            finish_slot(sl, "Client disconnected");
            return false;
        }
        if (!from_prefill) {
            ++sl.decoded_count;
        }

        if (!is_forced_wrapup && llama_vocab_is_eog(vocab_, tok_id)) {
            if (!sl.stop_triggered && !sl.pending.empty()) {
                const size_t safe = utf8_safe_prefix_len(sl.pending, sl.pending.size());
                const std::string tail = sl.pending.substr(0, safe);
                sl.pending.clear();
                if (!tail.empty()) {
                    sl.emitted_text += tail;
                    if (req->on_token && !req->on_token(static_cast<uint32_t>(sl.last_emitted_tok), tail)) {
                        req->result.finish_reason = "stop";
                        sl.stop_triggered = true;
                        finish_slot(sl, "");
                        return false;
                    }
                }
            }
            if (req->params.rewind_control &&
                req->params.rewind_control->has_pending_rewind.load(std::memory_order_acquire)) {
                return true;
            }
            req->result.finish_reason = "stop";
            finish_slot(sl, "");
            return false;
        }

        std::string piece = token_to_piece_str(vocab_, tok_id);
        if (is_harmony_chat_template(chat_template_)) {
            const bool cur_ctrl = is_harmony_control_piece(piece);
            if (sl.prev_was_harmony_ctrl && !cur_ctrl && !piece.empty() && piece[0] == ' ') {
                piece.erase(0, 1);
            }
            sl.prev_was_harmony_ctrl = cur_ctrl;
        }
        req->result.token_ids.push_back(static_cast<uint32_t>(tok_id));
        ++sl.generated_count;
        sl.last_emitted_tok = tok_id;
        sl.pending += piece;
        sl.raw_generated += piece;

        // Track `<think>...</think>`, `[THINK]...[/THINK]`, or `<|channel>thought...<channel|>` state for Thinking Budget enforcement
        if (!sl.think_closed && !sl.budget_wrapup_injected) {
            if (!sl.saw_think_open) {
                const ThinkTagMatch om = find_earliest_think_open(sl.raw_generated);
                if (om.pos != std::string::npos) {
                    sl.saw_think_open = true;
                    sl.in_think = true;
                    sl.think_open_end_offset = om.pos + om.len;
                    if (req->params.live_control) {
                        req->params.live_control->in_think.store(true, std::memory_order_release);
                    }
                }
            }
            if (sl.in_think) {
                const ThinkTagMatch cm = find_earliest_think_close(sl.raw_generated, sl.think_open_end_offset);
                if (cm.pos != std::string::npos) {
                    sl.in_think = false;
                    sl.think_closed = true;
                    if (!sl.penalties_reset_after_think) {
                        sl.penalties_reset_after_think = true;
                        reset_penalty_samplers(sl.sampler);
                        reset_penalty_samplers(sl.filter_sampler);
                    }
                    if (req->params.live_control) {
                        req->params.live_control->in_think.store(false, std::memory_order_release);
                        req->params.live_control->think_closed.store(true, std::memory_order_release);
                    }
                } else {
                    if (req->params.live_control) {
                        req->params.live_control->in_think.store(true, std::memory_order_release);
                    }
                    // Only count tokens emitted after `<think>` opened (or all tokens if prompt opened `<think>`)
                    if (!is_forced_wrapup &&
                        (sl.raw_generated.size() > sl.think_open_end_offset || req->params.prompt_opens_think)) {
                        ++sl.thinking_tokens;
                        ++req->result.stats.thinking_tokens;
                    }
                }
            }
        }

        if (req->params.rewind_control) {
            req->params.rewind_control->record_step(
                req->result.token_ids.size() - 1, sl.n_pos, static_cast<uint32_t>(tok_id),
                sl.raw_generated.size());
        }

        auto emit_safe = [&](const std::string& chunk) -> bool {
            if (chunk.empty()) return true;
            sl.emitted_text += chunk;
            if (req->on_token) {
                return req->on_token(static_cast<uint32_t>(tok_id), chunk);
            }
            return true;
        };

        size_t earliest_stop = std::string::npos;
        for (const auto& stop_seq : req->params.stop_sequences) {
            if (stop_seq.empty()) continue;
            size_t found = sl.pending.find(stop_seq);
            if (found != std::string::npos && (earliest_stop == std::string::npos || found < earliest_stop)) {
                earliest_stop = found;
            }
        }

        if (earliest_stop != std::string::npos) {
            std::string before = sl.pending.substr(0, earliest_stop);
            sl.pending.clear();
            const bool keep_going = emit_safe(before);
            if (keep_going && req->params.rewind_control &&
                req->params.rewind_control->has_pending_rewind.load(std::memory_order_acquire)) {
                return true;
            }
            req->result.finish_reason = "stop";
            sl.stop_triggered = true;
            finish_slot(sl, "");
            return false;
        }

        size_t hold = (sl.max_stop_len > 1) ? (sl.max_stop_len - 1) : 0;
        if (sl.pending.size() > hold) {
            size_t safe_len = utf8_safe_prefix_len(sl.pending, sl.pending.size() - hold);
            if (safe_len > 0) {
                std::string chunk = sl.pending.substr(0, safe_len);
                sl.pending.erase(0, safe_len);
                if (!emit_safe(chunk)) {
                    req->result.finish_reason = "stop";
                    sl.stop_triggered = true;
                    finish_slot(sl, "");
                    return false;
                }
            }
        }

        // Check if Thinking Budget or Answer Room threshold has been reached while still inside `<think>`
        if (!is_forced_wrapup && sl.in_think && !sl.budget_wrapup_injected && !sl.wrapup_tokens_pretokenized.empty()) {
            bool hit_budget =
                (req->params.reasoning_budget_tokens >= 0 &&
                 sl.thinking_tokens >= static_cast<size_t>(req->params.reasoning_budget_tokens));

            const size_t eff_max_tokens = effective_max_tokens_for(sl);
            const size_t effective_reserve = answer_room_reserve_for(sl, eff_max_tokens);
            bool hit_answer_room =
                (effective_reserve > 0 &&
                 eff_max_tokens > effective_reserve &&
                 sl.generated_count + effective_reserve >= eff_max_tokens);

            if (hit_budget || hit_answer_room) {
                sl.budget_wrapup_injected = true;
                sl.suppress_think_open = true;
                sl.in_think = false;
                sl.think_closed = true;
                if (req->params.live_control) {
                    req->params.live_control->in_think.store(false, std::memory_order_release);
                    req->params.live_control->think_closed.store(true, std::memory_order_release);
                }
                req->result.stats.thinking_budget_forced_close = true;
                for (uint32_t wt : sl.wrapup_tokens_pretokenized) {
                    sl.forced_tokens.push_back(static_cast<int32_t>(wt));
                    sl.forced_is_silent.push_back(0);
                    sl.forced_is_interjection.push_back(0);
                }
            }
        }

        const size_t phys_used = sl.using_kvzip_prefix
                                     ? (sl.kvzip_prefix_physical_cells +
                                        (sl.n_pos > sl.kvzip_prefix_logical_len
                                             ? (sl.n_pos - sl.kvzip_prefix_logical_len)
                                             : 0))
                                     : sl.n_pos;
        const size_t max_allowed_gen = static_cast<size_t>(req->params.max_tokens) + sl.extra_token_allowance;
        if (sl.generated_count >= max_allowed_gen || phys_used + 2 >= n_ctx_per_slot_) {
            if (!sl.stop_triggered && !sl.pending.empty()) {
                std::string tail = std::move(sl.pending);
                sl.pending.clear();
                (void)emit_safe(tail);
            }
            if (phys_used + 2 < n_ctx_per_slot_ && req->params.rewind_control &&
                req->params.rewind_control->has_pending_rewind.load(std::memory_order_acquire)) {
                return true;
            }
            req->result.finish_reason = "length";
            if (phys_used + 2 >= n_ctx_per_slot_ && sl.generated_count < max_allowed_gen) {
                req->result.stats.hit_context_limit = true;
            }
            finish_slot(sl, "");
            return false;
        }

        return true;
    };

    std::vector<llama_token_data> cand_scratch;
    std::vector<TokenProb> target_probs_scratch;
    std::vector<TokenProb> residual_weights_scratch;
    const bool has_think_tid = (think_token_id_ >= 0);
    const uint32_t think_tid = has_think_tid ? static_cast<uint32_t>(think_token_id_) : 0u;
    const bool has_close_think_tid = (close_think_token_id_ >= 0);
    const uint32_t close_think_tid = has_close_think_tid ? static_cast<uint32_t>(close_think_token_id_) : 0u;

    // F4: drain queued live interjections into forced_tokens at the next step boundary.
    auto drain_live_interjections = [&](Slot& sl) {
        if (!sl.req || !sl.req->params.live_control) return;
        auto& lc = *sl.req->params.live_control;
        if (!lc.has_pending()) return;
        std::vector<InterjectionItem> items;
        if (lc.drain(items) == 0) return;

        const auto& chat_prof = get_model_chat_profile(metadata_.architecture);
        const bool harmony_tmpl = is_harmony_chat_template(chat_template_);
        const std::string close_think_tag(harmony_tmpl ? std::string_view("<|end|>") : chat_prof.close_think_tag());
        const std::string close_think_suffix(harmony_tmpl ? std::string_view("<|start|>assistant<|channel|>final<|message|>") : chat_prof.post_think_close_suffix());
        for (const auto& item : items) {
            if (sl.think_closed && !item.allow_outside_think) continue;
            std::string formatted = item.raw ? item.text : format_live_interjection(item.text);
            if (item.close_think) {
                formatted += "\n" + close_think_tag + close_think_suffix;
            }
            std::vector<uint32_t> toks = tokenize(formatted, /*add_bos=*/false);
            if (toks.empty()) continue;
            const size_t phys_used = sl.using_kvzip_prefix
                                         ? (sl.kvzip_prefix_physical_cells +
                                            (sl.n_pos > sl.kvzip_prefix_logical_len
                                                 ? (sl.n_pos - sl.kvzip_prefix_logical_len)
                                                 : 0))
                                         : sl.n_pos;
            const size_t queued = sl.forced_tokens.size();
            if (phys_used + queued + toks.size() + 4 >= n_ctx_per_slot_) continue;
            for (uint32_t t : toks) {
                sl.forced_tokens.push_back(static_cast<int32_t>(t));
                sl.forced_is_silent.push_back(0);
                sl.forced_is_interjection.push_back(1);
            }
            sl.extra_token_allowance += toks.size();
            sl.has_next_soft_embd = false;
            sl.next_soft_embd.clear();
            lc.applied_count.fetch_add(1u, std::memory_order_release);
            lc.spliced_tokens.fetch_add(toks.size(), std::memory_order_release);
            sl.req->result.stats.interjections_applied += 1;
            sl.req->result.stats.interjected_tokens += toks.size();
            if (item.close_think) {
                sl.in_think = false;
                sl.think_closed = true;
                lc.in_think.store(false, std::memory_order_release);
                lc.think_closed.store(true, std::memory_order_release);
            }
        }
    };

    // F6: apply pending in-turn KV checkpoint rollback and silent diagnostic hint injection.
    auto apply_pending_rewind = [&](Slot& sl) {
        if (!sl.req || !sl.req->params.rewind_control) return;
        InTurnRewindCommand cmd;
        if (!sl.req->params.rewind_control->poll_rewind(cmd)) return;
        auto req = sl.req;

        const size_t min_pos = req->is_multimodal
                                   ? static_cast<size_t>(std::max<int32_t>(0, req->total_prompt_pos))
                                   : req->prompt.size();
        size_t clamped_gen = std::min(cmd.target_gen_idx, req->result.token_ids.size());
        size_t target_pos = std::max(min_pos, std::min(cmd.target_kv_pos, sl.n_pos));
        if (target_pos == min_pos + 0 && clamped_gen == 0) {
            target_pos = min_pos;
        }
        // Preserve the closing </think> token on post-think F6 rewinds so </think> is never
        // re-emitted into the visible answer body.
        if (sl.think_closed && !req->result.token_ids.empty()) {
            const ThinkTagMatch old_cm = find_earliest_think_close(sl.raw_generated, sl.think_open_end_offset);
            if (old_cm.pos != std::string::npos) {
                const size_t close_end = old_cm.pos + old_cm.len;
                std::string rebuilt;
                size_t keep_idx = 0;
                for (size_t gi = 0; gi < req->result.token_ids.size(); ++gi) {
                    rebuilt += token_to_piece_str(vocab_, static_cast<llama_token>(req->result.token_ids[gi]));
                    if (rebuilt.size() >= close_end) {
                        keep_idx = gi + 1;
                        break;
                    }
                }
                if (keep_idx > clamped_gen && keep_idx <= req->result.token_ids.size()) {
                    const size_t extra = keep_idx - clamped_gen;
                    clamped_gen = keep_idx;
                    target_pos = std::min(sl.n_pos, target_pos + extra);
                }
            }
        }
        const size_t discarded_toks = (req->result.token_ids.size() > clamped_gen)
                                          ? (req->result.token_ids.size() - clamped_gen)
                                          : 0;

        std::vector<uint32_t> hint_toks = tokenize(cmd.diagnostic_hint, /*add_bos=*/false);
        const size_t rm_pos = (!hint_toks.empty() || target_pos == 0) ? target_pos : (target_pos - 1);

        if (supports_partial_seq_rm_) {
            llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(rm_pos), -1);
            const llama_pos pmax = llama_memory_seq_pos_max(mem, sl.seq_id);
            sl.n_pos = (pmax >= 0) ? static_cast<size_t>(pmax + 1) : 0;
        } else {
            return;
        }
        if (sl.cached_tokens.size() > sl.n_pos && !vision_sched::contains_media_sentinel(sl.cached_tokens)) {
            sl.cached_tokens.resize(sl.n_pos);
        } else if (!sl.cached_cell_next_pos.empty()) {
            while (!sl.cached_cell_next_pos.empty() &&
                   static_cast<size_t>(sl.cached_cell_next_pos.back()) > sl.n_pos) {
                sl.cached_cell_next_pos.pop_back();
                if (!sl.cached_tokens.empty()) sl.cached_tokens.pop_back();
            }
        }
        if (mtp_mem) {
            llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
            sl.mtp_kv_synced = false;
            sl.mtp_step0_cached = false;
            sl.mtp_prop0_ready = false;
            sl.mtp_deferred_toks.clear();
            sl.mtp_deferred_h.clear();
        }
        if (draft_mem) {
            llama_memory_seq_rm(draft_mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
            if (sl.draft_cached_tokens.size() > sl.n_pos) {
                sl.draft_cached_tokens.resize(sl.n_pos);
            }
        }

        req->result.token_ids.resize(clamped_gen);
        req->params.rewind_control->truncate_to(clamped_gen);
        sl.generated_count = static_cast<uint32_t>(clamped_gen);
        sl.pending.clear();
        sl.raw_generated.clear();
        for (uint32_t tid : req->result.token_ids) {
            sl.raw_generated += token_to_piece_str(vocab_, static_cast<llama_token>(tid));
        }
        sl.emitted_text = sl.raw_generated;
        sl.stop_triggered = false;
        sl.forced_tokens.clear();
        sl.forced_is_silent.clear();
        sl.forced_is_interjection.clear();
        sl.has_next_soft_embd = false;
        sl.next_soft_embd.clear();
        sl.one_shot_banned_token = cmd.banned_first_token;

        // Rebuild sampler chain and replay committed tokens so GBNF / entity-grounding matches checkpoint.
        if (sl.sampler) { llama_sampler_free(sl.sampler); sl.sampler = nullptr; }
        if (sl.filter_sampler) { llama_sampler_free(sl.filter_sampler); sl.filter_sampler = nullptr; }
        std::string smpl_err;
        const llama_token sup_think_tid =
            has_think_tid ? static_cast<llama_token>(think_tid) : LLAMA_TOKEN_NULL;
        const llama_token sup_close_tid =
            has_close_think_tid ? static_cast<llama_token>(close_think_tid) : LLAMA_TOKEN_NULL;
        sl.sampler = create_sampler_chain(vocab_, req->params, smpl_err, sup_think_tid, &sl.suppress_think_open,
                                          sup_close_tid, &sl.think_closed);
        if (req->params.temperature > 0.0f) {
            sl.filter_sampler = create_filter_only_chain(vocab_, req->params, smpl_err, sup_think_tid, &sl.suppress_think_open,
                                                         sup_close_tid, &sl.think_closed);
        }
        for (uint32_t tid : req->result.token_ids) {
            safe_sampler_accept(sl.sampler, static_cast<llama_token>(tid));
            safe_sampler_accept(sl.filter_sampler, static_cast<llama_token>(tid));
        }

        req->result.stats.code_rewinds += 1;
        req->result.stats.code_rewind_tokens_discarded += discarded_toks;

        if (!hint_toks.empty()) {
            sl.next_token = static_cast<int32_t>(hint_toks[0]);
            sl.next_token_is_silent = true;
            sl.has_next_token = true;
            for (size_t hi = 1; hi < hint_toks.size(); ++hi) {
                sl.forced_tokens.push_back(static_cast<int32_t>(hint_toks[hi]));
                sl.forced_is_silent.push_back(1);
                sl.forced_is_interjection.push_back(0);
            }
            sl.extra_token_allowance += hint_toks.size();
        } else {
            sl.next_token_is_silent = false;
            if (clamped_gen > 0) {
                sl.has_next_token = true;
                sl.next_token = static_cast<int32_t>(req->result.token_ids[clamped_gen - 1]);
            } else if (!req->prompt.empty()) {
                sl.has_next_token = true;
                sl.next_token = static_cast<int32_t>(req->prompt.back());
            } else {
                sl.has_next_token = false;
            }
        }
    };

    // F9: build continuous concept embedding sum_i p_i * e_i while inside <think>.
    auto prepare_soft_thinking_step = [&](Slot& sl,
                                          const float* raw_logits,
                                          int32_t n_vocab,
                                          llama_token chosen_id) {
        sl.has_next_soft_embd = false;
        if (!sl.req || !raw_logits || n_vocab <= 0 || n_embd_ <= 0 || n_embd_inp_ <= 0) return;
        const auto& p = sl.req->params;
        if (!p.enable_soft_thinking || !sl.in_think || sl.think_closed ||
            sl.soft_thinking_converged || !sl.forced_tokens.empty()) {
            return;
        }
        if (llama_vocab_is_eog(vocab_, chosen_id)) return;
        const std::string chosen_piece = token_to_piece_str(vocab_, chosen_id);
        if (chosen_piece.find("</think>") != std::string::npos ||
            chosen_piece.find("[/THINK]") != std::string::npos ||
            chosen_piece.find("<channel|>") != std::string::npos ||
            (is_harmony_chat_template(chat_template_) && chosen_piece.find("<|end|>") != std::string::npos)) {
            return;
        }

        const uint32_t max_k = std::clamp<uint32_t>(p.soft_thinking_max_topk, 1u, 64u);
        const uint32_t k_take = std::min<uint32_t>(max_k, static_cast<uint32_t>(n_vocab));
        // Fixed-capacity O(n_vocab) top-k selection (zero heap allocation).
        std::pair<float, int32_t> best_buf[64];
        size_t eff_k = 0;
        size_t min_idx = 0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            if (has_think_tid && sl.suppress_think_open && static_cast<uint32_t>(v) == think_tid) continue;
            const float lv = raw_logits[v];
            if (!std::isfinite(lv)) continue;
            if (eff_k < k_take) {
                best_buf[eff_k] = {lv, v};
                if (eff_k == 0 || lv < best_buf[min_idx].first) {
                    min_idx = eff_k;
                }
                ++eff_k;
            } else if (lv > best_buf[min_idx].first) {
                best_buf[min_idx] = {lv, v};
                min_idx = 0;
                for (size_t j = 1; j < eff_k; ++j) {
                    if (best_buf[j].first < best_buf[min_idx].first) min_idx = j;
                }
            }
        }
        if (eff_k == 0) return;
        std::sort(best_buf, best_buf + eff_k,
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<std::pair<float, int32_t>> topk(best_buf, best_buf + eff_k);

        const float eff_temp = std::max(0.05f, (p.temperature > 0.0f) ? p.temperature : p.soft_thinking_temperature);
        const float max_l = topk[0].first;
        std::vector<double> weights(eff_k, 0.0);
        double wsum = 0.0;
        for (size_t i = 0; i < eff_k; ++i) {
            weights[i] = std::exp(static_cast<double>((topk[i].first - max_l) / eff_temp));
            wsum += weights[i];
        }
        if (wsum <= 0.0) return;

        // Normalize and apply min_p + top_p nucleus filtering.
        const double max_p = weights[0] / wsum;
        const double p_cut = max_p * static_cast<double>(std::max(0.0f, p.soft_thinking_min_p));
        double cum = 0.0;
        std::vector<llama_token> cand_ids;
        std::vector<float> cand_p;
        cand_ids.reserve(eff_k);
        cand_p.reserve(eff_k);
        double kept_sum = 0.0;
        for (size_t i = 0; i < eff_k; ++i) {
            const double pi = weights[i] / wsum;
            if (i > 0 && pi < p_cut) break;
            if (i > 0 && p.soft_thinking_top_p > 0.0f && cum >= static_cast<double>(p.soft_thinking_top_p)) break;
            cand_ids.push_back(topk[i].second);
            cand_p.push_back(static_cast<float>(pi));
            kept_sum += pi;
            cum += pi;
        }
        if (cand_ids.empty() || kept_sum <= 0.0) return;
        for (float& pv : cand_p) pv = static_cast<float>(static_cast<double>(pv) / kept_sum);

        double H = 0.0;
        for (float pv : cand_p) {
            if (pv > 1e-12f) H -= static_cast<double>(pv) * std::log(static_cast<double>(pv));
        }
        sl.soft_entropy_accum += H;
        ++sl.soft_steps;

        if (H > 0.20) {
            sl.soft_saw_branching = true;
        }
        const double h_thresh = static_cast<double>(p.soft_thinking_entropy_threshold);
        if (sl.soft_steps >= 4 && H <= h_thresh) {
            ++sl.soft_low_entropy_streak;
        } else if (H <= h_thresh * 2.5) {
            if (sl.soft_low_entropy_streak > 0) --sl.soft_low_entropy_streak;
        } else {
            sl.soft_low_entropy_streak = 0;
        }
        if (p.soft_thinking_cold_stop_patience > 0 &&
            sl.soft_low_entropy_streak >= p.soft_thinking_cold_stop_patience) {
            sl.req->result.stats.soft_thinking_converged = true;
            const bool synthetic_force = (p.soft_thinking_entropy_threshold >= 10.0f);
            const size_t min_close_steps =
                synthetic_force
                    ? 4u
                    : ((p.max_tokens >= 256u)
                           ? std::max<size_t>(128u, static_cast<size_t>(p.soft_thinking_cold_stop_patience) * 4u)
                           : std::max<size_t>(48u, static_cast<size_t>(p.soft_thinking_cold_stop_patience) * 2u));
            const bool at_clean_boundary = synthetic_force || (chosen_piece.find('\n') != std::string::npos);
            if (p.soft_thinking_cold_stop_close && !sl.budget_wrapup_injected &&
                (sl.soft_saw_branching || synthetic_force) &&
                sl.soft_steps >= min_close_steps && at_clean_boundary) {
                sl.soft_thinking_converged = true;
                const auto& chat_prof = get_model_chat_profile(metadata_.architecture);
                const bool harmony_tmpl = is_harmony_chat_template(chat_template_);
                const std::string close_think_tag(harmony_tmpl ? std::string_view("<|end|>") : chat_prof.close_think_tag());
                const std::string close_think_suffix(harmony_tmpl ? std::string_view("<|start|>assistant<|channel|>final<|message|>") : chat_prof.post_think_close_suffix());
                std::vector<uint32_t> close_toks = tokenize(
                    "\n" + close_think_tag + close_think_suffix,
                    false);
                for (uint32_t wt : close_toks) {
                    sl.forced_tokens.push_back(static_cast<int32_t>(wt));
                    sl.forced_is_silent.push_back(0);
                    sl.forced_is_interjection.push_back(0);
                }
                sl.budget_wrapup_injected = true;
                sl.in_think = false;
                sl.think_closed = true;
                if (sl.req && sl.req->params.live_control) {
                    sl.req->params.live_control->in_think.store(false, std::memory_order_release);
                    sl.req->params.live_control->think_closed.store(true, std::memory_order_release);
                }
                return;
            }
            if (synthetic_force) {
                sl.soft_thinking_converged = true;
                return;
            }
        }

        const uint32_t m = static_cast<uint32_t>(cand_ids.size());
        std::vector<float> rows(static_cast<size_t>(m) * static_cast<size_t>(n_embd_), 0.0f);
        const uint32_t got = llama_model_get_tok_embd_rows(model_, cand_ids.data(), m, rows.data());
        if (got != m * static_cast<uint32_t>(n_embd_)) {
            return;
        }
        sl.next_soft_embd.assign(static_cast<size_t>(n_embd_inp_), 0.0f);
        for (uint32_t i = 0; i < m; ++i) {
            const float w = cand_p[i] * soft_embd_scale_;
            const float* src = rows.data() + static_cast<size_t>(i) * static_cast<size_t>(n_embd_);
            for (int32_t d = 0; d < n_embd_; ++d) {
                sl.next_soft_embd[static_cast<size_t>(d)] += w * src[d];
            }
        }
        sl.has_next_soft_embd = true;
        if (m > 1 && sl.soft_diverged_pos == SIZE_MAX) {
            sl.soft_diverged_pos = sl.n_pos;
        }
    };

    // Execute F5 (KVzip compression / workspace prewarm) and F7 (Git-style KV branches) strictly
    // on the scheduler thread so ctx_ / mem are never accessed concurrently.
    auto execute_scheduler_task = [&](const std::shared_ptr<SchedulerTask>& task) {
        auto finish_task = [&]() {
            std::lock_guard<std::mutex> tl(task->mtx);
            task->done = true;
            task->cv.notify_all();
        };
        auto task_cancelled = [&]() {
            return abort_requested_.load(std::memory_order_acquire) ||
                   stop_scheduler_ ||
                   (task->cancel_flag && task->cancel_flag->load(std::memory_order_acquire));
        };

        auto prefill_tokens_into_seq = [&](int32_t dst_seq,
                                           const std::vector<uint32_t>& toks,
                                           size_t start_pos,
                                           const std::atomic<bool>* cflag,
                                           bool sched_locked = false) -> bool {
            if (!batch || toks.empty()) return false;
            struct CtxCancel {
                AbortContext* ctx;
                CtxCancel(AbortContext* c, const std::atomic<bool>* f) : ctx(c) {
                    ctx->req_cancel.store(f, std::memory_order_release);
                }
                ~CtxCancel() { ctx->req_cancel.store(nullptr, std::memory_order_release); }
            } guard(&abort_ctx_, cflag);

            size_t cur = start_pos;
            while (cur < toks.size()) {
                if (abort_requested_.load(std::memory_order_acquire) || stop_scheduler_ ||
                    (cflag && cflag->load(std::memory_order_acquire))) {
                    return false;
                }
                const size_t step = std::min<size_t>(toks.size() - cur, n_batch_);
                llama_batch_ext_clear(batch);
                for (size_t j = 0; j < step; ++j) {
                    const size_t p = cur + j;
                    const int32_t bidx = llama_batch_ext_add_token(batch, dst_seq, static_cast<llama_token>(toks[p]));
                    if (bidx < 0) return false;
                    llama_pos pos_arr[4] = {static_cast<llama_pos>(p), static_cast<llama_pos>(p),
                                            static_cast<llama_pos>(p), 0};
                    llama_batch_ext_set_pos(batch, bidx, pos_arr);
                    llama_batch_ext_set_output_logits(batch, bidx, false);
                }
                int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                while (rc == 1) {
                    if (try_grow_kv_context(n_ctx_total_ + 256u)) {
                        rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                        continue;
                    }
                    bool evicted = false;
                    if (sched_locked) {
                        evicted = evict_one_cached_sequence();
                    } else {
                        std::lock_guard<std::mutex> lock(sched_mutex_);
                        evicted = evict_one_cached_sequence();
                    }
                    if (!evicted) break;
                    rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                }
                if (rc != 0) return false;
                llama_synchronize(ctx_);
                cur += step;
            }
            return true;
        };

        auto release_branch_seq = [&](BranchRecord& br) {
            if (br.info.seq_id >= 0) {
                llama_memory_seq_rm(mem, br.info.seq_id, -1, -1);
                branch_free_seq_ids_.push_back(br.info.seq_id);
                br.info.seq_id = -1;
            }
            br.info.resident_in_vram = false;
        };

        if (task->kind == SchedulerTask::Kind::CompressIdleKv) {
            if (task_cancelled()) {
                task->compress_result.preempted = true;
                finish_task();
                return;
            }
            if (!supports_partial_seq_rm_) {
                finish_task();
                return;
            }
            // If no uncompressed Radix entry qualifies, snapshot the longest idle slot into Radix first.
            {
                std::lock_guard<std::mutex> lock(sched_mutex_);
                bool has_cand = false;
                for (const auto& e : radix_entries_) {
                    if (!e.is_kvzip_compressed && !vision_sched::contains_media_sentinel(e.tokens) &&
                        e.tokens.size() >= task->min_tokens) {
                        has_cand = true;
                        break;
                    }
                }
                if (!has_cand) {
                    size_t best_len = 0;
                    int best_slot = -1;
                    for (size_t i = 0; i < slots_.size(); ++i) {
                        if (!slots_[i].req && !slots_[i].using_kvzip_prefix &&
                            !vision_sched::contains_media_sentinel(slots_[i].cached_tokens) &&
                            slots_[i].cached_tokens.size() >= task->min_tokens &&
                            slots_[i].cached_tokens.size() > best_len) {
                            best_len = slots_[i].cached_tokens.size();
                            best_slot = static_cast<int>(i);
                        }
                    }
                    if (best_slot >= 0) {
                        snapshot_to_radix(slots_[best_slot].seq_id, slots_[best_slot].cached_tokens,
                                          slots_[best_slot].cached_cell_next_pos);
                    }
                }
            }

            std::vector<int32_t> target_seqs;
            {
                std::lock_guard<std::mutex> lock(sched_mutex_);
                for (const auto& e : radix_entries_) {
                    if (!e.is_kvzip_compressed && !vision_sched::contains_media_sentinel(e.tokens) &&
                        e.tokens.size() >= task->min_tokens) {
                        target_seqs.push_back(e.seq_id);
                    }
                }
            }

            for (int32_t seq_id : target_seqs) {
                if (task_cancelled()) {
                    task->compress_result.preempted = true;
                    break;
                }
                std::vector<uint32_t> log_toks;
                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    for (const auto& e : radix_entries_) {
                        if (e.seq_id == seq_id && !e.is_kvzip_compressed) {
                            log_toks = e.tokens;
                            break;
                        }
                    }
                }
                if (log_toks.size() < task->min_tokens) continue;

                // Note: llama_kv_cache::state_write_meta iterates cur < n_seq_max (which equals n_slots_).
                // Virtual Radix seq_ids (>= n_slots_) must be copied into an idle slot (< n_slots_) before dumping!
                std::vector<uint8_t> raw_blob;
                int32_t dump_seq = seq_id;
                bool used_slot0_dump = false;
                if (seq_id >= static_cast<int32_t>(n_slots_) && !slots_.empty() && !slots_[0].req) {
                    Slot& sl0 = slots_[0];
                    if (!sl0.cached_tokens.empty()) {
                        snapshot_to_radix(sl0.seq_id, sl0.cached_tokens);
                    }
                    llama_memory_seq_rm(mem, sl0.seq_id, -1, -1);
                    sl0.cached_tokens.clear();
                    llama_memory_seq_cp(mem, seq_id, sl0.seq_id, 0, -1);
                    dump_seq = sl0.seq_id;
                    used_slot0_dump = true;
                }
                const size_t seq_sz = llama_state_seq_get_size(ctx_, dump_seq);
                if (seq_sz > 0) {
                    raw_blob.resize(seq_sz);
                    if (llama_state_seq_get_data(ctx_, raw_blob.data(), seq_sz, dump_seq) != seq_sz) {
                        raw_blob.clear();
                    }
                }
                if (used_slot0_dump) {
                    llama_memory_seq_rm(mem, slots_[0].seq_id, -1, -1);
                    slots_[0].cached_tokens.clear();
                }
                if (raw_blob.empty()) continue;

                // True KVzip context-reconstruction attention scoring via chunked teacher-forced probe
                // capturing post-RoPE Qcur-<il> tensors and scoring softmax(Qcur * K^T / sqrt(d_head)).
                std::vector<double> attn_scores;
                bool have_attn_scores = false;
                if (n_layer_ > 0 && n_head_ > 0 && n_head_kv_ > 0 && !task_cancelled()) {
                    const std::vector<uint32_t> instr_toks =
                        tokenize("\n\nRepeat the exact text above word for word:\n", /*add_bos=*/false);
                    if (!instr_toks.empty()) {
                        std::vector<uint32_t> wanted_layers;
                        const uint32_t nl = static_cast<uint32_t>(n_layer_);
                        if (nl >= 6) {
                            const uint32_t cands[6] = {
                                nl / 4,
                                (3 * nl) / 8,
                                nl / 2,
                                (5 * nl) / 8,
                                (3 * nl) / 4,
                                (7 * nl) / 8,
                            };
                            for (uint32_t l : cands) {
                                if (wanted_layers.empty() || wanted_layers.back() != l) {
                                    wanted_layers.push_back(l);
                                }
                            }
                        } else {
                            wanted_layers.push_back(0);
                            if (nl >= 3) wanted_layers.push_back(nl / 2);
                            if (nl >= 2) wanted_layers.push_back(nl - 1);
                        }

                        struct KvzipEvalCapture {
                            bool active = false;
                            std::vector<uint32_t> wanted;
                            std::unordered_map<uint32_t, std::vector<float>> q_by_layer;
                            static bool cb(struct ggml_tensor* t, bool ask, void* user_data) {
                                auto* cap = static_cast<KvzipEvalCapture*>(user_data);
                                if (!cap || !cap->active || !t || t->op != GGML_OP_ROPE) return false;
                                if (std::strncmp(t->name, "Qcur-", 5) != 0) return false;
                                char* endp = nullptr;
                                const long il_l = std::strtol(t->name + 5, &endp, 10);
                                if (endp == t->name + 5 || il_l < 0) return false;
                                const uint32_t il = static_cast<uint32_t>(il_l);
                                bool is_wanted = false;
                                for (uint32_t w : cap->wanted) {
                                    if (w == il) { is_wanted = true; break; }
                                }
                                if (!is_wanted) return false;
                                if (ask) return true;
                                if (t->type == GGML_TYPE_F32) {
                                    const size_t ne = static_cast<size_t>(ggml_nelements(t));
                                    auto& dst = cap->q_by_layer[il];
                                    dst.resize(ne);
                                    ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
                                }
                                return true;
                            }
                        } cap;
                        cap.wanted = wanted_layers;

                        const size_t P = instr_toks.size();
                        const size_t chunk_max = 256u;
                        const size_t max_probe_batch = P + std::min<size_t>(log_toks.size(), chunk_max);
                        const uint32_t probe_ctx_sz =
                            static_cast<uint32_t>(log_toks.size() + max_probe_batch + 32u);

                        llama_context_params pcp = llama_context_default_params();
                        pcp.n_ctx = probe_ctx_sz;
                        pcp.n_batch = static_cast<uint32_t>(max_probe_batch);
                        pcp.n_ubatch = static_cast<uint32_t>(max_probe_batch);
                        pcp.n_seq_max = 1;
                        pcp.n_outputs_max = static_cast<int32_t>(max_probe_batch);
                        pcp.n_outputs_max_per_seq = static_cast<int32_t>(max_probe_batch);
                        pcp.n_threads = static_cast<int32_t>(effective_threads_);
                        pcp.n_threads_batch = static_cast<int32_t>(effective_threads_);
                        pcp.flash_attn_type =
                            (opts_.flash_attn || ggml_is_quantized(static_cast<ggml_type>(effective_type_v_)))
                                ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                : LLAMA_FLASH_ATTN_TYPE_AUTO;
                        pcp.type_k = static_cast<ggml_type>(effective_type_k_);
                        pcp.type_v = static_cast<ggml_type>(effective_type_v_);
                        pcp.no_perf = true;
                        pcp.offload_kqv = (effective_gpu_layers_ > 0);
                        pcp.op_offload = (effective_gpu_layers_ > 0);
                        pcp.kv_unified = true;
                        pcp.cb_eval = &KvzipEvalCapture::cb;
                        pcp.cb_eval_user_data = &cap;

                        llama_context* probe_ctx = llama_init_from_model(model_, pcp);
                        if (probe_ctx) {
                            llama_batch_ext* pbatch = llama_batch_ext_init(probe_ctx);
                            if (pbatch) {
                                llama_memory_t pmem = llama_get_memory(probe_ctx);
                                const size_t N_tok = log_toks.size();
                                const int32_t n_vocab_p = llama_vocab_n_tokens(vocab_);
                                std::vector<double> token_surprisal(N_tok, 0.0);
                                bool pass1_ok = (n_vocab_p > 0);
                                // Pass 1: compute per-token autoregressive surprisal while populating seq 0 KV cache.
                                if (pass1_ok) {
                                    token_surprisal[0] = 6.0;
                                    cap.active = false;
                                    llama_memory_seq_rm(pmem, 0, -1, -1);
                                    for (size_t cs = 0; cs < N_tok && !task_cancelled(); cs += chunk_max) {
                                        const size_t ce = std::min(N_tok, cs + chunk_max);
                                        const size_t M = ce - cs;
                                        llama_batch_ext_clear(pbatch);
                                        bool b_ok = true;
                                        for (size_t j = 0; j < M; ++j) {
                                            const int32_t bi = llama_batch_ext_add_token(
                                                pbatch, 0, static_cast<llama_token>(log_toks[cs + j]));
                                            if (bi < 0) { b_ok = false; break; }
                                            const llama_pos pv = static_cast<llama_pos>(cs + j);
                                            llama_pos pa[4] = {pv, pv, pv, 0};
                                            llama_batch_ext_set_pos(pbatch, bi, pa);
                                            llama_batch_ext_set_output_logits(pbatch, bi, true);
                                        }
                                        if (!b_ok || llama_process(probe_ctx, LLAMA_PROCESS_TYPE_DECODE, pbatch) != 0) {
                                            pass1_ok = false;
                                            break;
                                        }
                                        for (size_t j = 0; j < M && cs + j + 1 < N_tok; ++j) {
                                            const int32_t next_tid = static_cast<int32_t>(log_toks[cs + j + 1]);
                                            const float* lrow = llama_get_logits_ith(probe_ctx, static_cast<int32_t>(j));
                                            if (!lrow || next_tid < 0 || next_tid >= n_vocab_p) {
                                                pass1_ok = false;
                                                break;
                                            }
                                            float max_l = -1e30f;
                                            for (int32_t v = 0; v < n_vocab_p; ++v) {
                                                const float lv = lrow[v];
                                                if (lv > max_l) max_l = lv;
                                            }
                                            double lse = 0.0;
                                            for (int32_t v = 0; v < n_vocab_p; ++v) {
                                                lse += std::exp(static_cast<double>(lrow[v] - max_l));
                                            }
                                            const double nll =
                                                std::log(std::max(lse, 1e-30)) - static_cast<double>(lrow[next_tid] - max_l);
                                            token_surprisal[cs + j + 1] = std::clamp(nll, 0.0, 14.0);
                                        }
                                        if (!pass1_ok) break;
                                    }
                                }
                                if (!pass1_ok) {
                                    // Fall back to restoring raw_blob if Pass 1 did not succeed.
                                    llama_memory_seq_rm(pmem, 0, -1, -1);
                                    if (llama_state_seq_set_data(probe_ctx, raw_blob.data(), raw_blob.size(), 0) == 0) {
                                        pass1_ok = false;
                                    }
                                }

                                // Pass 2: causal teacher-forced reconstruction attention capture.
                                cap.active = true;
                                attn_scores.assign(N_tok, 0.0);
                                bool all_ok = true;
                                for (size_t cs = 0; cs < N_tok && !task_cancelled(); cs += chunk_max) {
                                    const size_t ce = std::min(N_tok, cs + chunk_max);
                                    const size_t M = ce - cs;
                                    llama_memory_seq_rm(pmem, 0, static_cast<llama_pos>(N_tok), -1);
                                    llama_batch_ext_clear(pbatch);
                                    bool b_ok = true;
                                    for (size_t j = 0; j < P; ++j) {
                                        const int32_t bi = llama_batch_ext_add_token(
                                            pbatch, 0, static_cast<llama_token>(instr_toks[j]));
                                        if (bi < 0) { b_ok = false; break; }
                                        const llama_pos pv = static_cast<llama_pos>(N_tok + j);
                                        llama_pos pa[4] = {pv, pv, pv, 0};
                                        llama_batch_ext_set_pos(pbatch, bi, pa);
                                        llama_batch_ext_set_output_logits(pbatch, bi, false);
                                    }
                                    for (size_t j = 0; b_ok && j < M; ++j) {
                                        const int32_t bi = llama_batch_ext_add_token(
                                            pbatch, 0, static_cast<llama_token>(log_toks[cs + j]));
                                        if (bi < 0) { b_ok = false; break; }
                                        const llama_pos pv = static_cast<llama_pos>(N_tok + P + j);
                                        llama_pos pa[4] = {pv, pv, pv, 0};
                                        llama_batch_ext_set_pos(pbatch, bi, pa);
                                        llama_batch_ext_set_output_logits(pbatch, bi, (j + 1 == M));
                                    }
                                    if (!b_ok) { all_ok = false; break; }
                                    cap.q_by_layer.clear();
                                    if (llama_process(probe_ctx, LLAMA_PROCESS_TYPE_DECODE, pbatch) != 0) {
                                        all_ok = false;
                                        break;
                                    }
                                    llama_synchronize(probe_ctx);
                                    if (task_cancelled()) { all_ok = false; break; }
                                    const size_t psz = llama_state_seq_get_size(probe_ctx, 0);
                                    if (psz == 0) { all_ok = false; break; }
                                    std::vector<uint8_t> pblob(psz);
                                    if (llama_state_seq_get_data(probe_ctx, pblob.data(), psz, 0) != psz) {
                                        all_ok = false;
                                        break;
                                    }
                                    std::vector<std::pair<uint32_t, std::vector<float>>> cap_vec;
                                    cap_vec.reserve(cap.q_by_layer.size());
                                    for (auto& kv_pair : cap.q_by_layer) {
                                        cap_vec.emplace_back(kv_pair.first, std::move(kv_pair.second));
                                    }
                                    if (!score_kvzip_reconstruction_attention(
                                            pblob,
                                            static_cast<uint32_t>(N_tok),
                                            static_cast<uint32_t>(P),
                                            static_cast<uint32_t>(M),
                                            n_head_,
                                            n_head_kv_,
                                            cap_vec,
                                            attn_scores,
                                            static_cast<uint32_t>(cs))) {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                have_attn_scores = all_ok && !task_cancelled();

                                if (pass1_ok && !task_cancelled()) {
                                    std::vector<double> norm_a(N_tok, 0.0);
                                    if (have_attn_scores && attn_scores.size() == N_tok) {
                                        double max_a = 0.0;
                                        for (size_t i = std::min<size_t>(4, N_tok); i < N_tok; ++i) {
                                            if (attn_scores[i] > max_a) max_a = attn_scores[i];
                                        }
                                        if (max_a > 1e-9) {
                                            for (size_t i = 0; i < N_tok; ++i) {
                                                norm_a[i] = std::clamp(attn_scores[i] / max_a, 0.0, 1.0);
                                            }
                                        }
                                    }
                                    std::vector<std::string> pieces(N_tok);
                                    for (size_t i = 0; i < N_tok; ++i) {
                                        pieces[i] = token_to_piece_str(vocab_, static_cast<llama_token>(log_toks[i]));
                                    }
                                    auto is_all_hspace = [](const std::string& s) -> bool {
                                        if (s.empty()) return false;
                                        for (char c : s) {
                                            if (c != ' ' && c != '\t') return false;
                                        }
                                        return true;
                                    };
                                    auto has_newline = [](const std::string& s) -> bool {
                                        return s.find('\n') != std::string::npos || s.find('\r') != std::string::npos;
                                    };
                                    struct EntitySpan {
                                        size_t begin = 0;
                                        size_t end = 0;
                                        bool line_break_before = false;
                                        double base_score = 0.0;
                                        double final_score = 0.0;
                                    };
                                    std::vector<EntitySpan> spans;
                                    spans.reserve(N_tok);
                                    for (size_t i = 0; i < N_tok; ++i) {
                                        const std::string& pc = pieces[i];
                                        const bool starts_ws = !pc.empty() && (pc[0] == ' ' || pc[0] == '\t' || pc[0] == '\n' || pc[0] == '\r');
                                        const bool prev_nl = (i > 0) && has_newline(pieces[i - 1]);
                                        const bool prev_hspace = (i > 0) && is_all_hspace(pieces[i - 1]);
                                        const bool is_kv_sep = (pc == ":" || pc == ": " || pc == "=");
                                        const bool prev_kv_sep = (i > 0) && (pieces[i - 1] == ":" || pieces[i - 1] == ": " || pieces[i - 1] == "=");
                                        if (i == 0 || starts_ws || prev_nl || prev_hspace || is_kv_sep || prev_kv_sep) {
                                            EntitySpan sp;
                                            sp.begin = i;
                                            sp.end = i + 1;
                                            sp.line_break_before = (i == 0) || prev_nl || (!pc.empty() && (pc[0] == '\n' || pc[0] == '\r'));
                                            spans.push_back(sp);
                                        } else {
                                            spans.back().end = i + 1;
                                        }
                                    }
                                    for (auto& sp : spans) {
                                        double joint_nll = 0.0;
                                        double max_span_a = 0.0;
                                        for (size_t t = sp.begin; t < sp.end; ++t) {
                                            joint_nll += std::min(token_surprisal[t], 11.0);
                                            if (norm_a[t] > max_span_a) max_span_a = norm_a[t];
                                        }
                                        const size_t len = sp.end - sp.begin;
                                        const double damped_info = std::min(28.0, joint_nll) /
                                                                   (1.0 + 0.04 * static_cast<double>(len > 1 ? (len - 1) : 0));
                                        sp.base_score = damped_info * (0.60 + 0.60 * max_span_a) + 2.0 * max_span_a;
                                        sp.final_score = sp.base_score;
                                    }
                                    // Propagate key-value binding credit up to 4 spans backward on the SAME line (never across '\n').
                                    const double kBackDecay[4] = {0.86, 0.78, 0.70, 0.62};
                                    for (size_t s = 0; s < spans.size(); ++s) {
                                        if (spans[s].line_break_before) continue;
                                        for (size_t dist = 1; dist <= 4 && dist <= s; ++dist) {
                                            const size_t p_idx = s - dist;
                                            const double cand = spans[s].base_score * kBackDecay[dist - 1];
                                            if (cand > spans[p_idx].final_score) {
                                                spans[p_idx].final_score = cand;
                                            }
                                            if (spans[p_idx].line_break_before) break;
                                        }
                                    }
                                    attn_scores.assign(N_tok, 0.0);
                                    for (const auto& sp : spans) {
                                        for (size_t t = sp.begin; t < sp.end; ++t) {
                                            attn_scores[t] = sp.final_score + 1e-4 * norm_a[t];
                                        }
                                    }
                                    have_attn_scores = true;
                                }
                            }
                            if (pbatch) llama_batch_ext_free(pbatch);
                            llama_free(probe_ctx);
                        }
                    }
                }

                if (task_cancelled()) {
                    task->compress_result.preempted = true;
                    break;
                }

                // Collect only true turn-end boundaries as protected anchors so formatting newlines do not starve content cells.
                std::vector<uint32_t> prot;
                for (size_t i = 0; i < log_toks.size(); ++i) {
                    const int32_t t = static_cast<int32_t>(log_toks[i]);
                    if (std::find(turn_end_token_ids_.begin(), turn_end_token_ids_.end(), t) !=
                        turn_end_token_ids_.end()) {
                        prot.push_back(static_cast<uint32_t>(i));
                    }
                }

                std::vector<uint8_t> comp_blob;
                KvzipBlobStats st{};
                NvmeKvStore* cold_store = (nvme_kv_store_ && !kv_virtual_is_qsa_) ? nvme_kv_store_.get() : nullptr;
                const uint32_t vkv_sid = static_cast<uint32_t>(std::max<int32_t>(0, seq_id));
                if (!compress_llama_seq_state_kvzip_tiered(raw_blob,
                                                           static_cast<uint32_t>(log_toks.size()),
                                                           task->retain_ratio,
                                                           prot,
                                                           comp_blob,
                                                           cold_store,
                                                           vkv_sid,
                                                           &st,
                                                           /*sink_tokens=*/4u,
                                                           /*min_recent_tokens=*/16u,
                                                           have_attn_scores ? &attn_scores : nullptr)) {
                    continue;
                }
                if (task_cancelled()) {
                    task->compress_result.preempted = true;
                    break;
                }
                if (st.kept_cells >= st.original_cells) continue;

                llama_memory_seq_rm(mem, seq_id, -1, -1);
                if (llama_state_seq_set_data(ctx_, comp_blob.data(), comp_blob.size(), seq_id) == 0) {
                    // Restore original blob cleanly on reload failure.
                    llama_state_seq_set_data(ctx_, raw_blob.data(), raw_blob.size(), seq_id);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    for (auto& e : radix_entries_) {
                        if (e.seq_id == seq_id) {
                            e.physical_cells = st.kept_cells;
                            e.is_kvzip_compressed = true;
                            e.has_vkv_cold = (st.demoted_blocks > 0);
                            e.vkv_cold_seq_id = vkv_sid;
                            e.vkv_demoted_blocks = st.demoted_blocks;
                            e.last_used_tick = ++radix_tick_;
                            break;
                        }
                    }
                    // Free duplicate uncompressed idle-slot copies matching this compressed entry.
                    for (auto& sl_i : slots_) {
                        if (!sl_i.req && sl_i.seq_id != seq_id && sl_i.cached_tokens == log_toks) {
                            llama_memory_seq_rm(mem, sl_i.seq_id, -1, -1);
                            sl_i.cached_tokens.clear();
                        }
                    }
                }
                if (kv_disk_cache_) {
                    const auto to_save = (st.demoted_blocks > 0)
                                             ? encode_kvzip_vkv_footer(comp_blob, vkv_sid, st.demoted_blocks)
                                             : comp_blob;
                    (void)kv_disk_cache_->save_kvzip_entry(log_toks, to_save, st.kept_cells);
                }
                ++task->compress_result.sequences_compressed;
                task->compress_result.cells_before += st.original_cells;
                task->compress_result.cells_after += st.kept_cells;
                if (st.bytes_before > st.bytes_after) {
                    task->compress_result.bytes_saved += (st.bytes_before - st.bytes_after);
                }
            }
            task->ok = true;
            finish_task();
            return;
        }

        if (task->kind == SchedulerTask::Kind::PrewarmWorkspace) {
            if (!modular_kv_store_ || !batch || slots_.empty() || task_cancelled()) {
                finish_task();
                return;
            }
            const auto spans = segment_tokens_modular(task->tokens, structural_break_tids_);
            bool any_missing = false;
            for (const auto& s : spans) {
                if (s.length >= 48 && !modular_kv_store_->contains(task->tokens.data() + s.start, s.length)) {
                    any_missing = true;
                    break;
                }
            }
            if (!any_missing) {
                task->ok = true;
                finish_task();
                return;
            }
            Slot& sl0 = slots_[0];
            if (!sl0.cached_tokens.empty()) {
                snapshot_to_radix(sl0.seq_id, sl0.cached_tokens);
            }
            llama_memory_seq_rm(mem, sl0.seq_id, -1, -1);
            sl0.cached_tokens.clear();
            const size_t limit = std::min<size_t>(task->tokens.size(), n_ctx_per_slot_ > 4 ? (n_ctx_per_slot_ - 4) : 0);
            if (limit < 48) {
                finish_task();
                return;
            }
            std::vector<uint32_t> clipped(task->tokens.begin(), task->tokens.begin() + static_cast<ptrdiff_t>(limit));
            if (prefill_tokens_into_seq(sl0.seq_id, clipped, 0, task->cancel_flag ? task->cancel_flag.get() : nullptr)) {
                const size_t seq_sz = llama_state_seq_get_size(ctx_, sl0.seq_id);
                if (seq_sz > 0) {
                    std::vector<uint8_t> blob(seq_sz);
                    if (llama_state_seq_get_data(ctx_, blob.data(), seq_sz, sl0.seq_id) == seq_sz) {
                        size_t stored = 0;
                        for (const auto& s : segment_tokens_modular(clipped, structural_break_tids_)) {
                            if (s.length < 48 || task_cancelled()) continue;
                            if (modular_kv_store_->contains(clipped.data() + s.start, s.length)) continue;
                            std::vector<uint8_t> cblob;
                            uint16_t ho = 0, hl = 0;
                            if (!slice_llama_seq_state_chunk(blob, static_cast<uint32_t>(s.start),
                                                             static_cast<uint32_t>(s.start + s.length), cblob, &ho, &hl)) {
                                continue;
                            }
                            std::vector<uint32_t> ctoks(clipped.begin() + static_cast<ptrdiff_t>(s.start),
                                                        clipped.begin() + static_cast<ptrdiff_t>(s.start + s.length));
                            if (kv_disk_cache_) {
                                enqueue_modular_chunk_save(ctoks, static_cast<uint32_t>(s.start), ho, hl, cblob);
                            }
                            modular_kv_store_->put(ctoks, static_cast<uint32_t>(s.start), ho, hl, std::move(cblob));
                            ++stored;
                        }
                        task->out_size = stored;
                    }
                }
                llama_memory_seq_rm(mem, sl0.seq_id, -1, -1);
            } else {
                llama_memory_seq_rm(mem, sl0.seq_id, -1, -1);
            }
            task->ok = true;
            finish_task();
            return;
        }

        if (task->kind == SchedulerTask::Kind::BranchCreate) {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            auto existing = kv_branches_.find(task->branch_id);
            if (existing != kv_branches_.end()) {
                release_branch_seq(existing->second);
                kv_branches_.erase(existing);
            }
            int32_t dst_seq = -1;
            if (!branch_free_seq_ids_.empty()) {
                dst_seq = branch_free_seq_ids_.back();
                branch_free_seq_ids_.pop_back();
            }
            BranchRecord br;
            br.info.branch_id = task->branch_id;
            br.info.model_id = metadata_.model_name;
            br.info.fork_cursor = 0;
            br.info.token_count = task->tokens.size();
            br.info.seq_id = dst_seq;
            br.tokens = task->tokens;
            br.last_used_tick = ++radix_tick_;

            if (!task->tokens.empty() && !slots_.empty()) {
                // Check if any resident slot/radix already matches the prefix!
                int32_t donor_seq = -1;
                size_t donor_lcp = 0;
                for (const auto& sl : slots_) {
                    if (sl.cached_tokens.empty()) continue;
                    size_t lcp = longest_common_prefix(sl.cached_tokens, task->tokens);
                    if (lcp > donor_lcp) { donor_lcp = lcp; donor_seq = sl.seq_id; }
                }
                for (const auto& re : radix_entries_) {
                    if (re.is_kvzip_compressed) continue;
                    size_t lcp = longest_common_prefix(re.tokens, task->tokens);
                    if (lcp > donor_lcp) { donor_lcp = lcp; donor_seq = re.seq_id; }
                }
                Slot& work_sl = slots_[0];
                if (donor_seq >= 0 && donor_lcp > 0) {
                    if (donor_seq != work_sl.seq_id) {
                        llama_memory_seq_rm(mem, work_sl.seq_id, -1, -1);
                        llama_memory_seq_cp(mem, donor_seq, work_sl.seq_id, 0, static_cast<llama_pos>(donor_lcp));
                    } else {
                        llama_memory_seq_rm(mem, work_sl.seq_id, static_cast<llama_pos>(donor_lcp), -1);
                    }
                    work_sl.cached_tokens.assign(task->tokens.begin(), task->tokens.begin() + static_cast<ptrdiff_t>(donor_lcp));
                } else {
                    llama_memory_seq_rm(mem, work_sl.seq_id, -1, -1);
                    work_sl.cached_tokens.clear();
                    donor_lcp = 0;
                }
                const bool pf_ok = (donor_lcp == task->tokens.size()) ||
                                   prefill_tokens_into_seq(work_sl.seq_id, task->tokens, donor_lcp, nullptr, /*sched_locked=*/true);
                if (!pf_ok) {
                    if (dst_seq >= 0) branch_free_seq_ids_.push_back(dst_seq);
                    task->error = "Failed to prefill KV branch tokens";
                    finish_task();
                    return;
                }
                work_sl.cached_tokens = task->tokens;
                const llama_pos pmax = llama_memory_seq_pos_max(mem, work_sl.seq_id);
                br.info.physical_kv_cells = (pmax >= 0) ? static_cast<size_t>(pmax + 1) : 0;
                if (dst_seq >= 0) {
                    llama_memory_seq_rm(mem, dst_seq, -1, -1);
                    llama_memory_seq_cp(mem, work_sl.seq_id, dst_seq, 0, static_cast<llama_pos>(task->tokens.size()));
                    br.info.resident_in_vram = true;
                } else {
                    const size_t sz = llama_state_seq_get_size(ctx_, work_sl.seq_id);
                    if (sz > 0) {
                        br.ctx_blob.resize(sz);
                        if (llama_state_seq_get_data(ctx_, br.ctx_blob.data(), sz, work_sl.seq_id) != sz) {
                            br.ctx_blob.clear();
                        }
                    }
                }
            }
            task->branch_info = br.info;
            kv_branches_[task->branch_id] = std::move(br);
            task->ok = true;
            finish_task();
            return;
        }

        if (task->kind == SchedulerTask::Kind::BranchFork) {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            auto pit = kv_branches_.find(task->parent_id);
            if (pit == kv_branches_.end()) {
                task->error = "Parent KV branch not found: " + task->parent_id;
                finish_task();
                return;
            }
            auto old = kv_branches_.find(task->branch_id);
            if (old != kv_branches_.end()) {
                release_branch_seq(old->second);
                kv_branches_.erase(old);
            }
            const auto& parent = pit->second;
            const size_t fork_pos = (task->at_token < 0)
                                        ? parent.tokens.size()
                                        : std::min<size_t>(static_cast<size_t>(task->at_token), parent.tokens.size());
            int32_t child_seq = -1;
            if (!branch_free_seq_ids_.empty()) {
                child_seq = branch_free_seq_ids_.back();
                branch_free_seq_ids_.pop_back();
            }
            BranchRecord child;
            child.info.branch_id = task->branch_id;
            child.info.parent_branch = task->parent_id;
            child.info.model_id = metadata_.model_name;
            child.info.fork_cursor = fork_pos;
            child.info.token_count = fork_pos;
            child.info.seq_id = child_seq;
            child.tokens.assign(parent.tokens.begin(), parent.tokens.begin() + static_cast<ptrdiff_t>(fork_pos));
            child.last_used_tick = ++radix_tick_;

            if (parent.info.seq_id >= 0 && child_seq >= 0 && fork_pos > 0) {
                // Zero-copy CoW fork in unified KV pool!
                llama_memory_seq_rm(mem, child_seq, -1, -1);
                llama_memory_seq_cp(mem, parent.info.seq_id, child_seq, 0, static_cast<llama_pos>(fork_pos));
                child.info.resident_in_vram = true;
                const llama_pos pmax = llama_memory_seq_pos_max(mem, child_seq);
                child.info.physical_kv_cells = (pmax >= 0) ? static_cast<size_t>(pmax + 1) : 0;
            } else if (!parent.ctx_blob.empty()) {
                child.ctx_blob = parent.ctx_blob;
                child.info.physical_kv_cells = fork_pos;
            } else {
                child.info.physical_kv_cells = fork_pos;
            }
            task->branch_info = child.info;
            kv_branches_[task->branch_id] = std::move(child);
            task->ok = true;
            finish_task();
            return;
        }

        if (task->kind == SchedulerTask::Kind::BranchRewind) {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            auto it = kv_branches_.find(task->branch_id);
            if (it == kv_branches_.end()) {
                task->error = "KV branch not found: " + task->branch_id;
                finish_task();
                return;
            }
            auto& br = it->second;
            const size_t target = std::min(task->to_token, br.tokens.size());
            if (br.info.seq_id >= 0) {
                llama_memory_seq_rm(mem, br.info.seq_id, static_cast<llama_pos>(target), -1);
                const llama_pos pmax = llama_memory_seq_pos_max(mem, br.info.seq_id);
                br.info.physical_kv_cells = (pmax >= 0) ? static_cast<size_t>(pmax + 1) : 0;
            } else {
                br.ctx_blob.clear();
                br.info.physical_kv_cells = target;
            }
            for (auto& sl_i : slots_) {
                if (!sl_i.req && sl_i.cached_tokens.size() > target &&
                    std::equal(br.tokens.begin(), br.tokens.begin() + static_cast<ptrdiff_t>(target),
                               sl_i.cached_tokens.begin())) {
                    llama_memory_seq_rm(mem, sl_i.seq_id, static_cast<llama_pos>(target), -1);
                    sl_i.cached_tokens.resize(target);
                }
            }
            br.tokens.resize(target);
            br.info.token_count = target;
            if (br.info.fork_cursor > target) br.info.fork_cursor = target;
            task->out_size = target;
            task->ok = true;
            finish_task();
            return;
        }

        if (task->kind == SchedulerTask::Kind::BranchSquashMerge) {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            auto sit = kv_branches_.find(task->parent_id);
            auto tit = kv_branches_.find(task->branch_id);
            if (sit == kv_branches_.end()) {
                task->merge_result.error = "Source KV branch not found: " + task->parent_id;
                finish_task();
                return;
            }
            if (tit == kv_branches_.end()) {
                task->merge_result.error = "Target KV branch not found: " + task->branch_id;
                finish_task();
                return;
            }
            if (task->parent_id == task->branch_id) {
                task->merge_result.error = "source_branch and target_branch must differ";
                finish_task();
                return;
            }
            auto& src = sit->second;
            auto& tgt = tit->second;
            const size_t fork_cur = src.info.fork_cursor;
            const size_t src_len = src.tokens.size();
            task->merge_result.target_cursor_before = tgt.tokens.size();
            task->merge_result.discarded_intermediate_tokens = (src_len > fork_cur) ? (src_len - fork_cur) : 0;
            task->merge_result.spliced_summary_tokens = task->tokens.size();
            task->merge_result.recomputed_parent_tokens = 0;

            // Free intermediate sub-branch KV cells first to reclaim UMA memory.
            if (task->delete_source) {
                const auto src_tokens = src.tokens;
                release_branch_seq(src);
                for (auto& sl_i : slots_) {
                    if (!sl_i.req && sl_i.cached_tokens.size() > fork_cur &&
                        sl_i.cached_tokens.size() <= src_tokens.size() &&
                        std::equal(sl_i.cached_tokens.begin(), sl_i.cached_tokens.end(), src_tokens.begin())) {
                        llama_memory_seq_rm(mem, sl_i.seq_id, static_cast<llama_pos>(fork_cur), -1);
                        sl_i.cached_tokens.resize(fork_cur);
                    }
                }
                kv_branches_.erase(sit);
                task->merge_result.source_deleted = true;
            }

            const size_t old_len = tgt.tokens.size();
            tgt.tokens.insert(tgt.tokens.end(), task->tokens.begin(), task->tokens.end());
            tgt.info.token_count = tgt.tokens.size();
            if (task->prefill_now && tgt.info.seq_id >= 0 && !task->tokens.empty() && !slots_.empty() &&
                tgt.tokens.size() < n_ctx_per_slot_) {
                Slot& work_sl = slots_[0];
                llama_memory_seq_rm(mem, work_sl.seq_id, -1, -1);
                llama_memory_seq_cp(mem, tgt.info.seq_id, work_sl.seq_id, 0, static_cast<llama_pos>(old_len));
                if (prefill_tokens_into_seq(work_sl.seq_id, tgt.tokens, old_len, nullptr, /*sched_locked=*/true)) {
                    work_sl.cached_tokens = tgt.tokens;
                    llama_memory_seq_rm(mem, tgt.info.seq_id, -1, -1);
                    llama_memory_seq_cp(mem, work_sl.seq_id, tgt.info.seq_id, 0, static_cast<llama_pos>(tgt.tokens.size()));
                    const llama_pos pmax = llama_memory_seq_pos_max(mem, tgt.info.seq_id);
                    tgt.info.physical_kv_cells = (pmax >= 0) ? static_cast<size_t>(pmax + 1) : 0;
                    tgt.info.resident_in_vram = true;
                }
            }
            task->merge_result.target_cursor_after = tgt.tokens.size();
            task->merge_result.ok = true;
            task->ok = true;
            finish_task();
            return;
        }

        if (task->kind == SchedulerTask::Kind::BranchDelete) {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            auto it = kv_branches_.find(task->branch_id);
            if (it == kv_branches_.end()) {
                task->ok = false;
                finish_task();
                return;
            }
            const auto del_tokens = it->second.tokens;
            const size_t del_fork = it->second.info.fork_cursor;
            release_branch_seq(it->second);
            for (auto& sl_i : slots_) {
                if (!sl_i.req && sl_i.cached_tokens.size() > del_fork &&
                    sl_i.cached_tokens.size() <= del_tokens.size() &&
                    std::equal(sl_i.cached_tokens.begin(), sl_i.cached_tokens.end(), del_tokens.begin())) {
                    llama_memory_seq_rm(mem, sl_i.seq_id, static_cast<llama_pos>(del_fork), -1);
                    sl_i.cached_tokens.resize(del_fork);
                }
            }
            kv_branches_.erase(it);
            task->ok = true;
            finish_task();
            return;
        }

        finish_task();
    };

    while (true) {
        std::vector<std::shared_ptr<ActiveRequest>> fail_immediately;
        std::vector<std::shared_ptr<SchedulerTask>> tasks_to_run;

        {
            std::unique_lock<std::mutex> lock(sched_mutex_);
            auto any_active = [this]() {
                for (const auto& sl : slots_) {
                    if (sl.req) return true;
                }
                return false;
            };
            sched_cv_.wait(lock, [this, &any_active]() {
                return stop_scheduler_ || clear_cache_requested_ ||
                       !pending_queue_.empty() || !sched_tasks_.empty() || any_active();
            });

            if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
                const std::string reason = stop_scheduler_ ? "LlamaEngine shutting down" : "Generation aborted";
                while (!pending_queue_.empty()) {
                    fail_immediately.push_back(pending_queue_.front());
                    pending_queue_.pop_front();
                }
                pending_count_atomic_.store(0, std::memory_order_relaxed);
                while (!sched_tasks_.empty()) {
                    auto t = sched_tasks_.front();
                    sched_tasks_.pop_front();
                    std::lock_guard<std::mutex> tl(t->mtx);
                    t->error = reason;
                    t->compress_result.preempted = true;
                    t->done = true;
                    t->cv.notify_all();
                }
                for (auto& sl : slots_) {
                    if (sl.req) finish_slot(sl, reason);
                }
                const bool exit_loop = stop_scheduler_;
                lock.unlock();
                for (auto& req : fail_immediately) {
                    {
                        std::lock_guard<std::mutex> rl(req->mtx);
                        req->error_msg = reason;
                        req->done = true;
                    }
                    req->cv.notify_all();
                }
                if (exit_loop) break;
                continue;
            }

            if (!any_active() && pending_queue_.empty() && !sched_tasks_.empty()) {
                while (!sched_tasks_.empty()) {
                    tasks_to_run.push_back(sched_tasks_.front());
                    sched_tasks_.pop_front();
                }
            }
        }
        if (!tasks_to_run.empty()) {
            for (const auto& t : tasks_to_run) {
                execute_scheduler_task(t);
            }
            continue;
        }
        {
            std::unique_lock<std::mutex> lock(sched_mutex_);

                if (clear_cache_requested_) {
                    for (auto& sl : slots_) {
                        if (!sl.req) {
                            llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                            sl.cached_tokens.clear();
                            sl.cached_cell_next_pos.clear();
                        if (draft_mem) {
                            llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
                            sl.draft_cached_tokens.clear();
                            sl.dspark_kv_min_pos = 0;
                        }
                        if (mtp_mem) {
                            llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                            sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                            sl.mtp_pos = 0;
                            sl.mtp_kv_synced = true;
                            sl.mtp_step0_cached = false;
                            sl.mtp_prop0_ready = false;
                            sl.mtp_deferred_start_pos = 0;
                            sl.mtp_deferred_toks.clear();
                            sl.mtp_deferred_h.clear();
                        }
                        sl.spec_ema_ms_per_tok = 0.0;
                        sl.spec_ema_step_ms = 0.0;
                        sl.spec_ema_toks = 0.0;
                        sl.nospec_ema_ms_per_tok = 0.0;
                        sl.spec_acc_ema = 0.75;
                        sl.spec_steps_in_window = 0;
                        sl.spec_baseline_probes_left = 0;
                        sl.spec_pause_remaining = 0;
                        sl.spec_pause_length = 12;
                        sl.dflash_depth_acc_ema = {
                            0.72, 0.68, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54,
                            0.52, 0.50, 0.48, 0.46, 0.44, 0.42, 0.40, 0.38
                        };
                        sl.dflash_draft_ms_ema = 0.0;
                        sl.dflash_t0_ms_ema = 0.0;
                        sl.dflash_c_rel_ema = 0.0;
                        sl.dflash_tree_pred_ema = 0.0;
                        sl.dflash_tree_acc_ema = 0.0;
                        sl.dflash_tree_head_pred_ema = 0.0;
                        sl.dflash_tree_head_acc_ema = 0.0;
                        sl.dflash_tree_tail_pred_ema = 0.0;
                        sl.dflash_tree_tail_acc_ema = 0.0;
                        sl.dflash_tree_steps = 0;
                        sl.dflash_b4_last_step = 0;
                        sl.dflash_b8_last_step = 0;
                        sl.dflash_tau = 0.0;
                        sl.dflash_opt_depth = 0;
                        sl.dflash_last_all_accepted = 0;
                        sl.dflash_obs_low_m = 0.0;
                        sl.dflash_obs_low_ms = 0.0;
                        sl.dflash_obs_high_m = 0.0;
                        sl.dflash_obs_high_ms = 0.0;
                        sl.dflash_last_propose_ms = 0.0;
                        sl.dflash_cal_steps = 0;
                    }
                }
                for (const auto& entry : radix_entries_) {
                    llama_memory_seq_rm(mem, entry.seq_id, -1, -1);
                    free_radix_seq_ids_.push_back(entry.seq_id);
                }
                radix_entries_.clear();
                hybrid_radix_entries_.clear();
                radix_entry_count_atomic_.store(0, std::memory_order_relaxed);
                if (modular_kv_store_) modular_kv_store_->clear();
                if (mod_scratch_seq_id_ >= 0) llama_memory_seq_rm(mem, mod_scratch_seq_id_, -1, -1);
                if (mod_stage_seq_id_ >= 0) llama_memory_seq_rm(mem, mod_stage_seq_id_, -1, -1);
                clear_cache_requested_ = false;
                cache_cv_.notify_all();
            }

            // Assign queued requests to free slots using Cross-Slot Shared Radix Prefix matching
            while (!pending_queue_.empty()) {
                bool has_free_slot = false;
                for (const auto& sl : slots_) {
                    if (!sl.req) {
                        has_free_slot = true;
                        break;
                    }
                }
                if (!has_free_slot) break;

                const auto& next_req = pending_queue_.front();
                if (is_req_cancelled(next_req)) {
                    auto cancelled_req = pending_queue_.front();
                    pending_queue_.pop_front();
                    pending_count_atomic_.store(pending_queue_.size(), std::memory_order_relaxed);
                    cancelled_req->error_msg = "Client disconnected";
                    fail_immediately.push_back(std::move(cancelled_req));
                    continue;
                }

                int best_src_seq_id = -1;
                int best_same_free_slot = -1;
                int best_src_slot_idx = -1;
                int best_radix_idx = -1;
                int best_hybrid_radix_idx = -1;
                size_t best_prefix = 0;
                bool best_from_branch = false;
                std::string matched_branch_id;
                std::vector<uint8_t> matched_branch_blob;
                bool best_is_kvzip = false;
                size_t best_kvzip_phys_cells = 0;
                size_t best_kvzip_log_len = 0;
                bool best_kvzip_has_vkv_cold = false;
                uint32_t best_kvzip_vkv_sid = 0;

                // F7: check explicit Git-style KV branch first.
                if (opts_.enable_prefix_cache && supports_partial_seq_rm_ &&
                    !next_req->is_multimodal && !next_req->params.kv_branch_id.empty()) {
                    auto bit = kv_branches_.find(next_req->params.kv_branch_id);
                    if (bit != kv_branches_.end()) {
                        size_t lcp = longest_common_prefix(bit->second.tokens, next_req->prompt);
                        if (lcp == next_req->prompt.size() && lcp > 0) --lcp;
                        if (lcp > 0) {
                            best_prefix = lcp;
                            best_from_branch = true;
                            matched_branch_id = bit->first;
                            if (bit->second.info.seq_id >= 0) {
                                best_src_seq_id = bit->second.info.seq_id;
                            } else {
                                matched_branch_blob = bit->second.ctx_blob;
                            }
                        }
                    }
                }

                const bool has_dflash_draft_mem =
                    (draft_is_dflash_family_ && draft_mem != nullptr) &&
                    (draft_n_ctx_per_slot_ == 0u || next_req->prompt.size() + 32u < draft_n_ctx_per_slot_);
                constexpr size_t kDFlashPreThinkSwaPad = 8u;
                const size_t dflash_swa_keep =
                    (has_dflash_draft_mem && dspark_swa_win_ > 0)
                        ? (static_cast<size_t>(dspark_swa_win_) + kDFlashPreThinkSwaPad)
                        : 0u;
                // Donor-less target-KV reuse (Disk, Radix, Spill, Modular, or unsynced slot) drops draft KV.
                // Preserve DFlash/DFlash-2 sync by capping donor-less prefix length so the remaining suffix
                // still contains a full SWA window (0 when full-context or prompt is too short).
                const size_t max_donorless_dflash_lcp =
                    (!has_dflash_draft_mem)
                        ? next_req->prompt.size()
                        : ((dflash_swa_keep > 0 && next_req->prompt.size() > dflash_swa_keep)
                               ? (next_req->prompt.size() - dflash_swa_keep)
                               : 0u);
                if (opts_.enable_prefix_cache && supports_partial_seq_rm_ && !best_from_branch) {
                    // 1. Search all slots (BOTH idle AND currently active/generating slots!)
                    for (size_t i = 0; i < slots_.size(); ++i) {
                        if (slots_[i].cached_tokens.empty()) continue;
                        size_t lcp = longest_common_prefix(slots_[i].cached_tokens, next_req->prompt);
                        if (lcp == next_req->prompt.size() && lcp > 0) --lcp;
                        lcp = vision_sched::snap_lcp_outside_sentinels(slots_[i].cached_tokens, lcp);
                        lcp = next_req->snap_prefix_to_segment_boundary(lcp);
                        if (has_dflash_draft_mem) {
                            bool matched_live_donor = false;
                            if (slots_[i].dspark_synced && !slots_[i].draft_cached_tokens.empty()) {
                                size_t d_lcp = std::min(lcp, slots_[i].draft_cached_tokens.size());
                                d_lcp = vision_sched::snap_lcp_outside_sentinels(slots_[i].cached_tokens, d_lcp);
                                d_lcp = next_req->snap_prefix_to_segment_boundary(d_lcp);
                                const bool swa_cov_ok =
                                    (dspark_swa_win_ == 0) ||
                                    (slots_[i].dspark_kv_min_pos == 0) ||
                                    (d_lcp >= slots_[i].dspark_kv_min_pos + static_cast<size_t>(dspark_swa_win_));
                                if (d_lcp > 0 && swa_cov_ok &&
                                    std::equal(next_req->prompt.begin(),
                                               next_req->prompt.begin() + static_cast<ptrdiff_t>(d_lcp),
                                               slots_[i].draft_cached_tokens.begin())) {
                                    lcp = d_lcp;
                                    matched_live_donor = true;
                                }
                            }
                            if (!matched_live_donor) {
                                if (max_donorless_dflash_lcp == 0) continue;
                                lcp = std::min(lcp, max_donorless_dflash_lcp);
                                lcp = vision_sched::snap_lcp_outside_sentinels(slots_[i].cached_tokens, lcp);
                                lcp = next_req->snap_prefix_to_segment_boundary(lcp);
                                if (lcp == 0) continue;
                            }
                        }
                        if (lcp > 0 && vision_sched::slot_pos_for_cut(slots_[i].cached_cell_next_pos, lcp) != next_req->pos_at_cell(lcp)) {
                            continue;
                        }
                        if (lcp > best_prefix || (lcp == best_prefix && lcp > 0 && !slots_[i].req && best_same_free_slot < 0)) {
                            best_prefix = lcp;
                            best_src_seq_id = slots_[i].seq_id;
                            best_same_free_slot = (!slots_[i].req) ? static_cast<int>(i) : -1;
                            best_src_slot_idx = static_cast<int>(i);
                            best_radix_idx = -1;
                            best_is_kvzip = false;
                            best_kvzip_has_vkv_cold = false;
                            best_kvzip_vkv_sid = 0;
                        }
                    }
                    // 2. Search virtual Radix Prefix Cache snapshots (clamp or skip when DFlash draft KV is active)
                    if (!has_dflash_draft_mem || max_donorless_dflash_lcp > 0) {
                        for (size_t r = 0; r < radix_entries_.size(); ++r) {
                            if (has_dflash_draft_mem && radix_entries_[r].is_kvzip_compressed &&
                                radix_entries_[r].tokens.size() > max_donorless_dflash_lcp) {
                                continue;
                            }
                            const size_t raw_lcp = longest_common_prefix(radix_entries_[r].tokens, next_req->prompt);
                            size_t lcp = raw_lcp;
                            if (lcp == next_req->prompt.size() && lcp > 0) --lcp;
                            if (has_dflash_draft_mem) {
                                lcp = std::min(lcp, max_donorless_dflash_lcp);
                            }
                            lcp = vision_sched::snap_lcp_outside_sentinels(radix_entries_[r].tokens, lcp);
                            lcp = next_req->snap_prefix_to_segment_boundary(lcp);
                            if (lcp == 0) continue;
                            if (lcp > 0 &&
                                vision_sched::slot_pos_for_cut(radix_entries_[r].cell_next_pos, lcp) != next_req->pos_at_cell(lcp)) {
                                continue;
                            }
                            if (radix_entries_[r].is_kvzip_compressed &&
                                (next_req->is_multimodal || (raw_lcp < 16 && raw_lcp < radix_entries_[r].tokens.size()))) {
                                continue;
                            }
                            const bool kvz_tie_or_ext =
                                radix_entries_[r].is_kvzip_compressed && lcp > 0 &&
                                (lcp == best_prefix ||
                                 (next_req->prompt.size() >= n_ctx_per_slot_ &&
                                  radix_entries_[r].physical_cells + (next_req->prompt.size() - lcp) + 4 < n_ctx_per_slot_));
                            if (lcp > best_prefix || kvz_tie_or_ext) {
                                best_prefix = lcp;
                                best_src_seq_id = radix_entries_[r].seq_id;
                                best_same_free_slot = -1;
                                best_src_slot_idx = -1;
                                best_radix_idx = static_cast<int>(r);
                                best_is_kvzip = radix_entries_[r].is_kvzip_compressed;
                                best_kvzip_phys_cells = best_is_kvzip
                                                            ? std::min(radix_entries_[r].physical_cells, lcp)
                                                            : 0;
                                best_kvzip_log_len = best_is_kvzip ? lcp : 0;
                                best_kvzip_has_vkv_cold = best_is_kvzip && radix_entries_[r].has_vkv_cold;
                                best_kvzip_vkv_sid = best_kvzip_has_vkv_cold ? radix_entries_[r].vkv_cold_seq_id : 0u;
                            }
                        }
                    }

                    // 3. Cold-start concurrent shared-prefix coalescing:
                    // If an active prefilling slot is currently computing a >=4 token shared prefix that isn't
                    // in KV memory yet, wait one prefill tick so we can zero-copy fork `llama_memory_seq_cp`!
                    bool wait_for_inflight_prefix = false;
                    for (size_t i = 0; i < slots_.size(); ++i) {
                        if (!slots_[i].req || slots_[i].prefill_done) continue;
                        size_t inflight_lcp = longest_common_prefix(slots_[i].req->prompt, next_req->prompt);
                        if (inflight_lcp == next_req->prompt.size() && inflight_lcp > 0) --inflight_lcp;
                        inflight_lcp = next_req->snap_prefix_to_segment_boundary(inflight_lcp);
                        if (inflight_lcp >= 4 &&
                            inflight_lcp > best_prefix + 2 &&
                            slots_[i].cached_tokens.size() < inflight_lcp) {
                            wait_for_inflight_prefix = true;
                            break;
                        }
                    }
                    if (wait_for_inflight_prefix) {
                        break;
                    }
                } else if (opts_.enable_prefix_cache) {
                    // Fallback for non-rollbackable recurrent architectures: match full-slot idle prefixes + in-RAM Hybrid Radix checkpoints
                    for (size_t i = 0; i < slots_.size(); ++i) {
                        if (slots_[i].req || slots_[i].cached_tokens.empty()) continue;
                        size_t lcp = longest_common_prefix(slots_[i].cached_tokens, next_req->prompt);
                        if (lcp == slots_[i].cached_tokens.size() && lcp < next_req->prompt.size() && lcp > best_prefix &&
                            vision_sched::slot_pos_for_cut(slots_[i].cached_cell_next_pos, lcp) == next_req->pos_at_cell(lcp)) {
                            if (has_dflash_draft_mem) {
                                const bool swa_cov_ok =
                                    (dspark_swa_win_ == 0) ||
                                    (slots_[i].dspark_kv_min_pos == 0) ||
                                    (lcp >= slots_[i].dspark_kv_min_pos + static_cast<size_t>(dspark_swa_win_));
                                const bool live_donor_ok =
                                    slots_[i].dspark_synced &&
                                    !slots_[i].draft_cached_tokens.empty() &&
                                    lcp <= slots_[i].draft_cached_tokens.size() &&
                                    swa_cov_ok &&
                                    std::equal(next_req->prompt.begin(),
                                               next_req->prompt.begin() + static_cast<ptrdiff_t>(lcp),
                                               slots_[i].draft_cached_tokens.begin());
                                if (!live_donor_ok && lcp > max_donorless_dflash_lcp) {
                                    continue;
                                }
                            }
                            best_prefix = lcp;
                            best_src_seq_id = slots_[i].seq_id;
                            best_same_free_slot = static_cast<int>(i);
                            best_src_slot_idx = static_cast<int>(i);
                        }
                    }
                    for (size_t r = 0; r < hybrid_radix_entries_.size(); ++r) {
                        const bool entry_has_dflash =
                            hybrid_radix_entries_[r].has_dflash_state &&
                            !hybrid_radix_entries_[r].dflash_blob.empty() &&
                            ((dspark_swa_win_ == 0) ||
                             (hybrid_radix_entries_[r].dflash_kv_min_pos == 0) ||
                             (hybrid_radix_entries_[r].tokens.size() >=
                              hybrid_radix_entries_[r].dflash_kv_min_pos + static_cast<size_t>(dspark_swa_win_)));
                        if (has_dflash_draft_mem && !entry_has_dflash &&
                            hybrid_radix_entries_[r].tokens.size() > max_donorless_dflash_lcp) {
                            continue;
                        }
                        size_t lcp = longest_common_prefix(hybrid_radix_entries_[r].tokens, next_req->prompt);
                        if (prof_decode) {
                            std::fprintf(stderr, "[prefix-ckpt] check hybrid[%zu]: entry_toks=%zu prompt_toks=%zu lcp=%zu has_df=%d\n",
                                         r, hybrid_radix_entries_[r].tokens.size(), next_req->prompt.size(), lcp,
                                         entry_has_dflash ? 1 : 0);
                        }
                        if (lcp == hybrid_radix_entries_[r].tokens.size() &&
                            lcp < next_req->prompt.size() &&
                            lcp > best_prefix &&
                            vision_sched::slot_pos_for_cut(hybrid_radix_entries_[r].cell_next_pos, lcp) == next_req->pos_at_cell(lcp)) {
                            best_prefix = lcp;
                            best_src_seq_id = -1;
                            best_same_free_slot = -1;
                            best_src_slot_idx = -1;
                            best_hybrid_radix_idx = static_cast<int>(r);
                        }
                    }
                }

                DiskKvEntryMeta disk_entry;
                size_t disk_lcp = 0;
                bool use_disk_cache = false;
                if (opts_.enable_prefix_cache && !kv_virtual_active_ && !next_req->is_multimodal && kv_disk_cache_) {
                    bool found_disk = kv_disk_cache_->find_best_match(
                        next_req->prompt, supports_partial_seq_rm_, 64, disk_entry, disk_lcp);
                    if (found_disk && supports_partial_seq_rm_) {
                        if (disk_lcp >= next_req->prompt.size() && disk_lcp > 0) {
                            disk_lcp = next_req->prompt.size() - 1;
                        }
                        const bool exact_entry_prefix =
                            (disk_lcp == disk_entry.tokens.size()) && (disk_lcp < next_req->prompt.size());
                        if (has_dflash_draft_mem && !exact_entry_prefix) {
                            disk_lcp = std::min(disk_lcp, max_donorless_dflash_lcp);
                            if (disk_lcp < 64) {
                                DiskKvEntryMeta exact_entry;
                                size_t exact_lcp = 0;
                                if (kv_disk_cache_->find_best_match(
                                        next_req->prompt, /*allow_partial=*/false, 64, exact_entry, exact_lcp) &&
                                    exact_lcp == exact_entry.tokens.size() && exact_lcp < next_req->prompt.size()) {
                                    disk_entry = std::move(exact_entry);
                                    disk_lcp = exact_lcp;
                                } else {
                                    found_disk = false;
                                }
                            }
                        }
                    }
                    if (found_disk &&
                        disk_lcp >= 64 &&
                        disk_lcp > best_prefix &&
                        (best_prefix == 0 || disk_lcp >= best_prefix + 64) &&
                        (supports_partial_seq_rm_ || disk_lcp < next_req->prompt.size()) &&
                        (!has_dflash_draft_mem || disk_lcp <= max_donorless_dflash_lcp ||
                         disk_lcp == disk_entry.tokens.size())) {
                        use_disk_cache = true;
                    }
                }

                // Choose destination free slot
                int target_slot_idx = (use_disk_cache || best_hybrid_radix_idx >= 0) ? -1 : best_same_free_slot;
                if (target_slot_idx < 0) {
                    size_t smallest_cached = std::numeric_limits<size_t>::max();
                    for (size_t i = 0; i < slots_.size(); ++i) {
                        if (slots_[i].req) continue;
                        if (slots_[i].cached_tokens.size() < smallest_cached) {
                            smallest_cached = slots_[i].cached_tokens.size();
                            target_slot_idx = static_cast<int>(i);
                        }
                    }
                }
                if (target_slot_idx < 0) break;

                auto req = pending_queue_.front();
                pending_queue_.pop_front();
                pending_count_atomic_.store(pending_queue_.size(), std::memory_order_relaxed);

                Slot& sl = slots_[static_cast<size_t>(target_slot_idx)];
                llama_sampler* smpl = nullptr;
                llama_sampler* filter_smpl = nullptr;
                if (!req->capture_logits_only) {
                    std::string smpl_err;
                    const llama_token sup_think_tid =
                        has_think_tid ? static_cast<llama_token>(think_tid) : LLAMA_TOKEN_NULL;
                    const llama_token sup_close_tid =
                        has_close_think_tid ? static_cast<llama_token>(close_think_tid) : LLAMA_TOKEN_NULL;
                    smpl = create_sampler_chain(
                        vocab_, req->params, smpl_err, sup_think_tid, &sl.suppress_think_open,
                        sup_close_tid, &sl.think_closed);
                    if (!smpl) {
                        req->error_msg = smpl_err;
                        fail_immediately.push_back(std::move(req));
                        continue;
                    }
                    if (req->params.temperature > 0.0f) {
                        filter_smpl = create_filter_only_chain(
                            vocab_, req->params, smpl_err, sup_think_tid, &sl.suppress_think_open,
                            sup_close_tid, &sl.think_closed);
                        if (!filter_smpl) {
                            llama_sampler_free(smpl);
                            req->error_msg = smpl_err;
                            fail_immediately.push_back(std::move(req));
                            continue;
                        }
                    }
                }

                size_t common = best_prefix;
                bool forked_across_seq = false;
                bool used_disk_cache = false;
                bool used_hybrid_radix = false;
                bool used_branch_blob = false;
                bool restored_dflash_from_cache = false;
                if (opts_.enable_prefix_cache && best_from_branch && best_src_seq_id < 0 && !matched_branch_blob.empty()) {
                    if (!sl.cached_tokens.empty()) {
                        snapshot_to_radix(sl.seq_id, sl.cached_tokens);
                    }
                    llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                    if (llama_state_seq_set_data(ctx_, matched_branch_blob.data(), matched_branch_blob.size(), sl.seq_id) > 0) {
                        llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(common), -1);
                        const llama_pos pmax = llama_memory_seq_pos_max(mem, sl.seq_id);
                        common = (pmax >= 0) ? static_cast<size_t>(pmax + 1) : 0;
                        sl.cached_tokens.assign(req->prompt.begin(), req->prompt.begin() + static_cast<ptrdiff_t>(common));
                        used_branch_blob = true;
                        forked_across_seq = true;
                    }
                }
                if (opts_.enable_prefix_cache && !used_branch_blob && use_disk_cache) {
                    if (!sl.cached_tokens.empty()) {
                        snapshot_to_radix(sl.seq_id, sl.cached_tokens);
                    }
                    // Spill evicted long-context session KV to active spill store before clearing.
                    if (kv_spill_store_ && sl.cached_tokens.size() >= 128) {
                        const size_t sz = llama_state_seq_get_size(ctx_, sl.seq_id);
                        if (sz > 0) {
                            std::vector<uint8_t> sblob(sz);
                            const size_t got = llama_state_seq_get_data(ctx_, sblob.data(), sz, sl.seq_id);
                            if (got > 0) {
                                sblob.resize(got);
                                if (kv_spill_store_->save_session(sl.cached_tokens, sblob, !supports_partial_seq_rm_)) {
                                    ++kv_spill_writes_;
                                    std::lock_guard<std::mutex> tl(telemetry_mutex_);
                                    live_telemetry_.kv_spill_writes = kv_spill_writes_;
                                    live_telemetry_.kv_spill_bytes = kv_spill_store_->total_bytes();
                                }
                            }
                        }
                    }
                    llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                    sl.cached_tokens.clear();

                    std::vector<uint32_t> loaded_toks;
                    std::vector<uint8_t> raw_payload;
                    std::vector<uint8_t> payload;
                    std::vector<uint8_t> ctx_blob;
                    std::vector<float> restored_h;
                    std::vector<uint8_t> restored_mtp_seq;
                    std::vector<uint8_t> restored_dflash_blob;
                    uint64_t restored_dflash_min_pos = 0;
                    bool has_phmt = false;
                    bool has_phdf = false;
                    bool can_use_phdf = false;
                    if (kv_disk_cache_->load_payload(disk_entry.filename, loaded_toks, raw_payload) &&
                        decode_disk_kv_with_dflash(raw_payload, payload, restored_dflash_min_pos, restored_dflash_blob, has_phdf) &&
                        decode_disk_kv_with_mtp(payload, ctx_blob, restored_h, restored_mtp_seq, has_phmt) &&
                        !ctx_blob.empty()) {
                        std::vector<uint8_t> raw_kvz;
                        uint32_t kvz_log = 0, kvz_phys = 0;
                        bool is_kvz_disk = false;
                        if (decode_kvzip_footer(ctx_blob, raw_kvz, kvz_log, kvz_phys, is_kvz_disk) && is_kvz_disk) {
                            if (has_dflash_draft_mem && loaded_toks.size() > max_donorless_dflash_lcp) {
                                ctx_blob.clear();
                            } else {
                                std::vector<uint8_t> inner_blob;
                                uint32_t vkv_sid = 0;
                                uint32_t vkv_cblks = 0;
                                bool has_vkv_footer = false;
                                if (decode_kvzip_vkv_footer(raw_kvz, inner_blob, vkv_sid, vkv_cblks, has_vkv_footer)) {
                                    ctx_blob = std::move(inner_blob);
                                    best_kvzip_has_vkv_cold = has_vkv_footer && (vkv_cblks > 0);
                                    best_kvzip_vkv_sid = best_kvzip_has_vkv_cold ? vkv_sid : 0u;
                                } else {
                                    ctx_blob = std::move(raw_kvz);
                                    best_kvzip_has_vkv_cold = false;
                                    best_kvzip_vkv_sid = 0u;
                                }
                                best_is_kvzip = true;
                                best_kvzip_phys_cells = std::min<size_t>(kvz_phys, disk_lcp);
                                best_kvzip_log_len = disk_lcp;
                            }
                        }
                        const bool phdf_swa_cov_ok =
                            (dspark_swa_win_ == 0) ||
                            (restored_dflash_min_pos == 0) ||
                            (disk_lcp >= static_cast<size_t>(restored_dflash_min_pos) +
                                             static_cast<size_t>(dspark_swa_win_));
                        can_use_phdf =
                            !is_kvz_disk && has_phdf && !restored_dflash_blob.empty() &&
                            (disk_lcp == loaded_toks.size()) &&
                            (disk_lcp < req->prompt.size()) &&
                            phdf_swa_cov_ok;
                        if (!ctx_blob.empty() && has_dflash_draft_mem && !can_use_phdf) {
                            if (supports_partial_seq_rm_) {
                                disk_lcp = std::min(disk_lcp, max_donorless_dflash_lcp);
                                if (disk_lcp < 64) {
                                    ctx_blob.clear();
                                }
                            } else if (disk_lcp > max_donorless_dflash_lcp) {
                                ctx_blob.clear();
                            }
                        }
                    }
                    if (!ctx_blob.empty() &&
                        llama_state_seq_set_data(ctx_, ctx_blob.data(), ctx_blob.size(), sl.seq_id) > 0) {
                        bool ok = true;
                        if (supports_partial_seq_rm_ && loaded_toks.size() > disk_lcp) {
                            ok = llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(disk_lcp), -1);
                        }
                        if (ok) {
                            // F5: reconcile common against actual seq_pos_max (handles KVzip-compressed blobs cleanly).
                            const llama_pos pmax_d = llama_memory_seq_pos_max(mem, sl.seq_id);
                            if (pmax_d >= 0) {
                                common = std::min(disk_lcp, static_cast<size_t>(pmax_d + 1));
                            } else {
                                common = disk_lcp;
                            }
                            sl.cached_tokens.assign(req->prompt.begin(),
                                                    req->prompt.begin() + static_cast<ptrdiff_t>(common));
                            used_disk_cache = true;
                            if (has_dflash_draft_mem && can_use_phdf && common == loaded_toks.size()) {
                                llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
                                if (llama_state_seq_set_data(draft_ctx_, restored_dflash_blob.data(),
                                                             restored_dflash_blob.size(), sl.seq_id) > 0) {
                                    sl.draft_cached_tokens.assign(req->prompt.begin(),
                                                                  req->prompt.begin() + static_cast<ptrdiff_t>(common));
                                    sl.dspark_kv_min_pos = static_cast<size_t>(restored_dflash_min_pos);
                                    sl.dspark_synced = true;
                                    restored_dflash_from_cache = true;
                                } else {
                                    llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
                                    sl.draft_cached_tokens.clear();
                                    sl.dspark_kv_min_pos = 0;
                                }
                            }
                            if (mtp_mem) {
                                llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                                if (has_phmt && !restored_mtp_seq.empty() &&
                                    restored_h.size() == mtp_n_embd_ &&
                                    llama_state_seq_set_data(mtp_ctx_, restored_mtp_seq.data(), restored_mtp_seq.size(), sl.seq_id) > 0) {
                                    if (supports_partial_seq_rm_ && loaded_toks.size() > disk_lcp) {
                                        llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(disk_lcp), -1);
                                    }
                                    sl.mtp_pending_h = std::move(restored_h);
                                    sl.mtp_pos = common;
                                    sl.mtp_kv_synced = true;
                                } else {
                                    sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                                    sl.mtp_pos = 0;
                                    sl.mtp_kv_synced = false;
                                }
                            }
                        } else {
                            llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                            sl.cached_tokens.clear();
                            common = 0;
                        }
                    } else {
                        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                        sl.cached_tokens.clear();
                        common = 0;
                    }
                }
                if (opts_.enable_prefix_cache && !req->is_multimodal && !used_disk_cache && kv_spill_store_ && common < 64 &&
                    (!has_dflash_draft_mem || max_donorless_dflash_lcp >= 64)) {
                    KvSpillStore::SpillMeta spm;
                    size_t sp_lcp = 0;
                    if (kv_spill_store_->find_best_match(req->prompt, std::max<size_t>(64, common + 32), spm, sp_lcp)) {
                        std::vector<uint32_t> stoks;
                        std::vector<uint8_t> sblob;
                        bool shybrid = false;
                        if (kv_spill_store_->load_session(spm.filename, stoks, sblob, shybrid) &&
                            !sblob.empty()) {
                            const size_t min_len = std::min(req->prompt.size(), stoks.size());
                            size_t actual_lcp = 0;
                            while (actual_lcp < min_len && req->prompt[actual_lcp] == stoks[actual_lcp]) {
                                ++actual_lcp;
                            }
                            if (actual_lcp == req->prompt.size() && actual_lcp > 0) {
                                --actual_lcp;
                            }
                            if (supports_partial_seq_rm_ && has_dflash_draft_mem) {
                                actual_lcp = std::min(actual_lcp, max_donorless_dflash_lcp);
                            }
                            const size_t min_needed = std::max<size_t>(64, common + 32);
                            const bool hybrid_match_ok = supports_partial_seq_rm_ || (actual_lcp == stoks.size());
                            const bool dflash_lcp_ok = !has_dflash_draft_mem || (actual_lcp <= max_donorless_dflash_lcp);
                            if (actual_lcp >= min_needed &&
                                hybrid_match_ok &&
                                dflash_lcp_ok &&
                                llama_state_seq_set_data(ctx_, sblob.data(), sblob.size(), sl.seq_id) > 0) {
                                bool ok = true;
                                if (supports_partial_seq_rm_ && stoks.size() > actual_lcp) {
                                    ok = llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(actual_lcp), -1);
                                }
                                if (ok) {
                                    common = actual_lcp;
                                    sl.cached_tokens.assign(req->prompt.begin(),
                                                            req->prompt.begin() + static_cast<ptrdiff_t>(common));
                                    used_disk_cache = true;
                                    ++kv_spill_reads_;
                                    std::lock_guard<std::mutex> tl(telemetry_mutex_);
                                    live_telemetry_.kv_spill_reads = kv_spill_reads_;
                                } else {
                                    llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                                    sl.cached_tokens.clear();
                                    common = 0;
                                }
                            }
                        }
                    }
                }
                if (opts_.enable_prefix_cache && !used_disk_cache && common > 0 && best_src_seq_id >= 0) {
                    const int32_t pos_cut = req->pos_at_cell(common);
                    if (best_src_seq_id == sl.seq_id) {
                        if (!llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(pos_cut), -1)) {
                            llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                            sl.cached_tokens.clear();
                            sl.cached_cell_next_pos.clear();
                            common = 0;
                            if (mtp_mem) {
                                llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                                sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                                sl.mtp_pos = 0;
                                sl.mtp_kv_synced = true;
                            }
                        } else {
                            sl.cached_tokens.resize(common);
                            if (!sl.cached_cell_next_pos.empty()) {
                                sl.cached_cell_next_pos.resize(std::min(sl.cached_cell_next_pos.size(), common));
                            }
                            if (mtp_mem) {
                                if (!sl.mtp_kv_synced || !llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(pos_cut), -1)) {
                                    sl.mtp_kv_synced = false;
                                } else {
                                    sl.mtp_pos = std::min(sl.mtp_pos, static_cast<size_t>(std::max<int32_t>(0, pos_cut)));
                                }
                            }
                        }
                    } else {
                        // Snapshot sl's previous unshared cache before replacing sl.seq_id
                        if (!sl.cached_tokens.empty()) {
                            snapshot_to_radix(sl.seq_id, sl.cached_tokens, sl.cached_cell_next_pos);
                        }
                        const std::vector<int32_t> donor_pos =
                            (best_src_slot_idx >= 0 && static_cast<size_t>(best_src_slot_idx) < slots_.size())
                                ? slots_[static_cast<size_t>(best_src_slot_idx)].cached_cell_next_pos
                                : ((best_radix_idx >= 0 && static_cast<size_t>(best_radix_idx) < radix_entries_.size())
                                       ? radix_entries_[static_cast<size_t>(best_radix_idx)].cell_next_pos
                                       : std::vector<int32_t>{});
                        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                        llama_memory_seq_cp(mem, best_src_seq_id, sl.seq_id, 0, static_cast<llama_pos>(pos_cut));
                        if (best_is_kvzip) {
                            // F5: KVzip entry keeps sparse interior positions with pos_max == common - 1.
                            const llama_pos pmax_kvz = llama_memory_seq_pos_max(mem, sl.seq_id);
                            if (pmax_kvz >= 0) {
                                common = static_cast<size_t>(pmax_kvz + 1);
                            }
                        }
                        sl.cached_tokens.assign(req->prompt.begin(),
                                                req->prompt.begin() + static_cast<ptrdiff_t>(common));
                        if (!donor_pos.empty() && donor_pos.size() >= common) {
                            sl.cached_cell_next_pos.assign(donor_pos.begin(),
                                                           donor_pos.begin() + static_cast<ptrdiff_t>(common));
                        } else {
                            sl.cached_cell_next_pos.clear();
                        }
                        forked_across_seq = true;
                        if (best_radix_idx >= 0 && static_cast<size_t>(best_radix_idx) < radix_entries_.size()) {
                            radix_entries_[static_cast<size_t>(best_radix_idx)].last_used_tick = ++radix_tick_;
                        }
                        if (draft_is_dflash_family_ && draft_mem) {
                            llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
                            const bool donor_swa_cov_ok =
                                (best_src_slot_idx >= 0 && static_cast<size_t>(best_src_slot_idx) < slots_.size()) &&
                                ((dspark_swa_win_ == 0) ||
                                 (slots_[static_cast<size_t>(best_src_slot_idx)].dspark_kv_min_pos == 0) ||
                                 (common >= slots_[static_cast<size_t>(best_src_slot_idx)].dspark_kv_min_pos +
                                                static_cast<size_t>(dspark_swa_win_)));
                            if (best_src_slot_idx >= 0 &&
                                static_cast<size_t>(best_src_slot_idx) < slots_.size() &&
                                slots_[static_cast<size_t>(best_src_slot_idx)].dspark_synced &&
                                slots_[static_cast<size_t>(best_src_slot_idx)].draft_cached_tokens.size() >= common &&
                                donor_swa_cov_ok &&
                                std::equal(req->prompt.begin(),
                                           req->prompt.begin() + static_cast<ptrdiff_t>(common),
                                           slots_[static_cast<size_t>(best_src_slot_idx)].draft_cached_tokens.begin())) {
                                llama_memory_seq_cp(draft_mem, best_src_seq_id, sl.seq_id, 0, static_cast<llama_pos>(pos_cut));
                                sl.draft_cached_tokens.assign(req->prompt.begin(),
                                                              req->prompt.begin() + static_cast<ptrdiff_t>(common));
                                sl.dspark_kv_min_pos = slots_[static_cast<size_t>(best_src_slot_idx)].dspark_kv_min_pos;
                                sl.dspark_synced = true;
                            } else {
                                sl.draft_cached_tokens.clear();
                                sl.dspark_kv_min_pos = 0;
                                sl.dspark_synced = (common == 0) ||
                                                   (dflash_swa_keep > 0 && req->prompt.size() >= common + dflash_swa_keep);
                            }
                        }
                        if (mtp_mem) {
                            llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                            if (best_src_slot_idx >= 0 &&
                                static_cast<size_t>(best_src_slot_idx) < slots_.size() &&
                                slots_[static_cast<size_t>(best_src_slot_idx)].mtp_kv_synced &&
                                slots_[static_cast<size_t>(best_src_slot_idx)].mtp_pending_h.size() == mtp_n_embd_) {
                                llama_memory_seq_cp(mtp_mem, best_src_seq_id, sl.seq_id, 0, static_cast<llama_pos>(pos_cut));
                                sl.mtp_pending_h = slots_[static_cast<size_t>(best_src_slot_idx)].mtp_pending_h;
                                sl.mtp_pos = static_cast<size_t>(std::max<int32_t>(0, pos_cut));
                                sl.mtp_kv_synced = true;
                            } else {
                                sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                                sl.mtp_pos = 0;
                                sl.mtp_kv_synced = false;
                            }
                        }
                    }
                } else if (opts_.enable_prefix_cache && !used_disk_cache && best_hybrid_radix_idx >= 0 &&
                           static_cast<size_t>(best_hybrid_radix_idx) < hybrid_radix_entries_.size()) {
                    // Bump LRU tick BEFORE snapshot_to_radix so this entry cannot self-evict,
                    // and track by entry_id instead of copying 1-4 MiB token vectors.
                    hybrid_radix_entries_[static_cast<size_t>(best_hybrid_radix_idx)].last_used_tick = ++radix_tick_;
                    const uint64_t target_entry_id =
                        hybrid_radix_entries_[static_cast<size_t>(best_hybrid_radix_idx)].entry_id;
                    if (!sl.cached_tokens.empty()) {
                        snapshot_to_radix(sl.seq_id, sl.cached_tokens, sl.cached_cell_next_pos);
                    }
                    llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                    sl.cached_tokens.clear();
                    sl.cached_cell_next_pos.clear();
                    int resolved_hybrid_idx = -1;
                    for (size_t hi = 0; hi < hybrid_radix_entries_.size(); ++hi) {
                        if (hybrid_radix_entries_[hi].entry_id == target_entry_id) {
                            resolved_hybrid_idx = static_cast<int>(hi);
                            break;
                        }
                    }
                    if (resolved_hybrid_idx >= 0) {
                    auto& hentry = hybrid_radix_entries_[static_cast<size_t>(resolved_hybrid_idx)];
                    if (!hentry.ctx_blob.empty() &&
                        llama_state_seq_set_data(ctx_, hentry.ctx_blob.data(), hentry.ctx_blob.size(), sl.seq_id) > 0) {
                        if (kv_virtual_active_ && hentry.vkv_snapshot && vkv_session_) {
                            (void)vkv_session_->restore_snapshot(hentry.vkv_snapshot, static_cast<uint32_t>(sl.seq_id));
                        }
                        common = hentry.tokens.size();
                        const int32_t h_pos_cut = vision_sched::slot_pos_for_cut(hentry.cell_next_pos, common);
                        sl.cached_tokens = hentry.tokens;
                        sl.cached_cell_next_pos = hentry.cell_next_pos;
                        hentry.last_used_tick = ++radix_tick_;
                        used_hybrid_radix = true;
                        if (has_dflash_draft_mem && hentry.has_dflash_state && !hentry.dflash_blob.empty()) {
                            llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
                            if (llama_state_seq_set_data(draft_ctx_, hentry.dflash_blob.data(),
                                                         hentry.dflash_blob.size(), sl.seq_id) > 0) {
                                sl.draft_cached_tokens = hentry.tokens;
                                sl.dspark_kv_min_pos = hentry.dflash_kv_min_pos;
                                sl.dspark_synced = true;
                                restored_dflash_from_cache = true;
                            } else {
                                sl.draft_cached_tokens.clear();
                                sl.dspark_kv_min_pos = 0;
                            }
                        }
                        if (mtp_mem) {
                            llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                            if (!hentry.mtp_blob.empty() &&
                                hentry.mtp_pending_h.size() == mtp_n_embd_ &&
                                llama_state_seq_set_data(mtp_ctx_, hentry.mtp_blob.data(), hentry.mtp_blob.size(), sl.seq_id) > 0) {
                                sl.mtp_pending_h = hentry.mtp_pending_h;
                                sl.mtp_pos = static_cast<size_t>(std::max<int32_t>(0, h_pos_cut));
                                sl.mtp_kv_synced = true;
                            } else {
                                sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                                sl.mtp_pos = 0;
                                sl.mtp_kv_synced = false;
                            }
                        }
                    } else {
                        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                        sl.cached_tokens.clear();
                        sl.cached_cell_next_pos.clear();
                        common = 0;
                        if (mtp_mem) {
                            llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                            sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                            sl.mtp_pos = 0;
                            sl.mtp_kv_synced = true;
                        }
                    }
                    } else {
                        common = 0;
                        if (mtp_mem) {
                            llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                            sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                            sl.mtp_pos = 0;
                            sl.mtp_kv_synced = true;
                        }
                    }
                } else if (!used_disk_cache) {
                    if (!sl.cached_tokens.empty()) {
                        snapshot_to_radix(sl.seq_id, sl.cached_tokens, sl.cached_cell_next_pos);
                    }
                    llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                    sl.cached_tokens.clear();
                    sl.cached_cell_next_pos.clear();
                    common = 0;
                    if (mtp_mem) {
                        llama_memory_seq_rm(mtp_mem, sl.seq_id, -1, -1);
                        sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                        sl.mtp_pos = 0;
                        sl.mtp_kv_synced = true;
                    }
                }

                sl.req = req;
                sl.sampler = smpl;
                sl.filter_sampler = filter_smpl;
                sl.spec_rng.seed(req->params.seed ^ 0x9E3779B97F4A7C15ULL);
                sl.prompt_cursor = common;
                sl.n_pos = static_cast<size_t>(std::max<int32_t>(0, req->pos_at_cell(common)));
                sl.using_kvzip_prefix = best_is_kvzip && !used_hybrid_radix;
                sl.kvzip_prefix_physical_cells = sl.using_kvzip_prefix ? best_kvzip_phys_cells : 0;
                sl.kvzip_prefix_logical_len = sl.using_kvzip_prefix ? best_kvzip_log_len : 0;
                sl.pending_vkv_cold_recall = sl.using_kvzip_prefix && best_kvzip_has_vkv_cold &&
                                             (nvme_kv_store_ != nullptr) && !kv_virtual_is_qsa_;
                sl.vkv_cold_seq_id = sl.pending_vkv_cold_recall ? best_kvzip_vkv_sid : 0u;
                sl.bound_branch_id = req->params.kv_branch_id;
                sl.kv_branch_hit = best_from_branch && common > 0;
                sl.extra_token_allowance = 0;
                sl.one_shot_banned_token = -1;
                sl.next_token_is_silent = false;
                sl.has_next_soft_embd = false;
                sl.next_soft_embd.clear();
                sl.soft_low_entropy_streak = 0;
                sl.soft_saw_branching = false;
                sl.soft_thinking_converged = false;
                sl.soft_diverged_pos = SIZE_MAX;
                sl.soft_entropy_accum = 0.0;
                sl.soft_steps = 0;
                const bool lc_already_closed =
                    req->params.live_control && req->params.live_control->think_closed.load(std::memory_order_acquire);
                if (req->params.live_control) {
                    req->params.live_control->active.store(true, std::memory_order_release);
                    req->params.live_control->in_think.store(!lc_already_closed && req->params.prompt_opens_think, std::memory_order_release);
                    if (!lc_already_closed) {
                        req->params.live_control->think_closed.store(false, std::memory_order_release);
                    }
                }
                sl.pending_modular_compose =
                    opts_.enable_prefix_cache && opts_.enable_modular_kv && supports_partial_seq_rm_ &&
                    !req->is_multimodal &&
                    modular_kv_store_ != nullptr && mod_scratch_seq_id_ >= 0 && mod_stage_seq_id_ >= 0 &&
                    (!has_dflash_draft_mem || max_donorless_dflash_lcp >= common + 48) &&
                    !req->capture_logits_only &&
                    req->prompt.size() >= common + 48;
                if (draft_is_dflash_family_ && draft_mem) {
                    if (forked_across_seq || restored_dflash_from_cache) {
                        // Cross-slot fork or PHDF/HybridRadix restore already synchronized draft_mem and draft_cached_tokens.
                    } else {
                        constexpr size_t kDFlashPreThinkSwaPad = 8u;
                        const size_t swa_keep = (dspark_swa_win_ > 0) ? (static_cast<size_t>(dspark_swa_win_) + kDFlashPreThinkSwaPad) : 0u;
                        const bool swa_cov_ok = (dspark_swa_win_ == 0) || (sl.dspark_kv_min_pos == 0) ||
                                                (common >= sl.dspark_kv_min_pos + static_cast<size_t>(dspark_swa_win_));
                        if (!used_disk_cache && !used_hybrid_radix && !used_branch_blob &&
                            common > 0 && common <= sl.draft_cached_tokens.size() && swa_cov_ok &&
                            std::equal(req->prompt.begin(), req->prompt.begin() + static_cast<ptrdiff_t>(common),
                                       sl.draft_cached_tokens.begin())) {
                            llama_memory_seq_rm(draft_mem, sl.seq_id, static_cast<llama_pos>(common), -1);
                            sl.draft_cached_tokens.resize(common);
                            sl.dspark_synced = true;
                        } else {
                            llama_memory_seq_rm(draft_mem, sl.seq_id, -1, -1);
                            sl.draft_cached_tokens.clear();
                            sl.dspark_kv_min_pos = 0;
                            // Full-context DFlash requires positions [0..common) to be present; SWA-bounded
                            // DSpark can rebuild a full window from the remaining suffix if long enough.
                            sl.dspark_synced = (common == 0) ||
                                               (swa_keep > 0 && req->prompt.size() >= common + swa_keep);
                        }
                    }
                }
                sl.prefill_done = false;
                sl.has_next_token = false;
                sl.next_token = 0;
                sl.generated_count = 0;
                sl.decoded_count = 0;
                sl.t_after_prefill = std::chrono::steady_clock::time_point{};
                sl.last_emitted_tok = 0;
                sl.stop_triggered = false;
                uint32_t req_wanted_draft = effective_wanted_draft(*req);
                sl.adaptive_draft_cap = (effective_gpu_layers_ > 0)
                                            ? req_wanted_draft
                                            : std::min<uint32_t>(req_wanted_draft, 4u);
                sl.pending.clear();
                sl.emitted_text.clear();
                sl.raw_generated.clear();
                sl.forced_tokens.clear();
        sl.forced_is_silent.clear();
        sl.forced_is_interjection.clear();
        sl.next_token_is_silent = false;
        sl.has_next_soft_embd = false;
        sl.next_soft_embd.clear();

                // Initialize Thinking Budget state
                sl.saw_think_open = req->params.prompt_opens_think;
                sl.in_think = !lc_already_closed && req->params.prompt_opens_think;
                sl.think_closed = lc_already_closed;
                sl.budget_wrapup_injected = false;
                sl.suppress_think_open = (req->params.reasoning_budget_tokens == 0);
                sl.penalties_reset_after_think = false;
                sl.prev_was_harmony_ctrl =
                    is_harmony_chat_template(chat_template_) &&
                    !req->prompt.empty() &&
                    is_harmony_control_piece(token_to_piece_str(vocab_, static_cast<llama_token>(req->prompt.back())));
                sl.think_open_end_offset = 0;
                sl.thinking_tokens = 0;
                sl.wrapup_tokens_pretokenized.clear();
                if (req->params.reasoning_budget_tokens >= 0 ||
                    req->params.enable_answer_room ||
                    req->params.answer_room_tokens > 0) {
                    const auto& chat_prof = get_model_chat_profile(metadata_.architecture);
                    const bool harmony_tmpl = is_harmony_chat_template(chat_template_);
                    const std::string close_think_tag(harmony_tmpl ? std::string_view("<|end|>") : chat_prof.close_think_tag());
                    const std::string close_think_suffix(harmony_tmpl ? std::string_view("<|start|>assistant<|channel|>final<|message|>") : chat_prof.post_think_close_suffix());
                    if (!req->params.reasoning_budget_message.empty()) {
                        sl.wrapup_tokens_pretokenized = tokenize(
                            "\n" + req->params.reasoning_budget_message + "\n" + close_think_tag + close_think_suffix,
                            /*add_bos=*/false);
                    } else if (req->params.reasoning_budget_tokens == 0) {
                        sl.wrapup_tokens_pretokenized = tokenize("\n" + close_think_tag + close_think_suffix, /*add_bos=*/false);
                    } else {
                        const size_t rem_ctx = (n_ctx_per_slot_ > req->prompt.size() + 2)
                                                   ? (n_ctx_per_slot_ - req->prompt.size() - 2)
                                                   : 0;
                        const size_t eff_budget = std::min<size_t>(req->params.max_tokens, rem_ctx);
                        std::vector<uint32_t> cand = tokenize(
                            "\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n" + close_think_tag + close_think_suffix,
                            /*add_bos=*/false);
                        if (cand.size() * 4 <= eff_budget) {
                            sl.wrapup_tokens_pretokenized = std::move(cand);
                        } else {
                            sl.wrapup_tokens_pretokenized = tokenize("\n" + close_think_tag + close_think_suffix, /*add_bos=*/false);
                        }
                    }

                    // If prompt already opened `<think>` and budget is 0, queue immediate wrap-up right after prefill!
                    if (req->params.prompt_opens_think && req->params.reasoning_budget_tokens == 0) {
                        sl.budget_wrapup_injected = true;
                        sl.suppress_think_open = true;
                        sl.in_think = false;
                        sl.think_closed = true;
                        if (req->params.live_control) {
                            req->params.live_control->in_think.store(false, std::memory_order_release);
                            req->params.live_control->think_closed.store(true, std::memory_order_release);
                        }
                        req->result.stats.thinking_budget_forced_close = true;
                        for (uint32_t wt : sl.wrapup_tokens_pretokenized) {
                            sl.forced_tokens.push_back(static_cast<int32_t>(wt));
                            sl.forced_is_silent.push_back(0);
                            sl.forced_is_interjection.push_back(0);
                        }
                    }
                }

                sl.max_stop_len = 0;
                sl.mtp_step0_cached = false;
                sl.mtp_prop0_ready = false;
                sl.ngram_consec_rejects = 0;
                sl.ngram_hit_streak = 0;
                sl.last_draft_was_pure_ngram = false;
                sl.spec_ema_ms_per_tok = 0.0;
                sl.spec_ema_step_ms = 0.0;
                sl.spec_ema_toks = 0.0;
                sl.nospec_ema_ms_per_tok = 0.0;
                sl.spec_acc_ema = 0.75;
                sl.spec_steps_in_window = 0;
                sl.spec_baseline_probes_left = 0;
                sl.spec_pause_remaining = 0;
                sl.spec_pause_length = 12;
                sl.dflash_depth_acc_ema = {
                    0.72, 0.68, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54,
                    0.52, 0.50, 0.48, 0.46, 0.44, 0.42, 0.40, 0.38
                };
                sl.dflash_draft_ms_ema = 0.0;
                sl.dflash_t0_ms_ema = 0.0;
                sl.dflash_c_rel_ema = 0.0;
                sl.dflash_tree_pred_ema = 0.0;
                sl.dflash_tree_acc_ema = 0.0;
                sl.dflash_tree_head_pred_ema = 0.0;
                sl.dflash_tree_head_acc_ema = 0.0;
                sl.dflash_tree_tail_pred_ema = 0.0;
                sl.dflash_tree_tail_acc_ema = 0.0;
                sl.dflash_tree_steps = 0;
                sl.dflash_b4_last_step = 0;
                sl.dflash_b8_last_step = 0;
                sl.dflash_tau = 0.0;
                sl.dflash_opt_depth = 0;
                sl.dflash_last_all_accepted = 0;
                sl.dflash_obs_low_m = 0.0;
                sl.dflash_obs_low_ms = 0.0;
                sl.dflash_obs_high_m = 0.0;
                sl.dflash_obs_high_ms = 0.0;
                sl.dflash_last_propose_ms = 0.0;
                sl.dflash_cal_steps = 0;
                sl.mtp_deferred_start_pos = 0;
                sl.mtp_deferred_toks.clear();
                sl.mtp_deferred_h.clear();
                sl.prof_steps = 0;
                sl.prof_tokens_submitted = 0;
                sl.prof_tokens_committed = 0;
                sl.prof_drafted = 0;
                sl.prof_accepted = 0;
                sl.prof_propose_ms = 0.0;
                sl.prof_target_submit_ms = 0.0;
                sl.prof_target_gpu_wait_ms = 0.0;
                sl.prof_verify_cpu_ms = 0.0;
                sl.prof_mtp_catchup_ms = 0.0;
                sl.prof_in_verify_step = false;
                for (const auto& s : req->params.stop_sequences) {
                    if (s.size() > sl.max_stop_len) sl.max_stop_len = s.size();
                }
                sl.t_start = std::chrono::steady_clock::now();
                req->result.stats.cached_prompt_tokens = common;
                req->result.stats.disk_kv_cache_hit = used_disk_cache;
                req->result.stats.radix_cache_hit =
                    !used_disk_cache && (forked_across_seq || used_hybrid_radix || (common > 0 && best_radix_idx >= 0));

        if (!is_quiet_log() && req->prompt.size() >= 64 &&
            !(req->capture_logits_only && (req->prompt.size() - common) < 64)) {
                    const size_t to_prefill = (req->prompt.size() > common) ? (req->prompt.size() - common) : 0;
                    std::ostringstream oss;
                    oss << "[phollama] req: prompt=" << req->prompt.size()
                        << " tok (cached=" << common
                        << (used_disk_cache ? " (disk)" : "")
                        << "), to_prefill=" << to_prefill << " tok\n";
                    if (is_log_capture_enabled()) {
                        push_engine_log(oss.str());
                    } else {
                        std::cerr << oss.str() << std::flush;
                    }
                }
                {
                    std::lock_guard<std::mutex> tl(telemetry_mutex_);
                    size_t sidx = static_cast<size_t>(sl.seq_id);
                    if (sidx < live_telemetry_.slots.size()) {
                        auto& st = live_telemetry_.slots[sidx];
                        st.seq_id = sl.seq_id;
                        st.phase = SlotPhase::Prefill;
                        st.prompt_tokens = req->prompt.size();
                        st.cached_prompt_tokens = common;
                        st.prefill_done_tokens = common;
                        st.n_pos = sl.n_pos;
                        st.n_ctx_slot = n_ctx_per_slot_;
                        st.generated_tokens = 0;
                        st.decoded_tokens = 0;
                        st.max_tokens = req->params.max_tokens;
                        st.thinking_tokens = 0;
                        st.disk_kv_hit = used_disk_cache;
                        st.radix_hit = req->result.stats.radix_cache_hit;
                        st.prefill_ms = 0.0;
                        st.decode_ms = 0.0;
                        st.current_tok_per_sec = 0.0;
                        st.drafted_tokens = 0;
                        st.accepted_draft_tokens = 0;
                    }
                    if (sidx < slot_t_start_.size()) slot_t_start_[sidx] = sl.t_start;
                    if (sidx < slot_t_after_prefill_.size()) slot_t_after_prefill_[sidx] = std::chrono::steady_clock::time_point{};
                }
            }
        }

        for (auto& req : fail_immediately) {
            {
                std::lock_guard<std::mutex> rl(req->mtx);
                req->done = true;
            }
            req->cv.notify_all();
        }

        if (!batch) {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            for (auto& sl : slots_) {
                if (sl.req) finish_slot(sl, "llama_batch_ext_init failed");
            }
            continue;
        }

        {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            for (auto& sl : slots_) {
                if (sl.req && is_req_cancelled(sl.req)) {
                    finish_slot(sl, "Client disconnected");
                }
            }
        }

        // F8: CacheBlend-style modular KV composition for freshly assigned slots
        for (auto& csl : slots_) {
            if (csl.req && csl.pending_modular_compose) {
                csl.pending_modular_compose = false;
                if (!is_req_cancelled(csl.req) && !abort_requested_.load(std::memory_order_acquire)) {
                    compose_modular_for_slot(csl);
                }
            }
        }

        // Phase 3: Automatic cold KV recall on follow-up turns over KVzip-compressed sequences.
        for (auto& csl : slots_) {
            if (csl.req && csl.pending_vkv_cold_recall) {
                csl.pending_vkv_cold_recall = false;
                if (nvme_kv_store_ && !kv_virtual_is_qsa_ &&
                    !is_req_cancelled(csl.req) && !abort_requested_.load(std::memory_order_acquire) &&
                    csl.prompt_cursor < csl.req->prompt.size() && batch != nullptr &&
                    n_layer_ > 0 && n_head_ > 0) {
                    const size_t comp_sz = llama_state_seq_get_size(ctx_, csl.seq_id);
                    if (comp_sz > 0) {
                        std::vector<uint8_t> comp_blob(comp_sz);
                        if (llama_state_seq_get_data(ctx_, comp_blob.data(), comp_sz, csl.seq_id) == comp_sz) {
                            const size_t suffix_len = csl.req->prompt.size() - csl.prompt_cursor;
                            const size_t n_q_toks = std::min<size_t>(suffix_len, std::min<size_t>(64u, n_batch_));
                            const size_t q_start_idx = csl.req->prompt.size() - n_q_toks;
                            std::vector<uint32_t> wanted_layers;
                            if (n_layer_ <= 4) {
                                for (int32_t il = 0; il < n_layer_; ++il) {
                                    wanted_layers.push_back(static_cast<uint32_t>(il));
                                }
                            } else {
                                const uint32_t cands[4] = {
                                    static_cast<uint32_t>(n_layer_ / 4),
                                    static_cast<uint32_t>(n_layer_ / 2),
                                    static_cast<uint32_t>((3 * n_layer_) / 4),
                                    static_cast<uint32_t>(std::min<int32_t>(n_layer_ - 1, (7 * n_layer_) / 8)),
                                };
                                for (uint32_t c : cands) {
                                    if (wanted_layers.empty() || wanted_layers.back() != c) {
                                        wanted_layers.push_back(c);
                                    }
                                }
                            }

                            struct ScopedQCapture {
                                PrefillEvalProgressContext* ctx = nullptr;
                                explicit ScopedQCapture(PrefillEvalProgressContext* c,
                                                        const std::vector<uint32_t>& wl)
                                    : ctx(c) {
                                    ctx->captured_q_by_layer.clear();
                                    ctx->capture_q_wanted_layers = wl;
                                    ctx->capture_q = true;
                                }
                                ~ScopedQCapture() {
                                    ctx->capture_q = false;
                                    ctx->capture_q_wanted_layers.clear();
                                    ctx->captured_q_by_layer.clear();
                                }
                            } q_guard(&prefill_eval_ctx_, wanted_layers);

                            llama_batch_ext_clear(batch);
                            bool b_ok = (n_q_toks > 0);
                            for (size_t j = 0; b_ok && j < n_q_toks; ++j) {
                                const int32_t bi = llama_batch_ext_add_token(
                                    batch, csl.seq_id,
                                    static_cast<llama_token>(csl.req->prompt[q_start_idx + j]));
                                if (bi < 0) { b_ok = false; break; }
                                const llama_pos pv = static_cast<llama_pos>(
                                    csl.req->pos_at_cell(q_start_idx + j));
                                llama_pos pa[4] = {pv, pv, pv, 0};
                                llama_batch_ext_set_pos(batch, bi, pa);
                                llama_batch_ext_set_output_logits(batch, bi, (j + 1 == n_q_toks));
                            }

                            bool recalled_merged = false;
                            if (b_ok && llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch) == 0) {
                                llama_synchronize(ctx_);
                                const auto& vcfg = nvme_kv_store_->config();
                                const uint32_t dk = vcfg.head_dim_k;
                                const uint32_t g_kv = vcfg.n_head_kv;
                                if (dk > 0 && g_kv > 0 &&
                                    static_cast<uint32_t>(n_head_) >= g_kv &&
                                    (static_cast<uint32_t>(n_head_) % g_kv) == 0) {
                                    const uint32_t gqa = static_cast<uint32_t>(n_head_) / g_kv;
                                    const size_t use_toks = std::min<size_t>(n_q_toks, 16u);
                                    const size_t t0 = n_q_toks - use_toks;
                                    const size_t expected = n_q_toks * static_cast<size_t>(n_head_) * dk;

                                    std::vector<VkvQueryGroup> q_groups;
                                    for (const auto& kvp : prefill_eval_ctx_.captured_q_by_layer) {
                                        const uint32_t il = kvp.first;
                                        const auto& q_buf = kvp.second;
                                        if (q_buf.size() != expected) continue;
                                        for (uint32_t hkv = 0; hkv < g_kv; ++hkv) {
                                            VkvQueryGroup qg;
                                            qg.layer = il;
                                            qg.kv_group = hkv;
                                            qg.n_q = static_cast<uint32_t>(use_toks * gqa);
                                            qg.q_vecs.reserve(static_cast<size_t>(qg.n_q) * dk);
                                            for (size_t t = t0; t < n_q_toks; ++t) {
                                                for (uint32_t gi = 0; gi < gqa; ++gi) {
                                                    const uint32_t hq = hkv * gqa + gi;
                                                    const float* src = q_buf.data() +
                                                                       (t * static_cast<size_t>(n_head_) + hq) * dk;
                                                    qg.q_vecs.insert(qg.q_vecs.end(), src, src + dk);
                                                }
                                            }
                                            q_groups.push_back(std::move(qg));
                                        }
                                    }

                                    const size_t used_budget = csl.kvzip_prefix_physical_cells + suffix_len + 32u;
                                    const uint32_t max_rec = (n_ctx_per_slot_ > used_budget)
                                                                 ? static_cast<uint32_t>(
                                                                       std::min<size_t>(256u, n_ctx_per_slot_ - used_budget))
                                                                 : 0u;
                                    if (!q_groups.empty() && max_rec > 0) {
                                        std::vector<uint8_t> merged_blob;
                                        KvzipRecallStats rstats{};
                                        if (recall_cold_kv_blocks_for_query(
                                                comp_blob, *nvme_kv_store_, csl.vkv_cold_seq_id,
                                                q_groups, 8u, 16u, max_rec, merged_blob, &rstats) &&
                                            rstats.recalled_cells > 0 && !merged_blob.empty()) {
                                            llama_memory_seq_rm(mem, csl.seq_id, -1, -1);
                                            if (llama_state_seq_set_data(ctx_, merged_blob.data(),
                                                                         merged_blob.size(), csl.seq_id) > 0) {
                                                recalled_merged = true;
                                                csl.kvzip_prefix_physical_cells += rstats.recalled_cells;
                                                ++vkv_recall_events_;
                                                vkv_recall_blocks_ += rstats.recalled_cells;
                                                vkv_recall_us_ += rstats.elapsed_us;
                                                if (!is_quiet_log()) {
                                                    std::fprintf(stderr,
                                                                 "[phollama] vkv-recall: seq=%d recalled=%u cells from %u cold blocks in %.2f ms\n",
                                                                 csl.seq_id, rstats.recalled_cells, rstats.candidate_blocks,
                                                                 static_cast<double>(rstats.elapsed_us) / 1000.0);
                                                    std::fflush(stderr);
                                                }
                                            } else {
                                                llama_state_seq_set_data(ctx_, comp_blob.data(),
                                                                         comp_blob.size(), csl.seq_id);
                                                recalled_merged = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if (!recalled_merged) {
                                llama_memory_seq_rm(mem, csl.seq_id,
                                                    static_cast<llama_pos>(csl.prompt_cursor), -1);
                            }
                        }
                    }
                }
            }
        }

        // F6/F4: apply any pending in-turn KV rewind or live interjection before step planning.
        for (auto& sl : slots_) {
            if (sl.req && sl.prefill_done) {
                apply_pending_rewind(sl);
                drain_live_interjections(sl);
            }
        }

        enum class StepKind {
            PrefillChunk,
            PrefillMediaEmbd,
            DecodeVerify,
            ForcedWrapup,
            SoftThinkingDecode,
        };

        struct SlotBatchPlan {
            size_t slot_idx = 0;
            StepKind kind = StepKind::DecodeVerify;
            size_t step_start_pos = 0;
            size_t media_seg_idx = 0;
            size_t media_seg_offset = 0;
            bool media_non_causal = false;
            std::vector<uint32_t> submitted_tokens;
            std::vector<uint8_t> submitted_is_silent;
            std::vector<uint8_t> submitted_is_interjection;
            std::vector<int32_t> submitted_batch_indices;
            std::vector<int32_t> output_batch_indices;
            std::vector<DraftProposal> drafts;
            bool completes_prefill = false;
            bool snapshot_hybrid_at_chunk_end = false;
            bool spec_enabled_for_step = false;
            bool spec_paused_for_step = false;
            bool is_tree_verify = false;
            std::array<int32_t, 16> tree_parents = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
            std::chrono::steady_clock::time_point step_t0{};
        };

        std::vector<SlotBatchPlan> plans;
        llama_batch_ext_clear(batch);
        size_t batch_count = 0;

        // F9: if any active slot has a queued continuous concept embedding, execute an embd-only
        // batch (llama_batch_allocr forbids mixing token IDs and raw embeddings on standard models).
        bool ran_soft_batch = false;
        bool ran_media_batch = false;
        bool batch_non_causal = false;
        for (size_t i = 0; i < slots_.size() && batch_count < n_batch_; ++i) {
            Slot& sl = slots_[i];
            if (!sl.req || !sl.prefill_done || !sl.has_next_soft_embd || !sl.forced_tokens.empty()) continue;
            llama_embd embd_in{};
            embd_in.data = sl.next_soft_embd.data();
            embd_in.n_rows = 1;
            embd_in.n_embd = static_cast<size_t>(n_embd_inp_);
            const int32_t bidx = llama_batch_ext_add_embd(batch, sl.seq_id, embd_in);
            if (bidx < 0) break;
            llama_pos p = static_cast<llama_pos>(sl.n_pos);
            llama_pos pos_arr[4] = {p, p, p, 0};
            llama_batch_ext_set_pos(batch, bidx, pos_arr);
            llama_batch_ext_set_output_logits(batch, bidx, true);
            SlotBatchPlan plan;
            plan.slot_idx = i;
            plan.kind = StepKind::SoftThinkingDecode;
            plan.step_start_pos = sl.n_pos;
            plan.submitted_tokens.push_back(static_cast<uint32_t>(sl.next_token));
            plan.submitted_batch_indices.push_back(bidx);
            plan.output_batch_indices.push_back(bidx);
            plans.push_back(std::move(plan));
            ++batch_count;
            ran_soft_batch = true;
        }

        // Multimodal media embedding prefill batch (embd-only batch, runs inside the main scheduler).
        for (size_t i = 0; !ran_soft_batch && i < slots_.size() && batch_count < n_batch_; ++i) {
            Slot& sl = slots_[i];
            if (!sl.req || sl.prefill_done || !sl.req->is_multimodal) continue;
            size_t seg_idx = sl.req->mm_segments.size();
            for (size_t si = 0; si < sl.req->mm_segments.size(); ++si) {
                const auto& s = sl.req->mm_segments[si];
                if (sl.prompt_cursor >= s.cell_start && sl.prompt_cursor < s.cell_start + s.cell_count) {
                    seg_idx = si;
                    break;
                }
            }
            if (seg_idx >= sl.req->mm_segments.size()) continue;
            const auto& seg = sl.req->mm_segments[seg_idx];
            if (!seg.is_media) continue;

            const size_t seg_off = sl.prompt_cursor - seg.cell_start;
            const size_t rem = seg.cell_count - seg_off;
            if (rem == 0) continue;
            if (ran_media_batch && (batch_non_causal != seg.use_non_causal)) continue;
            if (seg.use_non_causal && seg.cell_count <= n_batch_ && batch_count > 0) continue;
            const size_t take = std::min(rem, n_batch_ - batch_count);
            if (take == 0) continue;

            SlotBatchPlan plan;
            plan.slot_idx = i;
            plan.kind = StepKind::PrefillMediaEmbd;
            plan.step_start_pos = static_cast<size_t>(std::max<int32_t>(0, seg.pos4[seg_off][0]));
            plan.media_seg_idx = seg_idx;
            plan.media_seg_offset = seg_off;
            plan.media_non_causal = seg.use_non_causal;
            plan.submitted_tokens.reserve(take);
            plan.submitted_batch_indices.reserve(take);

            bool add_ok = true;
            for (size_t j = 0; j < take; ++j) {
                const size_t row_idx = seg_off + j;
                const float* row_ptr = seg.embd.data() + row_idx * static_cast<size_t>(n_embd_inp_);
                const int32_t bidx = llama_batch_ext_add_embd(
                    batch, sl.seq_id, llama_embd{row_ptr, 1, static_cast<size_t>(n_embd_inp_)});
                if (bidx < 0) {
                    add_ok = false;
                    break;
                }
                const llama_pos pos_arr[4] = {
                    seg.pos4[row_idx][0], seg.pos4[row_idx][1], seg.pos4[row_idx][2], seg.pos4[row_idx][3]};
                llama_batch_ext_set_pos(batch, bidx, pos_arr);
                const size_t p_idx = sl.prompt_cursor + j;
                const bool is_last = (p_idx + 1 == sl.req->prompt.size());
                const bool emit_logits = is_last && sl.forced_tokens.empty();
                llama_batch_ext_set_output_logits(batch, bidx, emit_logits);
                plan.submitted_tokens.push_back(sl.req->prompt[p_idx]);
                plan.submitted_batch_indices.push_back(bidx);
                if (is_last) {
                    plan.completes_prefill = true;
                    if (emit_logits) {
                        plan.output_batch_indices.push_back(bidx);
                    }
                }
                ++batch_count;
            }
            if (add_ok && !plan.submitted_tokens.empty()) {
                ran_media_batch = true;
                batch_non_causal = seg.use_non_causal;
                plans.push_back(std::move(plan));
                if (seg.use_non_causal) break;
            }
        }

        // 1. Add decode / forced-wrapup / speculative-verify tokens for slots currently generating
        for (size_t i = 0; !ran_soft_batch && !ran_media_batch && i < slots_.size() && batch_count < n_batch_; ++i) {
            Slot& sl = slots_[i];
            if (!sl.req || !sl.prefill_done || !sl.has_next_token) continue;

            // 1A. Forced Thinking Budget wrap-up / F4 interjection / F6 silent hint injection
            if (!sl.forced_tokens.empty() || sl.next_token_is_silent) {
                size_t needed = 1 + sl.forced_tokens.size();
                if (batch_count + needed > n_batch_) {
                    if (batch_count > 0) continue; // Process in next batch when full n_batch_ is free
                }
                SlotBatchPlan plan;
                plan.slot_idx = i;
                plan.kind = StepKind::ForcedWrapup;

                std::vector<int32_t> seq_toks;
                seq_toks.reserve(needed);
                plan.submitted_is_silent.reserve(needed);
                plan.submitted_is_interjection.reserve(needed);
                seq_toks.push_back(sl.next_token);
                plan.submitted_is_silent.push_back(sl.next_token_is_silent ? 1 : 0);
                plan.submitted_is_interjection.push_back(0);
                sl.next_token_is_silent = false;
                while (!sl.forced_tokens.empty() && batch_count + seq_toks.size() < n_batch_) {
                    seq_toks.push_back(sl.forced_tokens.front());
                    sl.forced_tokens.pop_front();
                    uint8_t is_sil = 0;
                    if (!sl.forced_is_silent.empty()) { is_sil = sl.forced_is_silent.front(); sl.forced_is_silent.pop_front(); }
                    uint8_t is_int = 0;
                    if (!sl.forced_is_interjection.empty()) { is_int = sl.forced_is_interjection.front(); sl.forced_is_interjection.pop_front(); }
                    plan.submitted_is_silent.push_back(is_sil);
                    plan.submitted_is_interjection.push_back(is_int);
                }

                bool add_ok = true;
                for (size_t k = 0; k < seq_toks.size(); ++k) {
                    int32_t bidx = llama_batch_ext_add_token(batch, sl.seq_id, seq_toks[k]);
                    if (bidx < 0) {
                        add_ok = false;
                        break;
                    }
                    llama_pos p = static_cast<llama_pos>(sl.n_pos + k);
                    llama_pos pos_arr[4] = {p, p, p, 0};
                    llama_batch_ext_set_pos(batch, bidx, pos_arr);
                    bool want_logits = sl.forced_tokens.empty() && (k + 1 == seq_toks.size());
                    llama_batch_ext_set_output_logits(batch, bidx, want_logits);
                    plan.submitted_tokens.push_back(static_cast<uint32_t>(seq_toks[k]));
                    plan.submitted_batch_indices.push_back(bidx);
                    if (want_logits) {
                        plan.output_batch_indices.push_back(bidx);
                    }
                    ++batch_count;
                }
                plan.step_start_pos = sl.n_pos;
                if (add_ok && !plan.submitted_tokens.empty()) {
                    plans.push_back(std::move(plan));
                }
                continue;
            }

            // 1B. Normal or Speculative Multi-Token Decode Verification
            uint32_t max_draft = 0;
            const bool soft_active =
                sl.req->params.enable_soft_thinking && sl.in_think && !sl.think_closed && !sl.soft_thinking_converged;
            const bool qsa_vkv_active = kv_virtual_active_ && kv_virtual_is_qsa_;
            const bool mtp_fits_ctx = (mtp_ctx_ != nullptr) &&
                                      (mtp_n_ctx_per_slot_ == 0u || (sl.n_pos + 32u < mtp_n_ctx_per_slot_));
            const bool draft_fits_ctx = (draft_ctx_ != nullptr) &&
                                        (supports_partial_seq_rm_ || draft_is_dflash_family_) &&
                                        (!qsa_vkv_active || (sl.n_pos + 32u < draft_n_ctx_per_slot_));
            bool spec_enabled =
                !soft_active &&
                sl.req->params.enable_speculative &&
                supports_spec_rollback_ &&
                (mtp_fits_ctx ||
                 draft_fits_ctx ||
                 (!qsa_vkv_active && (l1_self_spec_enabled_ || opts_.spec_ngram || sl.req->params.spec_ngram_override)));
            if (spec_enabled && sl.generated_count + 1 < sl.req->params.max_tokens) {
                uint32_t wanted = effective_wanted_draft(*sl.req);
                const bool moe_verify_io = moe_offload_active_ || llama_has_ext_moe_cache(ctx_);
                uint32_t active_window = wanted;
                static const bool env_dflash_tree_enabled = []() {
                    const char* e = std::getenv("PHOLLAMA_DFLASH_TREE");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                const bool dflash_tree_active =
                    env_dflash_tree_enabled && draft_is_dflash2_ && metadata_.architecture == "qwen4exp";
                if (wanted == 0) {
                    active_window = 0u;
                } else if (dflash_tree_active) {
                    active_window = std::min<uint32_t>(wanted, 15u);
                    sl.dflash_opt_depth = active_window;
                } else if (draft_is_dflash_family_ && !opts_.spec_draft_max_explicit && sl.req->params.spec_n_draft < 0) {
                    if (sl.dflash_t0_ms_ema > 0.0) {
                        const double c_rel = (sl.dflash_c_rel_ema > 0.0)
                                                 ? sl.dflash_c_rel_ema
                                                 : (moe_verify_io ? 0.11 : 0.065);
                        const double td = std::max(0.15, sl.dflash_draft_ms_ema);
                        const double t0 = std::max(0.5, sl.dflash_t0_ms_ema);
                        const double r0 = 1.0 / t0;
                        double best_rate = r0;
                        double best_spec_rate = -1.0;
                        uint32_t k_star = 1u;
                        double surv_prod = 1.0;
                        double expected_toks = 1.0;
                        const uint32_t k_lim = std::min<uint32_t>(wanted, 15u);
                        for (uint32_t k = 1u; k <= k_lim; ++k) {
                            surv_prod *= std::clamp(sl.dflash_depth_acc_ema[k - 1u], 0.02, 0.98);
                            expected_toks += surv_prod;
                            const double cost_k = td + t0 * (1.0 + c_rel * static_cast<double>(k));
                            const double rate_k = expected_toks / cost_k;
                            if (rate_k > best_spec_rate) {
                                best_spec_rate = rate_k;
                                k_star = k;
                            }
                            if (rate_k > best_rate) {
                                best_rate = rate_k;
                            }
                        }
                        sl.dflash_opt_depth = k_star;
                        sl.dflash_tau = std::clamp(best_rate * (c_rel * t0), 0.06, 0.26);
                        active_window = (sl.dflash_last_all_accepted > 0)
                                            ? std::min<uint32_t>(wanted, k_star + 1u)
                                            : k_star;
                    } else {
                        active_window = std::min<uint32_t>(wanted, moe_verify_io ? 5u : 7u);
                        sl.dflash_opt_depth = active_window;
                        sl.dflash_tau = moe_verify_io ? 0.13 : 0.08;
                    }
                    if (sl.req->params.temperature > 0.0f && sl.dflash_cal_steps < 6u) {
                        if (sl.dflash_obs_high_ms <= 0.0 && wanted >= 4u) {
                            active_window = std::min<uint32_t>(wanted, std::max<uint32_t>(4u, active_window));
                            sl.dflash_tau = std::min(sl.dflash_tau, 0.05);
                        } else if (sl.dflash_obs_low_ms <= 0.0) {
                            active_window = std::min<uint32_t>(active_window, 2u);
                        }
                    }
                } else if (use_l1_only || draft_is_dflash_family_) {
                    active_window = wanted;
                } else {
                    active_window = std::clamp<uint32_t>(sl.adaptive_draft_cap, 1u, wanted);
                }
                size_t rem_gen = sl.req->params.max_tokens - sl.generated_count - 1;
                size_t rem_ctx = (sl.n_pos + 2 < n_ctx_per_slot_) ? (n_ctx_per_slot_ - sl.n_pos - 2) : 0;
                size_t rem_batch = (batch_count + 1 < n_batch_) ? (n_batch_ - batch_count - 1) : 0;
                size_t cap = std::min({static_cast<size_t>(active_window), rem_gen, rem_ctx, rem_batch});
                if (!supports_partial_seq_rm_) {
                    cap = std::min(cap, static_cast<size_t>(n_rs_seq_ > 0 ? (n_rs_seq_ - 1u) : 0u));
                }

                // Never speculate past an active Thinking Budget or Answer Room boundary
                if (sl.in_think && !sl.budget_wrapup_injected) {
                    if (sl.req->params.reasoning_budget_tokens >= 0) {
                        size_t b_lim = static_cast<size_t>(sl.req->params.reasoning_budget_tokens);
                        size_t rem_think = (sl.thinking_tokens + 1 < b_lim) ? (b_lim - sl.thinking_tokens - 1) : 0;
                        cap = std::min(cap, rem_think);
                    }
                    size_t eff_max_tokens = effective_max_tokens_for(sl);
                    size_t reserve = answer_room_reserve_for(sl, eff_max_tokens);
                    if (reserve > 0 && eff_max_tokens > reserve) {
                        size_t rem_room = (sl.generated_count + 1 + reserve < eff_max_tokens)
                                              ? (eff_max_tokens - sl.generated_count - 1 - reserve)
                                              : 0;
                        cap = std::min(cap, rem_room);
                    }
                }
                max_draft = static_cast<uint32_t>(cap);
            }

            std::vector<DraftProposal> drafts;
            bool spec_enabled_for_step = spec_enabled;
            bool spec_paused_for_step = false;
            if (!use_l1_only && !draft_is_dflash_family_ && spec_enabled && adaptive_spec_enabled &&
                (sl.spec_pause_remaining > 0 || sl.spec_baseline_probes_left > 0)) {
                spec_paused_for_step = true;
                max_draft = 0;
            }
            const auto step_t0 = std::chrono::steady_clock::now();
            if (max_draft > 0) {
                if (draft_is_dflash_family_ && sl.has_next_token) {
                    prefetch_ple_for_slot_next_token(sl);
                }
                if (prof_decode || draft_is_dflash_family_) {
                    const auto tp0 = std::chrono::steady_clock::now();
                    drafts = propose_draft_tokens(sl, draft_batch, mtp_batch, max_draft, l1_batch);
                    const double prop_ms = std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - tp0)
                                               .count();
                    if (prof_decode) {
                        sl.prof_propose_ms += prop_ms;
                    }
                    if (draft_is_dflash_family_) {
                        sl.dflash_last_propose_ms = prop_ms;
                    }
                } else {
                    drafts = propose_draft_tokens(sl, draft_batch, mtp_batch, max_draft, l1_batch);
                }
                static const bool env_post_prop_ple = []() {
                    const char* e = std::getenv("PHOLLAMA_PLE_POST_PROPOSE_PREFETCH");
                    return !(e && e[0] == '0');
                }();
                if ((!draft_is_dflash_family_ || env_post_prop_ple) &&
                    (draft_is_dflash_family_ ||
                     (draft_ctx_ != nullptr && mtp_ctx_ == nullptr && !sl.last_draft_was_pure_ngram)) &&
                    model_ && !drafts.empty()) {
                    std::vector<int32_t> ple_window;
                    build_ple_tail_window(sl, ple_window, drafts.size());
                    if (!ple_window.empty()) {
                        if (drafts[0].tree_parent >= 0 && 1u + drafts.size() <= 16u) {
                            // Prefetch each tree node's exact 3-gram ancestor chain (prev2, prev1, node_tok).
                            const size_t base_len = ple_window.size();
                            const int32_t anc_base_1 = (base_len >= 2u) ? ple_window[base_len - 2u] : -1;
                            const int32_t anc_base_2 = (base_len >= 3u) ? ple_window[base_len - 3u] : -1;
                            auto tok_of = [&](int32_t idx) -> int32_t {
                                return (idx == 0) ? static_cast<int32_t>(sl.next_token) : drafts[static_cast<size_t>(idx - 1)].token;
                            };
                            auto par_of = [&](int32_t idx) -> int32_t {
                                return (idx == 0) ? -1 : drafts[static_cast<size_t>(idx - 1)].tree_parent;
                            };
                            for (size_t d = 0; d < drafts.size(); ++d) {
                                const int32_t u = static_cast<int32_t>(d + 1u);
                                const int32_t p1 = par_of(u);
                                const int32_t p2 = (p1 >= 0) ? par_of(p1) : -1;
                                const int32_t t1 = (p1 >= 0) ? tok_of(p1) : anc_base_1;
                                const int32_t t2 = (p2 >= 0) ? tok_of(p2) : ((p1 == 0) ? anc_base_1 : anc_base_2);
                                int32_t tri[3];
                                size_t tn = 0;
                                if (t2 >= 0) tri[tn++] = t2;
                                if (t1 >= 0) tri[tn++] = t1;
                                tri[tn++] = tok_of(u);
                                llama_model_prefetch_ple_ngrams(model_, tri, tn, 1);
                            }
                        } else {
                            for (const auto& d : drafts) {
                                ple_window.push_back(d.token);
                            }
                            llama_model_prefetch_ple_ngrams(
                                model_, ple_window.data(), ple_window.size(), 1 + drafts.size());
                        }
                    }
                }
            }

            SlotBatchPlan plan;
            plan.slot_idx = i;
            plan.kind = StepKind::DecodeVerify;
            plan.step_start_pos = sl.n_pos;
            plan.spec_enabled_for_step = spec_enabled_for_step;
            plan.spec_paused_for_step = spec_paused_for_step;
            plan.step_t0 = step_t0;

            const bool drafts_are_tree =
                !drafts.empty() && drafts[0].tree_parent >= 0 && (1u + drafts.size() <= 16u);
            const bool allow_tree_batch = drafts_are_tree && plans.empty();
            if (drafts_are_tree && !allow_tree_batch) {
                // Multi-slot concurrent batching: linearize to primary spine per slot (single-slot uses full 16-node tree).
                std::vector<DraftProposal> chain;
                int32_t cur = 0;
                for (size_t d = 0; d < drafts.size(); ++d) {
                    if (drafts[d].tree_parent == cur && drafts[d].sibling_round == 0) {
                        DraftProposal p = std::move(drafts[d]);
                        p.tree_parent = -1;
                        p.tree_depth = static_cast<int32_t>(chain.size() + 1u);
                        chain.push_back(std::move(p));
                        cur = static_cast<int32_t>(d + 1u);
                    }
                }
                drafts = std::move(chain);
            }
            if (allow_tree_batch) {
                plan.is_tree_verify = true;
                plan.tree_parents = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                for (size_t d = 0; d < drafts.size(); ++d) {
                    plan.tree_parents[d + 1u] = drafts[d].tree_parent;
                }
            }

            // Position 0 of verification block is always `sl.next_token`
            int32_t bidx0 = llama_batch_ext_add_token(batch, sl.seq_id, static_cast<llama_token>(sl.next_token));
            if (bidx0 < 0) break;
            llama_pos p0 = static_cast<llama_pos>(sl.n_pos);
            llama_pos pos0[4] = {p0, p0, p0, 0};
            llama_batch_ext_set_pos(batch, bidx0, pos0);
            llama_batch_ext_set_output_logits(batch, bidx0, true);
            plan.submitted_tokens.push_back(static_cast<uint32_t>(sl.next_token));
            plan.submitted_batch_indices.push_back(bidx0);
            plan.output_batch_indices.push_back(bidx0);
            ++batch_count;

            for (size_t d = 0; d < drafts.size() && batch_count < n_batch_; ++d) {
                int32_t dbidx = llama_batch_ext_add_token(batch, sl.seq_id, drafts[d].token);
                if (dbidx < 0) break;
                const llama_pos pd = allow_tree_batch
                                         ? static_cast<llama_pos>(sl.n_pos + static_cast<size_t>(drafts[d].tree_depth))
                                         : static_cast<llama_pos>(sl.n_pos + 1 + d);
                llama_pos posd[4] = {pd, pd, pd, 0};
                llama_batch_ext_set_pos(batch, dbidx, posd);
                llama_batch_ext_set_output_logits(batch, dbidx, true);
                plan.submitted_tokens.push_back(static_cast<uint32_t>(drafts[d].token));
                plan.submitted_batch_indices.push_back(dbidx);
                plan.output_batch_indices.push_back(dbidx);
                plan.drafts.push_back(std::move(drafts[d]));
                ++batch_count;
            }
            if (plan.is_tree_verify && plan.drafts.empty()) {
                plan.is_tree_verify = false;
            }

            if (!plan.drafts.empty()) {
                sl.req->result.stats.drafted_tokens += plan.drafts.size();
                ++sl.req->result.stats.draft_steps;
            }
            if (prof_decode) {
                ++sl.prof_steps;
                sl.prof_tokens_submitted += 1 + plan.drafts.size();
                sl.prof_drafted += plan.drafts.size();
            }
            plans.push_back(std::move(plan));
        }

        // 2. Fill remaining batch budget with prefill tokens from prefilling slots
        // When disaggregated --prefill-gpu / --decode-gpu is active, execute prompt prefill on prefill_ctx_
        // and transfer sequence KV/recurrent state into ctx_ (decode GPU).
        const size_t disagg_min_tokens = []() -> size_t {
            const char* e = std::getenv("PHOLLAMA_PREFILL_DISAGG_MIN_TOKENS");
            return (e && *e) ? static_cast<size_t>(std::max(1, std::atoi(e))) : 32u;
        }();
        for (size_t i = 0; !ran_soft_batch && !ran_media_batch && i < slots_.size() && batch_count == 0; ++i) {
            Slot& sl = slots_[i];
            if (!sl.req || sl.prefill_done || sl.req->is_multimodal) continue;
            if (!prefill_decode_disaggregated_ || !prefill_ctx_ || is_weight_merge_model_ ||
                mtp_ctx_ || draft_is_dflash_family_ || sl.req->capture_logits_only ||
                !sl.forced_tokens.empty()) {
                continue;
            }
            const size_t rem_prompt = sl.req->prompt.size() - sl.prompt_cursor;
            if (rem_prompt < disagg_min_tokens) continue;

            const auto t_pf0 = std::chrono::steady_clock::now();
            llama_memory_t pmem = llama_get_memory(prefill_ctx_);
            if (pmem) {
                llama_memory_seq_rm(pmem, 0, -1, -1);
            }
            bool xfer_ok = true;
            if (sl.prompt_cursor > 0) {
                const size_t src_sz = llama_state_seq_get_size(ctx_, sl.seq_id);
                if (src_sz > 0) {
                    std::vector<uint8_t> buf(src_sz);
                    if (llama_state_seq_get_data(ctx_, buf.data(), src_sz, sl.seq_id) == src_sz) {
                        xfer_ok = (llama_state_seq_set_data(prefill_ctx_, buf.data(), src_sz, 0) > 0);
                    } else {
                        xfer_ok = false;
                    }
                } else {
                    xfer_ok = false;
                }
            }
            if (!xfer_ok) continue;

            // Prefill remaining prompt on prefill GPU (seq_id = 0)
            size_t cursor = sl.prompt_cursor;
            bool pf_ok = true;
            int32_t last_bidx = -1;
            llama_batch_ext* pbatch = llama_batch_ext_init(prefill_ctx_);
            while (cursor < sl.req->prompt.size() && pf_ok && !abort_requested_.load(std::memory_order_acquire)) {
                const size_t chunk = std::min(sl.req->prompt.size() - cursor, static_cast<size_t>(n_batch_));
                llama_batch_ext_clear(pbatch);
                for (size_t j = 0; j < chunk; ++j) {
                    const size_t p_idx = cursor + j;
                    const int32_t bidx = llama_batch_ext_add_token(pbatch, 0, static_cast<llama_token>(sl.req->prompt[p_idx]));
                    if (bidx < 0) { pf_ok = false; break; }
                    llama_pos pos_arr[4] = {static_cast<llama_pos>(p_idx), static_cast<llama_pos>(p_idx), static_cast<llama_pos>(p_idx), 0};
                    llama_batch_ext_set_pos(pbatch, bidx, pos_arr);
                    const bool is_last = (p_idx + 1 == sl.req->prompt.size());
                    llama_batch_ext_set_output_logits(pbatch, bidx, is_last);
                    if (is_last) last_bidx = bidx;
                }
                if (!pf_ok) break;
                if (llama_process(prefill_ctx_, LLAMA_PROCESS_TYPE_DECODE, pbatch) != 0) {
                    pf_ok = false;
                    break;
                }
                cursor += chunk;
            }
            if (pf_ok) {
                llama_synchronize(prefill_ctx_);
                const int32_t n_vocab_p = llama_vocab_n_tokens(vocab_);
                const float* raw_logits = (last_bidx >= 0) ? llama_get_logits_ith(prefill_ctx_, last_bidx) : nullptr;
                llama_token next_id = 0;
                if (raw_logits && n_vocab_p > 0) {
                    const llama_token slot_sup_tid =
                        (has_think_tid && sl.suppress_think_open) ? static_cast<llama_token>(think_tid) : LLAMA_TOKEN_NULL;
                    const llama_token slot_sup_close_tid =
                        (has_close_think_tid && sl.think_closed) ? static_cast<llama_token>(close_think_tid) : LLAMA_TOKEN_NULL;
                    if (sl.req->params.temperature <= 0.0f && !has_stateful_filters(sl.req->params)) {
                        next_id = fast_greedy_argmax(raw_logits, n_vocab_p, slot_sup_tid, slot_sup_close_tid);
                        llama_sampler_accept(sl.sampler, next_id);
                        if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, next_id);
                    } else {
                        next_id = llama_sampler_sample(sl.sampler, prefill_ctx_, last_bidx);
                        if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, next_id);
                    }
                } else {
                    pf_ok = false;
                }
                if (pf_ok) {
                    const size_t st_sz = llama_state_seq_get_size(prefill_ctx_, 0);
                    std::vector<uint8_t> st_buf(st_sz);
                    const bool got_state = (st_sz > 0 && llama_state_seq_get_data(prefill_ctx_, st_buf.data(), st_sz, 0) == st_sz);
                    if (got_state) {
                        llama_memory_t dmem = llama_get_memory(ctx_);
                        if (dmem) llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
                        pf_ok = (llama_state_seq_set_data(ctx_, st_buf.data(), st_sz, sl.seq_id) > 0);
                    } else {
                        pf_ok = false;
                    }
                }
                if (pf_ok) {
                    prefill_disagg_transfers_++;
                    prefill_disagg_tokens_ += rem_prompt;
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    sl.prompt_cursor = sl.req->prompt.size();
                    sl.n_pos = sl.req->prompt.size();
                    if (opts_.enable_prefix_cache) {
                        sl.cached_tokens = sl.req->prompt;
                    }
                    sl.prefill_done = true;
                    sl.req->result.stats.prefill_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
                    const bool alive = emit_and_track_token(sl, next_id, /*is_forced_wrapup=*/false, /*from_prefill=*/true);
                    if (alive) {
                        sl.t_after_prefill = std::chrono::steady_clock::now();
                        sl.has_next_token = true;
                        sl.next_token = next_id;
                    }
                }
            }
            llama_batch_ext_free(pbatch);
        }

        for (size_t i = 0; !ran_soft_batch && !ran_media_batch && i < slots_.size() && batch_count < n_batch_; ++i) {
            Slot& sl = slots_[i];
            if (!sl.req || sl.prefill_done) continue;
            const MultimodalSegment* cur_mm_seg =
                sl.req->is_multimodal ? sl.req->find_segment_at(sl.prompt_cursor) : nullptr;
            if (cur_mm_seg && cur_mm_seg->is_media) {
                continue;
            }
            size_t rem_prompt = cur_mm_seg
                                    ? (cur_mm_seg->cell_start + cur_mm_seg->cell_count - sl.prompt_cursor)
                                    : (sl.req->prompt.size() - sl.prompt_cursor);
            size_t take = std::min(rem_prompt, n_batch_ - batch_count);
            if (kv_virtual_active_) {
                const size_t vkv_hot_limit = std::max<size_t>(512u, opts_.kv_virtual_hot_tokens);
                const size_t ubatch_cap = std::max<size_t>(1u, llama_n_ubatch(ctx_));
                if (sl.prompt_cursor < vkv_hot_limit && (moe_offload_active_ || effective_moe_cache_bytes_ > 0)) {
                    take = std::min<size_t>(take, vkv_hot_limit - sl.prompt_cursor);
                } else {
                    take = std::min<size_t>(take, ubatch_cap);
                }
            }
            if (take == 0) continue;

            SlotBatchPlan plan;
            plan.slot_idx = i;
            plan.kind = StepKind::PrefillChunk;
            plan.step_start_pos = cur_mm_seg
                                      ? static_cast<size_t>(std::max<int32_t>(
                                            0, cur_mm_seg->pos_start + static_cast<int32_t>(sl.prompt_cursor - cur_mm_seg->cell_start)))
                                      : sl.prompt_cursor;
            if (!sl.req->capture_logits_only && opts_.enable_prefix_cache && !supports_partial_seq_rm_ &&
                (hybrid_radix_capacity_ > 0 || kv_disk_cache_) && has_think_tid) {
                const size_t min_idx = (sl.req->prompt.size() > 6) ? (sl.req->prompt.size() - 6) : 0;
                for (size_t idx = sl.req->prompt.size(); idx-- > min_idx;) {
                    if (sl.req->prompt[idx] == think_tid && idx >= 8 &&
                        idx > sl.prompt_cursor && idx <= sl.prompt_cursor + take) {
                        std::vector<uint32_t> ckpt_prefix(
                            sl.req->prompt.begin(),
                            sl.req->prompt.begin() + static_cast<ptrdiff_t>(idx));
                        bool in_hybrid = false;
                        for (const auto& entry : hybrid_radix_entries_) {
                            if (entry.tokens == ckpt_prefix) {
                                in_hybrid = true;
                                break;
                            }
                        }
                        const bool need_hybrid = (hybrid_radix_capacity_ > 0 && !in_hybrid);
                        const bool need_disk = (kv_disk_cache_ && ckpt_prefix.size() >= 32 &&
                                                !kv_disk_cache_->has_exact_entry(ckpt_prefix));
                        if (need_hybrid || need_disk) {
                            if (idx < sl.prompt_cursor + take) {
                                take = idx - sl.prompt_cursor;
                            }
                            plan.snapshot_hybrid_at_chunk_end = true;
                            if (prof_decode) {
                                std::fprintf(stderr,
                                             "[prefix-ckpt] split chunk=[%zu,%zu) of prompt=%zu (think_pos=%zu)\n",
                                             sl.prompt_cursor, sl.prompt_cursor + take,
                                             sl.req->prompt.size(), idx);
                            }
                        }
                        break;
                    }
                }
            }
            plan.submitted_tokens.reserve(take);
            plan.submitted_batch_indices.reserve(take);

            for (size_t j = 0; j < take; ++j) {
                size_t p_idx = sl.prompt_cursor + j;
                uint32_t tok = sl.req->prompt[p_idx];
                int32_t bidx = llama_batch_ext_add_token(batch, sl.seq_id, static_cast<llama_token>(tok));
                if (bidx < 0) break;
                const llama_pos rope_p = static_cast<llama_pos>(plan.step_start_pos + j);
                llama_pos pos_arr[4] = {rope_p, rope_p, rope_p, 0};
                llama_batch_ext_set_pos(batch, bidx, pos_arr);
                bool is_last = (p_idx + 1 == sl.req->prompt.size());
                // If budget=0 forced wrap-up is queued right after prefill, feed wrap-up before sampling!
                bool emit_logits = is_last && sl.forced_tokens.empty();
                llama_batch_ext_set_output_logits(batch, bidx, emit_logits);
                plan.submitted_tokens.push_back(tok);
                plan.submitted_batch_indices.push_back(bidx);
                if (is_last) {
                    plan.completes_prefill = true;
                    if (emit_logits) {
                        plan.output_batch_indices.push_back(bidx);
                    }
                }
                ++batch_count;
            }
            if (!plan.submitted_tokens.empty()) {
                plans.push_back(std::move(plan));
            }
        }

        if (batch_count == 0) {
            continue;
        }

        if (abort_requested_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(sched_mutex_);
            const std::string reason = stop_scheduler_ ? "LlamaEngine shutting down" : "Generation aborted";
            for (auto& sl : slots_) {
                if (sl.req) finish_slot(sl, reason);
            }
            continue;
        }

        std::vector<uint32_t> active_ckpt_prefix;
        size_t active_ckpt_pos = 0;
        std::vector<uint8_t> captured_ckpt_blob;
        if (opts_.enable_prefix_cache && !supports_partial_seq_rm_ && !kv_virtual_active_ &&
            (hybrid_radix_capacity_ > 0 || kv_disk_cache_) &&
            plans.size() == 1 && plans[0].kind == StepKind::PrefillChunk &&
            !slots_[plans[0].slot_idx].req->is_multimodal &&
            !plans[0].snapshot_hybrid_at_chunk_end && slots_[plans[0].slot_idx].req->prompt.size() > 128) {
            Slot& csl = slots_[plans[0].slot_idx];
            if (csl.req && !csl.req->capture_logits_only) {
                size_t chunk_start = csl.prompt_cursor;
                size_t chunk_end = chunk_start + plans[0].submitted_tokens.size();
                size_t ckpt_pos = 0;
                {
                    size_t fallback_pos = find_prefill_checkpoint_pos(csl.req->prompt);
                    if (fallback_pos >= chunk_start + 32 && fallback_pos < chunk_end) {
                        ckpt_pos = fallback_pos;
                    }
                }
                if (prof_decode && ckpt_pos > chunk_start && ckpt_pos < chunk_end) {
                    std::fprintf(stderr, "[prefix-ckpt] chunk=[%zu,%zu) prompt=%zu opens_think=%d ckpt_pos=%zu\n",
                                 chunk_start, chunk_end, csl.req->prompt.size(),
                                 csl.req->params.prompt_opens_think ? 1 : 0, ckpt_pos);
                }
                if (ckpt_pos > chunk_start && ckpt_pos < chunk_end) {
                    std::vector<uint32_t> ckpt_prefix(
                        csl.req->prompt.begin(),
                        csl.req->prompt.begin() + static_cast<ptrdiff_t>(ckpt_pos));
                    bool in_hybrid = false;
                    for (const auto& entry : hybrid_radix_entries_) {
                        if (entry.tokens == ckpt_prefix) {
                            in_hybrid = true;
                            break;
                        }
                    }
                    const bool need_ckpt_hybrid = (hybrid_radix_capacity_ > 0 && !in_hybrid);
                    const bool need_ckpt_disk = (kv_disk_cache_ && ckpt_prefix.size() >= 32 &&
                                                 !kv_disk_cache_->has_exact_entry(ckpt_prefix));
                    if (need_ckpt_hybrid || need_ckpt_disk) {
                        llama_set_prefill_checkpoint(ctx_, csl.seq_id, static_cast<llama_pos>(ckpt_pos));
                        active_ckpt_prefix = std::move(ckpt_prefix);
                        active_ckpt_pos = ckpt_pos;
                    }
                }
            }
        }

        std::shared_ptr<std::atomic<bool>> active_cancel_guard;
        if (plans.size() == 1) {
            Slot& only_sl = slots_[plans[0].slot_idx];
            if (only_sl.req && only_sl.req->params.cancel_flag) {
                active_cancel_guard = only_sl.req->params.cancel_flag;
            }
        }
        struct ScopedReqCancelBind {
            AbortContext* ctx;
            explicit ScopedReqCancelBind(AbortContext* c, const std::atomic<bool>* f) : ctx(c) {
                ctx->req_cancel.store(f, std::memory_order_release);
            }
            ~ScopedReqCancelBind() {
                ctx->req_cancel.store(nullptr, std::memory_order_release);
            }
        };
        auto cancel_fired = [&]() {
            return active_cancel_guard && active_cancel_guard->load(std::memory_order_relaxed);
        };

        struct ScopedPrefillProgressBind {
            PrefillEvalProgressContext* ctx = nullptr;
            ScopedPrefillProgressBind(PrefillEvalProgressContext* c, bool enable, int32_t sidx, size_t base, size_t chunk) {
                if (enable && c && chunk > 0) {
                    ctx = c;
                    ctx->slot_idx.store(sidx, std::memory_order_relaxed);
                    ctx->base_tokens.store(base, std::memory_order_relaxed);
                    ctx->chunk_tokens.store(chunk, std::memory_order_relaxed);
                    ctx->active.store(true, std::memory_order_release);
                }
            }
            ~ScopedPrefillProgressBind() {
                if (ctx) {
                    ctx->active.store(false, std::memory_order_release);
                }
            }
        };

        const bool track_prefill_layers =
            (effective_gpu_layers_ < n_layer_) &&
            plans.size() == 1 &&
            plans[0].kind == StepKind::PrefillChunk &&
            !plans[0].submitted_tokens.empty();
        const int32_t pf_slot_id = track_prefill_layers ? slots_[plans[0].slot_idx].seq_id : -1;
        const size_t pf_base_tok = track_prefill_layers ? slots_[plans[0].slot_idx].prompt_cursor : 0;
        const size_t pf_chunk_tok = track_prefill_layers ? plans[0].submitted_tokens.size() : 0;

        int32_t rc = 0;
        double batch_target_ms = 0.0;
        if (kv_grow_enabled_ && n_ctx_total_ < n_ctx_max_total_) {
            uint32_t needed = 0;
            for (const auto& plan : plans) {
                const Slot& psl = slots_[plan.slot_idx];
                const uint32_t end_pos = static_cast<uint32_t>(plan.step_start_pos + plan.submitted_tokens.size());
                needed = std::max(needed, end_pos + 16u);
                (void)psl;
            }
            uint32_t sum_active = 0;
            for (const auto& sl : slots_) {
                if (sl.req) {
                    sum_active += static_cast<uint32_t>(sl.n_pos);
                }
            }
            sum_active += static_cast<uint32_t>(batch_count) + 16u;
            needed = std::max(needed, sum_active);
            if (needed > n_ctx_total_) {
                try_grow_kv_context(needed);
            }
        }

        {
            struct ScopedNonCausalBind {
                llama_context* c = nullptr;
                explicit ScopedNonCausalBind(llama_context* ctx_in, bool non_causal) : c(non_causal ? ctx_in : nullptr) {
                    if (c) llama_set_causal_attn(c, false);
                }
                ~ScopedNonCausalBind() {
                    if (c) llama_set_causal_attn(c, true);
                }
            } non_causal_bind(ctx_, ran_media_batch && batch_non_causal);
            ScopedReqCancelBind bind(&abort_ctx_, active_cancel_guard.get());
            ScopedPrefillProgressBind pf_bind(&prefill_eval_ctx_, track_prefill_layers, pf_slot_id, pf_base_tok, pf_chunk_tok);
            const bool has_tree_plan = (plans.size() == 1 && plans[0].kind == StepKind::DecodeVerify && plans[0].is_tree_verify);
            if (has_tree_plan) {
                llama_set_verify_tree_parents(
                    ctx_, plans[0].tree_parents.data(), static_cast<int32_t>(1 + plans[0].drafts.size()));
            } else {
                llama_set_verify_tree_parents(ctx_, nullptr, 0);
            }
            if (prof_decode) {
                const auto ts0 = std::chrono::steady_clock::now();
                rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                const auto ts1 = std::chrono::steady_clock::now();
                double submit_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                while (rc == 1 && !abort_requested_.load(std::memory_order_acquire) && !cancel_fired()) {
                    if (try_grow_kv_context(n_ctx_total_ + 256u)) {
                        const auto tr0 = std::chrono::steady_clock::now();
                        rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                        submit_ms += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - tr0)
                                         .count();
                        continue;
                    }
                    bool evicted = false;
                    {
                        std::lock_guard<std::mutex> lock(sched_mutex_);
                        evicted = evict_one_cached_sequence();
                    }
                    if (!evicted) break;
                    const auto tr0 = std::chrono::steady_clock::now();
                    rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                    submit_ms += std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - tr0)
                                     .count();
                }
                double gpu_wait_ms = 0.0;
                if (rc == 0) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    llama_synchronize(ctx_);
                    gpu_wait_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - tw0)
                                      .count();
                }
                for (const auto& plan : plans) {
                    if (plan.kind == StepKind::DecodeVerify) {
                        Slot& psl = slots_[plan.slot_idx];
                        psl.prof_target_submit_ms += submit_ms;
                        psl.prof_target_gpu_wait_ms += gpu_wait_ms;
                    }
                }
                batch_target_ms = submit_ms + gpu_wait_ms;
            } else {
                const auto ts0 = draft_is_dflash_family_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                while (rc == 1 && !abort_requested_.load(std::memory_order_acquire) && !cancel_fired()) {
                    if (try_grow_kv_context(n_ctx_total_ + 256u)) {
                        rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                        continue;
                    }
                    // KV pool needed free cells occupied by inactive Radix/idle snapshots: evict LRU and retry!
                    bool evicted = false;
                    {
                        std::lock_guard<std::mutex> lock(sched_mutex_);
                        evicted = evict_one_cached_sequence();
                    }
                    if (!evicted) break;
                    rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
                }
                if (draft_is_dflash_family_) {
                    if (rc == 0) {
                        llama_synchronize(ctx_);
                    }
                    batch_target_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - ts0)
                                          .count();
                }
            }
        }

        if (!active_ckpt_prefix.empty()) {
            if (rc == 0) {
                size_t ckpt_sz = llama_get_prefill_checkpoint_size(ctx_);
                if (ckpt_sz > 0) {
                    captured_ckpt_blob.resize(ckpt_sz);
                    size_t got = llama_get_prefill_checkpoint_data(ctx_, captured_ckpt_blob.data(), ckpt_sz);
                    if (got != ckpt_sz) {
                        captured_ckpt_blob.clear();
                    }
                }
            }
            llama_clear_prefill_checkpoint(ctx_);
        }

        if (rc != 0) {
            llama_set_verify_tree_parents(ctx_, nullptr, 0);
            std::lock_guard<std::mutex> lock(sched_mutex_);
            const bool global_abort = abort_requested_.load(std::memory_order_acquire);
            if (!global_abort && cancel_fired()) {
                for (const auto& plan : plans) {
                    Slot& sl = slots_[plan.slot_idx];
                    if (sl.req && is_req_cancelled(sl.req)) {
                        finish_slot(sl, "Client disconnected");
                    }
                }
            } else {
                const std::string msg = global_abort
                                            ? (stop_scheduler_ ? "LlamaEngine shutting down" : "Generation aborted")
                                            : ("llama_process failed (rc=" + std::to_string(rc) + ")");
                for (auto& sl : slots_) {
                    if (sl.req) {
                        finish_slot(sl, msg);
                    }
                }
            }
            continue;
        }

        const int32_t n_vocab = llama_vocab_n_tokens(vocab_);

        std::vector<float> h_rows_scratch;
        auto gather_h_rows = [&](const std::vector<int32_t>& batch_indices, size_t count) -> bool {
            if (!mtp_ctx_ || mtp_n_embd_ == 0 || count == 0 || count > batch_indices.size()) {
                return false;
            }
            h_rows_scratch.resize(count * static_cast<size_t>(mtp_n_embd_));
            for (size_t idx = 0; idx < count; ++idx) {
                const float* row = llama_get_embeddings_nextn_ith(ctx_, batch_indices[idx]);
                if (!row) {
                    return false;
                }
                std::memcpy(h_rows_scratch.data() + idx * static_cast<size_t>(mtp_n_embd_),
                            row,
                            static_cast<size_t>(mtp_n_embd_) * sizeof(float));
            }
            return true;
        };

        // 3. Advance KV tracking, verify speculative drafts, inject forced wrap-ups, and sample outputs!
        bool ctx_synced_for_prefill = prof_decode;
        for (const auto& plan : plans) {
            Slot& sl = slots_[plan.slot_idx];
            if (!sl.req) continue;
            auto req = sl.req;

            if (plan.kind == StepKind::PrefillChunk || plan.kind == StepKind::PrefillMediaEmbd) {
                const bool is_media_step = (plan.kind == StepKind::PrefillMediaEmbd);
                const size_t chunk_start = plan.step_start_pos;
                const size_t chunk_len = plan.submitted_tokens.size();
                if (!is_media_step && !active_ckpt_prefix.empty() && !captured_ckpt_blob.empty() &&
                    active_ckpt_pos > chunk_start && active_ckpt_pos < chunk_start + chunk_len) {
                    const size_t split_k = active_ckpt_pos - chunk_start;
                    const bool want_disk = (kv_disk_cache_ && active_ckpt_prefix.size() >= 32 &&
                                            !kv_disk_cache_->has_exact_entry(active_ckpt_prefix));
                    if (mtp_ctx_ && mtp_batch && sl.mtp_kv_synced && gather_h_rows(plan.submitted_batch_indices, chunk_len)) {
                        std::vector<uint8_t> mtp_blob;
                        std::vector<float> pend_h;
                        const bool has_mtp_snap = mtp_catchup_tokens(
                            sl, mtp_batch, plan.submitted_tokens.data(), split_k, chunk_start, h_rows_scratch.data());
                        if (has_mtp_snap) {
                            size_t mtp_sz = llama_state_seq_get_size(mtp_ctx_, sl.seq_id);
                            if (mtp_sz > 0) {
                                mtp_blob.resize(mtp_sz);
                                size_t mgot = llama_state_seq_get_data(mtp_ctx_, mtp_blob.data(), mtp_sz, sl.seq_id);
                                if (mgot != mtp_sz) mtp_blob.clear();
                            }
                            if (sl.mtp_pending_h.size() == mtp_n_embd_) {
                                pend_h = sl.mtp_pending_h;
                            }
                        }
                        if (want_disk) {
                            if (has_mtp_snap) {
                                enqueue_kv_disk_save(
                                    active_ckpt_prefix,
                                    encode_disk_kv_with_mtp(captured_ckpt_blob, pend_h, mtp_blob),
                                    true);
                            } else {
                                enqueue_kv_disk_save(active_ckpt_prefix, captured_ckpt_blob, true);
                            }
                        }
                        save_hybrid_radix_blob(
                            active_ckpt_prefix, std::move(captured_ckpt_blob), std::move(pend_h), std::move(mtp_blob));
                        if (has_mtp_snap) {
                            mtp_catchup_tokens(
                                sl, mtp_batch,
                                plan.submitted_tokens.data() + split_k, chunk_len - split_k,
                                active_ckpt_pos,
                                h_rows_scratch.data() + split_k * static_cast<size_t>(mtp_n_embd_));
                        }
                    } else {
                        if (want_disk) {
                            enqueue_kv_disk_save(active_ckpt_prefix, captured_ckpt_blob, true);
                        }
                        save_hybrid_radix_blob(active_ckpt_prefix, std::move(captured_ckpt_blob), {}, {});
                    }
                    active_ckpt_prefix.clear();
                    captured_ckpt_blob.clear();
                } else if (is_media_step && mtp_ctx_ && mtp_batch && (chunk_start == 0 || sl.mtp_kv_synced) &&
                           plan.media_seg_idx < req->mm_segments.size() &&
                           gather_h_rows(plan.submitted_batch_indices, chunk_len)) {
                    const auto& mseg = req->mm_segments[plan.media_seg_idx];
                    const bool seg_ends = (plan.media_seg_offset + chunk_len == mseg.cell_count);
                    const int32_t end_p = seg_ends
                                              ? (mseg.pos_start + mseg.pos_count)
                                              : (mseg.pos4[plan.media_seg_offset + chunk_len - 1][0] + 1);
                    mtp_catchup_embds(
                        sl, mtp_batch,
                        mseg.embd.data() + plan.media_seg_offset * static_cast<size_t>(n_embd_inp_),
                        mseg.pos4.data() + plan.media_seg_offset,
                        chunk_len, h_rows_scratch.data(), end_p);
                } else if (!is_media_step && mtp_ctx_ && mtp_batch && (chunk_start == 0 || sl.mtp_kv_synced) &&
                           gather_h_rows(plan.submitted_batch_indices, chunk_len)) {
                    if (mtp_catchup_tokens(sl, mtp_batch, plan.submitted_tokens.data(), chunk_len, chunk_start, h_rows_scratch.data())) {
                        if (chunk_start == 0) {
                            sl.mtp_kv_synced = true;
                        }
                    }
                }

                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    sl.prompt_cursor += chunk_len;
                    if (is_media_step && plan.media_seg_idx < req->mm_segments.size()) {
                        const auto& mseg = req->mm_segments[plan.media_seg_idx];
                        const bool seg_ends = (plan.media_seg_offset + chunk_len == mseg.cell_count);
                        sl.n_pos = static_cast<size_t>(std::max<int32_t>(
                            0, seg_ends ? (mseg.pos_start + mseg.pos_count)
                                        : (mseg.pos4[plan.media_seg_offset + chunk_len - 1][0] + 1)));
                        if (opts_.enable_prefix_cache) {
                            if (sl.cached_cell_next_pos.empty() && !sl.cached_tokens.empty()) {
                                sl.cached_cell_next_pos.resize(sl.cached_tokens.size());
                                for (size_t ci = 0; ci < sl.cached_tokens.size(); ++ci) {
                                    sl.cached_cell_next_pos[ci] = static_cast<int32_t>(ci + 1);
                                }
                            }
                            sl.cached_tokens.insert(sl.cached_tokens.end(),
                                                    plan.submitted_tokens.begin(),
                                                    plan.submitted_tokens.end());
                            for (size_t j = 0; j < chunk_len; ++j) {
                                const bool is_seg_last = (plan.media_seg_offset + j + 1 == mseg.cell_count);
                                sl.cached_cell_next_pos.push_back(
                                    is_seg_last ? (mseg.pos_start + mseg.pos_count)
                                                : (mseg.pos4[plan.media_seg_offset + j][0] + 1));
                            }
                        }
                    } else {
                        sl.n_pos = chunk_start + chunk_len;
                        if (opts_.enable_prefix_cache) {
                            if (req->is_multimodal && sl.cached_cell_next_pos.empty() && !sl.cached_tokens.empty()) {
                                sl.cached_cell_next_pos.resize(sl.cached_tokens.size());
                                for (size_t ci = 0; ci < sl.cached_tokens.size(); ++ci) {
                                    sl.cached_cell_next_pos[ci] = static_cast<int32_t>(ci + 1);
                                }
                            }
                            sl.cached_tokens.insert(sl.cached_tokens.end(),
                                                    plan.submitted_tokens.begin(),
                                                    plan.submitted_tokens.end());
                            if (req->is_multimodal || !sl.cached_cell_next_pos.empty()) {
                                for (size_t j = 0; j < chunk_len; ++j) {
                                    sl.cached_cell_next_pos.push_back(static_cast<int32_t>(chunk_start + j + 1));
                                }
                            }
                        }
                    }
                }
                if (draft_is_dflash_family_ && draft_ctx_ && draft_batch && sl.dspark_synced) {
                    constexpr size_t kDFlashPreThinkSwaPad = 8u;
                    const size_t swa_keep = (dspark_swa_win_ > 0) ? (static_cast<size_t>(dspark_swa_win_) + kDFlashPreThinkSwaPad) : 0u;
                    const size_t keep_from = (swa_keep > 0 && req->prompt.size() > swa_keep)
                                                 ? (req->prompt.size() - swa_keep)
                                                 : 0u;
                    llama_memory_t dmem = llama_get_memory(draft_ctx_);
                    bool ok = true;
                    if (chunk_start + chunk_len <= keep_from) {
                        if (dmem) {
                            llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
                        }
                        sl.dspark_kv_min_pos = keep_from;
                    } else if (chunk_start < keep_from) {
                        if (dmem) {
                            llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
                        }
                        sl.dspark_kv_min_pos = keep_from;
                        const size_t skip = keep_from - chunk_start;
                        ok = dspark_inject_rows(sl, draft_batch, plan.submitted_batch_indices.data() + skip,
                                                keep_from, chunk_len - skip);
                    } else {
                        if (chunk_start == keep_from && keep_from > 0 &&
                            sl.dspark_kv_min_pos != keep_from && chunk_start != sl.draft_cached_tokens.size()) {
                            if (dmem) {
                                llama_memory_seq_rm(dmem, sl.seq_id, -1, -1);
                            }
                            sl.dspark_kv_min_pos = keep_from;
                        }
                        ok = dspark_inject_rows(sl, draft_batch, plan.submitted_batch_indices.data(),
                                                chunk_start, chunk_len);
                    }
                    if (ok) {
                        if (sl.draft_cached_tokens.size() > chunk_start) {
                            sl.draft_cached_tokens.resize(chunk_start);
                        }
                        sl.draft_cached_tokens.insert(sl.draft_cached_tokens.end(),
                                                      plan.submitted_tokens.begin(),
                                                      plan.submitted_tokens.end());
                    } else {
                        sl.dspark_synced = false;
                    }
                }
                if (!ctx_synced_for_prefill) {
                    llama_synchronize(ctx_);
                    ctx_synced_for_prefill = true;
                }
                if (draft_is_dflash_family_ && draft_ctx_) {
                    llama_synchronize(draft_ctx_);
                }
                if (mtp_ctx_ && sl.mtp_kv_synced) {
                    llama_synchronize(mtp_ctx_);
                }
                {
                    std::lock_guard<std::mutex> tl(telemetry_mutex_);
                    size_t sidx = static_cast<size_t>(sl.seq_id);
                    if (sidx < live_telemetry_.slots.size()) {
                        live_telemetry_.slots[sidx].prefill_done_tokens = sl.prompt_cursor;
                        live_telemetry_.slots[sidx].n_pos = sl.n_pos;
                    }
                    if (sl.t_start != std::chrono::steady_clock::time_point{}) {
                        const double pf_ms_now =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sl.t_start).count();
                        const size_t done_new =
                            (sl.prompt_cursor > req->result.stats.cached_prompt_tokens)
                                ? (sl.prompt_cursor - req->result.stats.cached_prompt_tokens)
                                : 0;
                        if (pf_ms_now > 0.0) {
                            live_telemetry_.last_prefill_ms = pf_ms_now;
                        }
                        if (pf_ms_now > 1.0 && done_new > 0) {
                            live_telemetry_.last_prefill_tps = static_cast<double>(done_new) * 1000.0 / pf_ms_now;
                        }
                    }
                }
                if (plan.snapshot_hybrid_at_chunk_end ||
                    (is_media_step && !plan.completes_prefill && !supports_partial_seq_rm_ &&
                     plan.media_seg_idx < req->mm_segments.size() &&
                     (plan.media_seg_offset + chunk_len == req->mm_segments[plan.media_seg_idx].cell_count))) {
                    snapshot_prefill_caches(sl, sl.cached_tokens, req->result.stats.cached_prompt_tokens);
                }
                if (!plan.completes_prefill) {
                    continue;
                }

                sl.prefill_done = true;
                const auto t_pf_end = std::chrono::steady_clock::now();
                req->result.stats.prefill_ms =
                    std::chrono::duration<double, std::milli>(t_pf_end - sl.t_start).count();
                snapshot_prefill_caches(sl, req->prompt, req->result.stats.cached_prompt_tokens);
                sl.t_after_prefill = std::chrono::steady_clock::time_point{};
                {
                    std::lock_guard<std::mutex> tl(telemetry_mutex_);
                    size_t sidx = static_cast<size_t>(sl.seq_id);
                    const size_t new_toks = (req->prompt.size() > req->result.stats.cached_prompt_tokens)
                                                ? (req->prompt.size() - req->result.stats.cached_prompt_tokens)
                                                : 0;
                    const double pf_s = req->result.stats.prefill_ms / 1000.0;
                    const double pf_tps = (pf_s > 0.0 && new_toks > 0) ? (static_cast<double>(new_toks) / pf_s) : 0.0;
                    if (pf_tps > 0.0) live_telemetry_.last_prefill_tps = pf_tps;
                    if (req->result.stats.prefill_ms > 0.0) {
                        live_telemetry_.last_prefill_ms = req->result.stats.prefill_ms;
                    }
                    if (sidx < live_telemetry_.slots.size()) {
                        auto& st = live_telemetry_.slots[sidx];
                        st.phase = SlotPhase::Decode;
                        st.prefill_done_tokens = req->prompt.size();
                        st.prefill_ms = req->result.stats.prefill_ms;
                        st.decoded_tokens = 0;
                        st.current_tok_per_sec = 0.0;
                    }
                    if (sidx < slot_t_after_prefill_.size()) slot_t_after_prefill_[sidx] = std::chrono::steady_clock::time_point{};
                }
                if (prof_decode && sl.prof_steps > 0) {
            if (sl.prof_in_verify_step) {
                sl.prof_verify_cpu_ms += std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - sl.prof_verify_t0)
                                             .count();
                sl.prof_in_verify_step = false;
            }
            const double steps_d = static_cast<double>(sl.prof_steps);
            const double total_prof_ms = sl.prof_propose_ms + sl.prof_target_submit_ms +
                                         sl.prof_target_gpu_wait_ms + sl.prof_verify_cpu_ms +
                                         sl.prof_mtp_catchup_ms;
            std::ostringstream poss;
            poss << std::fixed << std::setprecision(2)
                 << "[profile] steps=" << sl.prof_steps
                 << " gen=" << req->result.token_ids.size()
                 << " sub/st=" << (static_cast<double>(sl.prof_tokens_submitted) / steps_d)
                 << " com/st=" << (static_cast<double>(sl.prof_tokens_committed) / steps_d)
                 << " acc=" << sl.prof_accepted << "/" << sl.prof_drafted
                 << " | sum=" << total_prof_ms << "ms (" << (total_prof_ms / steps_d) << "ms/st)"
                 << " | propose=" << sl.prof_propose_ms << "ms (" << (sl.prof_propose_ms / steps_d) << ")"
                 << " | submit=" << sl.prof_target_submit_ms << "ms (" << (sl.prof_target_submit_ms / steps_d) << ")"
                 << " | gpu_wait=" << sl.prof_target_gpu_wait_ms << "ms (" << (sl.prof_target_gpu_wait_ms / steps_d) << ")"
                 << " | verify_cpu=" << sl.prof_verify_cpu_ms << "ms (" << (sl.prof_verify_cpu_ms / steps_d) << ")"
                 << " | mtp_catchup=" << sl.prof_mtp_catchup_ms << "ms (" << (sl.prof_mtp_catchup_ms / steps_d) << ")\n";
            std::cerr << poss.str() << std::flush;
        }

        if (!is_quiet_log() && req->prompt.size() >= 64 &&
            !(req->capture_logits_only && (req->prompt.size() - req->result.stats.cached_prompt_tokens) < 64)) {
                    const size_t new_toks = (req->prompt.size() > req->result.stats.cached_prompt_tokens)
                                                ? (req->prompt.size() - req->result.stats.cached_prompt_tokens)
                                                : 0;
                    const double pf_s = req->result.stats.prefill_ms / 1000.0;
                    const double pf_tps = (pf_s > 0.0 && new_toks > 0) ? (static_cast<double>(new_toks) / pf_s) : 0.0;
                    std::ostringstream oss;
                    oss << "[phollama] prefill done: " << new_toks << " new tok in "
                        << std::fixed << std::setprecision(2) << pf_s << "s ("
                        << std::setprecision(1) << pf_tps << " tok/s) -> decoding...\n";
                    if (is_log_capture_enabled()) {
                        push_engine_log(oss.str());
                    } else {
                        std::cerr << oss.str() << std::flush;
                    }
                }

                if (req->capture_logits_only) {
                    if (!plan.output_batch_indices.empty()) {
                        const int32_t bidx = plan.output_batch_indices.front();
                        const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                        if (raw_logits && n_vocab > 0) {
                            req->captured_logits.assign(raw_logits, raw_logits + n_vocab);
                        }
                    }
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    req->result.finish_reason = "stop";
                    finish_slot(sl, req->captured_logits.empty() ? "Failed to read logits" : "");
                    continue;
                }

                if (req->params.max_tokens == 0) {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    req->result.finish_reason = "length";
                    finish_slot(sl, "");
                    continue;
                }

                // Special case: prompt opened `<think>` with reasoning_budget_tokens == 0 -> emit forced `</think>` first
                if (!sl.forced_tokens.empty() && plan.output_batch_indices.empty()) {
                    int32_t first_forced = sl.forced_tokens.front();
                    sl.forced_tokens.pop_front();
                    safe_sampler_accept(sl.sampler, first_forced);
                    safe_sampler_accept(sl.filter_sampler, first_forced);
                    bool alive = false;
                    {
                        std::lock_guard<std::mutex> lock(sched_mutex_);
                        alive = emit_and_track_token(sl, first_forced, /*is_forced_wrapup=*/true, /*from_prefill=*/true);
                    }
                    if (alive) {
                        sl.t_after_prefill = std::chrono::steady_clock::now();
                        {
                            std::lock_guard<std::mutex> tl(telemetry_mutex_);
                            size_t sidx = static_cast<size_t>(sl.seq_id);
                            if (sidx < live_telemetry_.slots.size()) {
                                auto& st = live_telemetry_.slots[sidx];
                                st.generated_tokens = sl.generated_count;
                                st.decoded_tokens = sl.decoded_count;
                            }
                            if (sidx < slot_t_after_prefill_.size()) slot_t_after_prefill_[sidx] = sl.t_after_prefill;
                        }
                        sl.has_next_token = true;
                        sl.next_token = first_forced;
                    }
                    continue;
                }

                int32_t bidx = plan.output_batch_indices.front();
                const llama_token slot_sup_tid =
                    (has_think_tid && sl.suppress_think_open) ? static_cast<llama_token>(think_tid) : LLAMA_TOKEN_NULL;
                const llama_token slot_sup_close_tid =
                    (has_close_think_tid && sl.think_closed) ? static_cast<llama_token>(close_think_tid) : LLAMA_TOKEN_NULL;
                llama_token next_id = 0;
                if (req->params.temperature <= 0.0f && !has_stateful_filters(req->params)) {
                    const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                    if (raw_logits && n_vocab > 0) {
                        next_id = fast_greedy_argmax(raw_logits, n_vocab, slot_sup_tid, slot_sup_close_tid);
                        llama_sampler_accept(sl.sampler, next_id);
                    } else {
                        next_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                    }
                    if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, next_id);
                } else if (req->params.temperature > 0.0f && sl.filter_sampler &&
                           req->params.top_k > 0) {
                    const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                    compute_sparse_filtered_probs(
                        sl.filter_sampler, raw_logits, n_vocab, req->params, cand_scratch, target_probs_scratch,
                        slot_sup_tid, nullptr, 0, slot_sup_close_tid);
                    if (!target_probs_scratch.empty()) {
                        next_id = sample_from_sparse_weights(target_probs_scratch, sl.spec_rng);
                        llama_sampler_accept(sl.sampler, next_id);
                        llama_sampler_accept(sl.filter_sampler, next_id);
                    } else {
                        next_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                        llama_sampler_accept(sl.filter_sampler, next_id);
                    }
                } else {
                    next_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                    if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, next_id);
                }

                bool alive = false;
                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    alive = emit_and_track_token(sl, next_id, /*is_forced_wrapup=*/false, /*from_prefill=*/true);
                }
                if (alive) {
                    sl.t_after_prefill = std::chrono::steady_clock::now();
                    {
                        std::lock_guard<std::mutex> tl(telemetry_mutex_);
                        size_t sidx = static_cast<size_t>(sl.seq_id);
                        if (sidx < live_telemetry_.slots.size()) {
                            auto& st = live_telemetry_.slots[sidx];
                            st.generated_tokens = sl.generated_count;
                            st.decoded_tokens = sl.decoded_count;
                        }
                        if (sidx < slot_t_after_prefill_.size()) slot_t_after_prefill_[sidx] = sl.t_after_prefill;
                    }
                    sl.has_next_token = true;
                    sl.next_token = next_id;
                    if (req->params.enable_soft_thinking && sl.in_think && !sl.think_closed &&
                        !sl.soft_thinking_converged && sl.forced_tokens.empty()) {
                        const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                        prepare_soft_thinking_step(sl, raw_logits, n_vocab, next_id);
                    }
                    prefetch_ple_for_slot_next_token(sl);
                }
                continue;
            }

            if (plan.kind == StepKind::SoftThinkingDecode) {
                sl.has_next_soft_embd = false;
                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    ++sl.n_pos;
                    if (opts_.enable_prefix_cache) {
                        sl.cached_tokens.push_back(plan.submitted_tokens[0]);
                        if (!sl.cached_cell_next_pos.empty()) {
                            sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos));
                        }
                    }
                }
                const int32_t bidx = plan.output_batch_indices.front();
                const llama_token slot_sup_tid =
                    (has_think_tid && sl.suppress_think_open) ? static_cast<llama_token>(think_tid) : LLAMA_TOKEN_NULL;
                const llama_token slot_sup_close_tid =
                    (has_close_think_tid && sl.think_closed) ? static_cast<llama_token>(close_think_tid) : LLAMA_TOKEN_NULL;
                const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                llama_token next_id = 0;
                if (req->params.temperature <= 0.0f && !has_stateful_filters(req->params)) {
                    if (raw_logits && n_vocab > 0) {
                        next_id = fast_greedy_argmax(raw_logits, n_vocab, slot_sup_tid, slot_sup_close_tid);
                        llama_sampler_accept(sl.sampler, next_id);
                    } else {
                        next_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                    }
                    if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, next_id);
                } else {
                    next_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                    if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, next_id);
                }
                bool alive = false;
                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    alive = emit_and_track_token(sl, next_id, /*is_forced_wrapup=*/false);
                }
                if (alive) {
                    sl.has_next_token = true;
                    sl.next_token = next_id;
                    if (sl.forced_tokens.empty()) {
                        prepare_soft_thinking_step(sl, raw_logits, n_vocab, next_id);
                    }
                    prefetch_ple_for_slot_next_token(sl);
                }
                if (sl.req) {
                    std::lock_guard<std::mutex> tl(telemetry_mutex_);
                    size_t sidx = static_cast<size_t>(sl.seq_id);
                    if (sidx < live_telemetry_.slots.size()) {
                        auto& st = live_telemetry_.slots[sidx];
                        st.n_pos = sl.n_pos;
                        st.generated_tokens = sl.generated_count;
                        st.decoded_tokens = sl.decoded_count;
                        st.thinking_tokens = sl.thinking_tokens;
                    }
                }
                continue;
            }

            if (plan.kind == StepKind::ForcedWrapup) {
                // `submitted_tokens[0]` was `sl.next_token` (already emitted previously);
                // `submitted_tokens[1..]` are forced wrap-up tokens that now enter KV cache & stream!
                sl.mtp_step0_cached = false;
                sl.mtp_prop0_ready = false;
                if (!sl.mtp_deferred_toks.empty()) {
                    if (mtp_ctx_ && mtp_batch && sl.mtp_kv_synced) {
                        mtp_catchup_tokens(
                            sl, mtp_batch,
                            sl.mtp_deferred_toks.data(),
                            sl.mtp_deferred_toks.size(),
                            sl.mtp_deferred_start_pos,
                            sl.mtp_deferred_h.data(),
                            false,
                            0);
                    }
                    sl.mtp_deferred_toks.clear();
                    sl.mtp_deferred_h.clear();
                }
                if (mtp_ctx_ && mtp_batch && sl.mtp_kv_synced &&
                    gather_h_rows(plan.submitted_batch_indices, plan.submitted_tokens.size())) {
                    mtp_catchup_tokens(sl, mtp_batch, plan.submitted_tokens.data(),
                                       plan.submitted_tokens.size(), plan.step_start_pos, h_rows_scratch.data());
                }
                bool alive = true;
                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    sl.n_pos = plan.step_start_pos + 1;
                    if (opts_.enable_prefix_cache && !plan.submitted_tokens.empty()) {
                        sl.cached_tokens.push_back(plan.submitted_tokens[0]);
                        if (!sl.cached_cell_next_pos.empty()) {
                            sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos));
                        }
                    }
                    for (size_t k = 1; k < plan.submitted_tokens.size(); ++k) {
                        const bool is_sil = (k < plan.submitted_is_silent.size() && plan.submitted_is_silent[k] != 0);
                        llama_token ftok = static_cast<llama_token>(plan.submitted_tokens[k]);
                        if (opts_.enable_prefix_cache) {
                            sl.cached_tokens.push_back(plan.submitted_tokens[k]);
                            if (!sl.cached_cell_next_pos.empty()) {
                                sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos + 1));
                            }
                        }
                        if (is_sil) {
                            // F6: silent diagnostic hint enters KV only; do not emit or advance sampler.
                            ++sl.n_pos;
                            continue;
                        }
                        safe_sampler_accept(sl.sampler, ftok);
                        safe_sampler_accept(sl.filter_sampler, ftok);
                        alive = emit_and_track_token(sl, ftok, /*is_forced_wrapup=*/true);
                        ++sl.n_pos;
                        if (!alive) break;
                    }
                }
                const bool keep_draft_prefix_wrapup =
                    alive || (opts_.enable_prefix_cache && req && req->error_msg.empty());
                if (keep_draft_prefix_wrapup && draft_is_dflash_family_ && draft_ctx_ && draft_batch &&
                    sl.dspark_synced && !plan.submitted_tokens.empty()) {
                    if (dspark_inject_rows(sl, draft_batch, plan.submitted_batch_indices.data(),
                                           plan.step_start_pos, plan.submitted_tokens.size())) {
                        if (sl.draft_cached_tokens.size() > plan.step_start_pos) {
                            sl.draft_cached_tokens.resize(plan.step_start_pos);
                        }
                        sl.draft_cached_tokens.insert(sl.draft_cached_tokens.end(),
                                                      plan.submitted_tokens.begin(),
                                                      plan.submitted_tokens.end());
                    } else {
                        sl.dspark_synced = false;
                    }
                }
                if (!alive) continue;

                if (!plan.output_batch_indices.empty()) {
                    // Reset penalty ring buffers at the forced `</think>` -> answer boundary so
                    // scratchpad and wrap-up tokens do not penalize the final answer tokens.
                    if (sl.think_closed && !sl.penalties_reset_after_think) {
                        sl.penalties_reset_after_think = true;
                        reset_penalty_samplers(sl.sampler);
                        reset_penalty_samplers(sl.filter_sampler);
                    }
                    // All forced tokens finished in this batch; sample the next token!
                    int32_t bidx = plan.output_batch_indices.back();
                    llama_token next_id = 0;
                    if (sl.one_shot_banned_token >= 0) {
                        const llama_token ban = static_cast<llama_token>(sl.one_shot_banned_token);
                        sl.one_shot_banned_token = -1;
                        const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                        if (raw_logits && n_vocab > 1) {
                            std::vector<llama_token_data> cands(static_cast<size_t>(n_vocab));
                            for (int32_t v = 0; v < n_vocab; ++v) {
                                cands[static_cast<size_t>(v)] = {v, raw_logits[v], 0.0f};
                            }
                            if (ban >= 0 && ban < n_vocab) {
                                cands[static_cast<size_t>(ban)].logit = -std::numeric_limits<float>::infinity();
                            }
                            llama_token_data_array cur_p{cands.data(), cands.size(), -1, false};
                            llama_sampler_apply(sl.sampler, &cur_p);
                            next_id = (cur_p.selected >= 0 && static_cast<size_t>(cur_p.selected) < cur_p.size)
                                          ? cur_p.data[cur_p.selected].id
                                          : fast_greedy_argmax(raw_logits, n_vocab, ban);
                            safe_sampler_accept(sl.sampler, next_id);
                            safe_sampler_accept(sl.filter_sampler, next_id);
                        } else {
                            next_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                            safe_sampler_accept(sl.filter_sampler, next_id);
                        }
                    } else {
                        next_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                        safe_sampler_accept(sl.filter_sampler, next_id);
                    }
                    bool still_alive = false;
                    {
                        std::lock_guard<std::mutex> lock(sched_mutex_);
                        still_alive = emit_and_track_token(sl, next_id, /*is_forced_wrapup=*/false);
                    }
                    if (still_alive) {
                        sl.has_next_token = true;
                        sl.next_token = next_id;
                        prefetch_ple_for_slot_next_token(sl);
                    }
                } else if (!sl.forced_tokens.empty()) {
                    // Continue feeding remaining forced tokens in next batch
                    int32_t next_forced = sl.forced_tokens.front();
                    sl.forced_tokens.pop_front();
                    uint8_t is_sil = 0;
                    if (!sl.forced_is_silent.empty()) { is_sil = sl.forced_is_silent.front(); sl.forced_is_silent.pop_front(); }
                    if (!sl.forced_is_interjection.empty()) sl.forced_is_interjection.pop_front();
                    if (is_sil) {
                        sl.has_next_token = true;
                        sl.next_token = next_forced;
                        sl.next_token_is_silent = true;
                    } else {
                        safe_sampler_accept(sl.sampler, next_forced);
                        safe_sampler_accept(sl.filter_sampler, next_forced);
                        bool still_alive = false;
                        {
                            std::lock_guard<std::mutex> lock(sched_mutex_);
                            still_alive = emit_and_track_token(sl, next_forced, /*is_forced_wrapup=*/true);
                        }
                        if (still_alive) {
                            sl.has_next_token = true;
                            sl.next_token = next_forced;
                            prefetch_ple_for_slot_next_token(sl);
                        }
                    }
                }
                if (sl.req) {
                    std::lock_guard<std::mutex> tl(telemetry_mutex_);
                    size_t sidx = static_cast<size_t>(sl.seq_id);
                    if (sidx < live_telemetry_.slots.size()) {
                        auto& st = live_telemetry_.slots[sidx];
                        st.n_pos = sl.n_pos;
                        st.generated_tokens = sl.generated_count;
                        st.decoded_tokens = sl.decoded_count;
                        st.thinking_tokens = sl.thinking_tokens;
                        if (sl.t_after_prefill != std::chrono::steady_clock::time_point{}) {
                            double dms = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - sl.t_after_prefill)
                                             .count();
                            st.decode_ms = dms;
                            if (dms > 1.0 && sl.decoded_count > 0) {
                                st.current_tok_per_sec = static_cast<double>(sl.decoded_count) * 1000.0 / dms;
                                live_telemetry_.last_decode_tps = st.current_tok_per_sec;
                            }
                        }
                    }
                }
                continue;
            }

            // StepKind::DecodeVerify (handles both m == 0 single-token decode and m > 0 speculative verification)
            if (prof_decode) {
                sl.prof_in_verify_step = true;
                sl.prof_verify_t0 = std::chrono::steady_clock::now();
            }
            const size_t m = plan.drafts.size();
            size_t accepted_in_step = 0;
            size_t committed_count = 1;
            std::array<int32_t, 16> tree_accepted_nodes{};
            size_t tree_accepted_len = 0;
            {
                // `plan.submitted_tokens[0]` (`sl.next_token`) is unconditionally committed at `sl.n_pos`
                std::lock_guard<std::mutex> lock(sched_mutex_);
                ++sl.n_pos;
                if (opts_.enable_prefix_cache) {
                    sl.cached_tokens.push_back(plan.submitted_tokens[0]);
                    if (!sl.cached_cell_next_pos.empty()) {
                        sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos));
                    }
                }
            }

            if (plan.is_tree_verify) {
                // Multi-branch SpecInfer verification over pre-order DFS speculative tree (Property 6).
                const int32_t total_nodes = static_cast<int32_t>(1 + m);
                tree_accepted_nodes[tree_accepted_len++] = 0;
                int32_t cur_u = 0;
                std::array<int32_t, 16> children{};
                std::array<llama_token, 16> child_tids{};
                bool alive = true;
                bool interrupt_drafts = false;

                while (alive && !interrupt_drafts) {
                    size_t n_ch = 0;
                    for (int32_t c = cur_u + 1; c < total_nodes && n_ch < children.size(); ++c) {
                        if (plan.tree_parents[static_cast<size_t>(c)] == cur_u) {
                            children[n_ch] = c;
                            ++n_ch;
                        }
                    }
                    if (n_ch > 1) {
                        std::sort(children.begin(), children.begin() + static_cast<ptrdiff_t>(n_ch),
                                  [&plan](int32_t a, int32_t b) {
                                      const DraftProposal& da = plan.drafts[static_cast<size_t>(a - 1)];
                                      const DraftProposal& db = plan.drafts[static_cast<size_t>(b - 1)];
                                      if (da.sibling_round != db.sibling_round) {
                                          return da.sibling_round < db.sibling_round;
                                      }
                                      return da.q_selected > db.q_selected;
                                  });
                    }
                    for (size_t ci = 0; ci < n_ch; ++ci) {
                        child_tids[ci] = static_cast<llama_token>(plan.submitted_tokens[static_cast<size_t>(children[ci])]);
                    }

                    const int32_t bidx = plan.output_batch_indices[static_cast<size_t>(cur_u)];
                    const llama_token slot_sup_tid =
                        (has_think_tid && sl.suppress_think_open) ? static_cast<llama_token>(think_tid) : LLAMA_TOKEN_NULL;
                    const llama_token slot_sup_close_tid =
                        (has_close_think_tid && sl.think_closed) ? static_cast<llama_token>(close_think_tid) : LLAMA_TOKEN_NULL;

                    if (n_ch == 0) {
                        // Leaf node reached: sample 1 bonus token
                        llama_token bonus_id = 0;
                        if (req->params.temperature <= 0.0f && !has_stateful_filters(req->params)) {
                            const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                            if (raw_logits && n_vocab > 0) {
                                bonus_id = fast_greedy_argmax(raw_logits, n_vocab, slot_sup_tid, slot_sup_close_tid);
                                llama_sampler_accept(sl.sampler, bonus_id);
                            } else {
                                bonus_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                            }
                            if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, bonus_id);
                        } else if (req->params.temperature > 0.0f && sl.filter_sampler && req->params.top_k > 0) {
                            const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                            compute_sparse_filtered_probs(
                                sl.filter_sampler, raw_logits, n_vocab, req->params, cand_scratch, target_probs_scratch,
                                slot_sup_tid, nullptr, 0, slot_sup_close_tid);
                            if (!target_probs_scratch.empty()) {
                                bonus_id = sample_from_sparse_weights(target_probs_scratch, sl.spec_rng);
                                llama_sampler_accept(sl.sampler, bonus_id);
                                llama_sampler_accept(sl.filter_sampler, bonus_id);
                            } else {
                                bonus_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                                llama_sampler_accept(sl.filter_sampler, bonus_id);
                            }
                        } else {
                            bonus_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                            if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, bonus_id);
                        }
                        {
                            std::lock_guard<std::mutex> lock(sched_mutex_);
                            alive = emit_and_track_token(sl, bonus_id, /*is_forced_wrapup=*/false);
                        }
                        if (alive) {
                            sl.has_next_token = true;
                            sl.next_token = bonus_id;
                        }
                        if (prof_decode) {
                            ++sl.prof_tokens_committed;
                        }
                        break;
                    }

                    if (req->params.temperature <= 0.0f || !sl.filter_sampler) {
                        llama_token target_tok = 0;
                        if (!has_stateful_filters(req->params)) {
                            const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                            if (raw_logits && n_vocab > 0) {
                                target_tok = fast_greedy_argmax(raw_logits, n_vocab, slot_sup_tid, slot_sup_close_tid);
                                llama_sampler_accept(sl.sampler, target_tok);
                            } else {
                                target_tok = llama_sampler_sample(sl.sampler, ctx_, bidx);
                            }
                            if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, target_tok);
                        } else {
                            target_tok = llama_sampler_sample(sl.sampler, ctx_, bidx);
                            if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, target_tok);
                        }
                        int32_t c_win = -1;
                        for (size_t ci = 0; ci < n_ch; ++ci) {
                            if (child_tids[ci] == target_tok) {
                                c_win = children[ci];
                                break;
                            }
                        }
                        if (c_win >= 0) {
                            ++accepted_in_step;
                            {
                                std::lock_guard<std::mutex> lock(sched_mutex_);
                                ++req->result.stats.accepted_draft_tokens;
                                if (prof_decode) ++sl.prof_accepted;
                                alive = emit_and_track_token(sl, target_tok, /*is_forced_wrapup=*/false);
                                interrupt_drafts =
                                    !sl.forced_tokens.empty() ||
                                    (!sl.think_closed && req->params.live_control &&
                                     req->params.live_control->has_pending()) ||
                                    (req->params.rewind_control &&
                                     req->params.rewind_control->has_pending_rewind.load(std::memory_order_acquire));
                                if (alive && !interrupt_drafts) {
                                    ++sl.n_pos;
                                    ++committed_count;
                                    tree_accepted_nodes[tree_accepted_len++] = c_win;
                                    if (prof_decode) ++sl.prof_tokens_committed;
                                    if (opts_.enable_prefix_cache) {
                                        sl.cached_tokens.push_back(static_cast<uint32_t>(target_tok));
                                        if (!sl.cached_cell_next_pos.empty()) {
                                            sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos));
                                        }
                                    }
                                }
                            }
                            if (!alive) break;
                            if (interrupt_drafts) {
                                sl.has_next_token = true;
                                sl.next_token = target_tok;
                                break;
                            }
                            cur_u = c_win;
                            continue;
                        } else {
                            {
                                std::lock_guard<std::mutex> lock(sched_mutex_);
                                alive = emit_and_track_token(sl, target_tok, /*is_forced_wrapup=*/false);
                            }
                            if (alive) {
                                sl.has_next_token = true;
                                sl.next_token = target_tok;
                            }
                            if (prof_decode) ++sl.prof_tokens_committed;
                            break;
                        }
                    } else {
                        // Exact sequential multi-round SpecInfer (stochastic Leviathan-Chen & point-mass, TV = 0).
                        const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                        compute_sparse_filtered_probs(
                            sl.filter_sampler, raw_logits, n_vocab, req->params, cand_scratch,
                            target_probs_scratch, slot_sup_tid, child_tids.data(), n_ch, slot_sup_close_tid);

                        std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                        int32_t c_win = -1;
                        llama_token win_tok = 0;
                        for (size_t ci = 0; ci < n_ch; ++ci) {
                            if (target_probs_scratch.empty()) break;
                            const DraftProposal& cprop = plan.drafts[static_cast<size_t>(children[ci] - 1)];
                            const llama_token ctok = child_tids[ci];
                            const float p_c = lookup_sparse_prob(target_probs_scratch, ctok);
                            if (cprop.is_point_mass) {
                                if (p_c > 0.0f) {
                                    const float u = udist(sl.spec_rng);
                                    if (u < std::min(1.0f, p_c)) {
                                        c_win = children[ci];
                                        win_tok = ctok;
                                        break;
                                    }
                                    double rem_sum = 0.0;
                                    for (auto& tp : target_probs_scratch) {
                                        if (tp.id == ctok) {
                                            tp.p = 0.0f;
                                        } else if (tp.p > 0.0f) {
                                            rem_sum += static_cast<double>(tp.p);
                                        }
                                    }
                                    if (rem_sum <= 1e-12) {
                                        target_probs_scratch.clear();
                                        break;
                                    }
                                    const float inv_rem = static_cast<float>(1.0 / rem_sum);
                                    for (auto& tp : target_probs_scratch) {
                                        if (tp.p > 0.0f) {
                                            tp.p *= inv_rem;
                                        }
                                    }
                                }
                            } else {
                                const float q_c = cprop.q_selected;
                                const bool acc = (p_c > 0.0f) &&
                                                 (q_c <= 0.0f || udist(sl.spec_rng) <= std::min(1.0f, p_c / q_c));
                                if (acc) {
                                    c_win = children[ci];
                                    win_tok = ctok;
                                    break;
                                }
                                size_t qj = 0;
                                const size_t qn = cprop.q_probs.size();
                                double rem_sum = 0.0;
                                size_t out_w = 0;
                                for (size_t ti = 0; ti < target_probs_scratch.size(); ++ti) {
                                    const int32_t tid = target_probs_scratch[ti].id;
                                    while (qj < qn && cprop.q_probs[qj].id < tid) {
                                        ++qj;
                                    }
                                    const float qv = (qj < qn && cprop.q_probs[qj].id == tid)
                                                         ? cprop.q_probs[qj].p
                                                         : 0.0f;
                                    const float w = std::max(0.0f, target_probs_scratch[ti].p - qv);
                                    if (w > 0.0f) {
                                        target_probs_scratch[out_w++] = {tid, w};
                                        rem_sum += static_cast<double>(w);
                                    }
                                }
                                target_probs_scratch.resize(out_w);
                                if (rem_sum <= 1e-12) {
                                    target_probs_scratch.clear();
                                    break;
                                }
                                const float inv_rem = static_cast<float>(1.0 / rem_sum);
                                for (auto& tp : target_probs_scratch) {
                                    tp.p *= inv_rem;
                                }
                            }
                        }

                        if (c_win >= 0) {
                            llama_sampler_accept(sl.sampler, win_tok);
                            llama_sampler_accept(sl.filter_sampler, win_tok);
                            ++accepted_in_step;
                            {
                                std::lock_guard<std::mutex> lock(sched_mutex_);
                                ++req->result.stats.accepted_draft_tokens;
                                if (prof_decode) ++sl.prof_accepted;
                                alive = emit_and_track_token(sl, win_tok, /*is_forced_wrapup=*/false);
                                interrupt_drafts =
                                    !sl.forced_tokens.empty() ||
                                    (!sl.think_closed && req->params.live_control &&
                                     req->params.live_control->has_pending()) ||
                                    (req->params.rewind_control &&
                                     req->params.rewind_control->has_pending_rewind.load(std::memory_order_acquire));
                                if (alive && !interrupt_drafts) {
                                    ++sl.n_pos;
                                    ++committed_count;
                                    tree_accepted_nodes[tree_accepted_len++] = c_win;
                                    if (prof_decode) ++sl.prof_tokens_committed;
                                    if (opts_.enable_prefix_cache) {
                                        sl.cached_tokens.push_back(static_cast<uint32_t>(win_tok));
                                        if (!sl.cached_cell_next_pos.empty()) {
                                            sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos));
                                        }
                                    }
                                }
                            }
                            if (!alive) break;
                            if (interrupt_drafts) {
                                sl.has_next_token = true;
                                sl.next_token = win_tok;
                                break;
                            }
                            cur_u = c_win;
                            continue;
                        } else {
                            llama_token res_tok = 0;
                            if (!target_probs_scratch.empty()) {
                                res_tok = sample_from_sparse_weights(target_probs_scratch, sl.spec_rng);
                                llama_sampler_accept(sl.sampler, res_tok);
                            } else {
                                res_tok = llama_sampler_sample(sl.sampler, ctx_, bidx);
                            }
                            llama_sampler_accept(sl.filter_sampler, res_tok);
                            {
                                std::lock_guard<std::mutex> lock(sched_mutex_);
                                alive = emit_and_track_token(sl, res_tok, /*is_forced_wrapup=*/false);
                            }
                            if (alive) {
                                sl.has_next_token = true;
                                sl.next_token = res_tok;
                            }
                            if (prof_decode) ++sl.prof_tokens_committed;
                            break;
                        }
                    }
                }

                {
                    std::lock_guard<std::mutex> lock(sched_mutex_);
                    if (!llama_commit_verify_tree_path(
                            ctx_, sl.seq_id, static_cast<llama_pos>(plan.step_start_pos),
                            tree_accepted_nodes.data(), static_cast<int32_t>(tree_accepted_len))) {
                        llama_set_verify_tree_parents(ctx_, nullptr, 0);
                        llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
                    }
                }
            } else for (size_t k = 0; k <= m; ++k) {
                int32_t bidx = plan.output_batch_indices[k];
                const llama_token slot_sup_tid =
                    (has_think_tid && sl.suppress_think_open) ? static_cast<llama_token>(think_tid) : LLAMA_TOKEN_NULL;
                const llama_token slot_sup_close_tid =
                    (has_close_think_tid && sl.think_closed) ? static_cast<llama_token>(close_think_tid) : LLAMA_TOKEN_NULL;

                if (k == m) {
                    // Either m == 0 (standard decode) or ALL m drafts matched -> sample 1 bonus token!
                    llama_token bonus_id = 0;
                    if (req->params.temperature <= 0.0f && !has_stateful_filters(req->params)) {
                        const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                        if (raw_logits && n_vocab > 0) {
                            bonus_id = fast_greedy_argmax(raw_logits, n_vocab, slot_sup_tid, slot_sup_close_tid);
                            llama_sampler_accept(sl.sampler, bonus_id);
                        } else {
                            bonus_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                        }
                        if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, bonus_id);
                    } else if (req->params.temperature > 0.0f && sl.filter_sampler &&
                               req->params.top_k > 0) {
                        const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                        compute_sparse_filtered_probs(
                            sl.filter_sampler, raw_logits, n_vocab, req->params, cand_scratch, target_probs_scratch,
                            slot_sup_tid, nullptr, 0, slot_sup_close_tid);
                        if (!target_probs_scratch.empty()) {
                            bonus_id = sample_from_sparse_weights(target_probs_scratch, sl.spec_rng);
                            llama_sampler_accept(sl.sampler, bonus_id);
                            llama_sampler_accept(sl.filter_sampler, bonus_id);
                        } else {
                            bonus_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                            llama_sampler_accept(sl.filter_sampler, bonus_id);
                        }
                    } else {
                        bonus_id = llama_sampler_sample(sl.sampler, ctx_, bidx);
                        if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, bonus_id);
                    }
                    bool alive = false;
                    {
                        std::lock_guard<std::mutex> lock(sched_mutex_);
                        alive = emit_and_track_token(sl, bonus_id, /*is_forced_wrapup=*/false);
                    }
                    if (alive) {
                        sl.has_next_token = true;
                        sl.next_token = bonus_id;
                        if (req->params.enable_soft_thinking && sl.in_think && !sl.think_closed &&
                            !sl.soft_thinking_converged && sl.forced_tokens.empty()) {
                            const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                            prepare_soft_thinking_step(sl, raw_logits, n_vocab, bonus_id);
                        }
                    }
                    if (prof_decode) {
                        ++sl.prof_tokens_committed;
                    }
                    break;
                }

                // Verify draft token k (`plan.drafts[k]`) against target logits at `bidx`
                const DraftProposal& draft = plan.drafts[k];
                const llama_token draft_tok = draft.token;

                if (req->params.temperature <= 0.0f || !sl.filter_sampler) {
                    // Exact Greedy + Penalties + GBNF Verification
                    llama_token target_tok = 0;
                    if (!has_stateful_filters(req->params)) {
                        const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                        if (raw_logits && n_vocab > 0) {
                            target_tok = fast_greedy_argmax(raw_logits, n_vocab, slot_sup_tid, slot_sup_close_tid);
                            llama_sampler_accept(sl.sampler, target_tok);
                        } else {
                            target_tok = llama_sampler_sample(sl.sampler, ctx_, bidx);
                        }
                        if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, target_tok);
                    } else {
                        target_tok = llama_sampler_sample(sl.sampler, ctx_, bidx);
                        if (sl.filter_sampler) llama_sampler_accept(sl.filter_sampler, target_tok);
                    }
                    if (target_tok == draft_tok) {
                        ++accepted_in_step;
                        bool alive = false;
                        bool interrupt_drafts = false;
                        {
                            std::lock_guard<std::mutex> lock(sched_mutex_);
                            ++req->result.stats.accepted_draft_tokens;
                            if (prof_decode) {
                                ++sl.prof_accepted;
                            }
                            alive = emit_and_track_token(sl, target_tok, /*is_forced_wrapup=*/false);
                            interrupt_drafts =
                                !sl.forced_tokens.empty() ||
                                (!sl.think_closed && req->params.live_control &&
                                 req->params.live_control->has_pending()) ||
                                (req->params.rewind_control &&
                                 req->params.rewind_control->has_pending_rewind.load(std::memory_order_acquire));
                            if (alive && !interrupt_drafts) {
                                // Draft token k's KV entry at `sl.n_pos` is valid and will be attended to by k+1
                                ++sl.n_pos;
                                ++committed_count;
                                if (prof_decode) {
                                    ++sl.prof_tokens_committed;
                                }
                                if (opts_.enable_prefix_cache) {
                                    sl.cached_tokens.push_back(static_cast<uint32_t>(draft_tok));
                                    if (!sl.cached_cell_next_pos.empty()) {
                                        sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos));
                                    }
                                }
                            } else if (alive) {
                                // Thinking budget wrap-up or F6 rewind triggered right on `target_tok`:
                                // discard unverified trailing draft KV `[sl.n_pos, -1)` and set `sl.next_token = target_tok`
                                llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
                            }
                        }
                        if (!alive) break;
                        if (interrupt_drafts) {
                            sl.has_next_token = true;
                            sl.next_token = target_tok;
                            break;
                        }
                        continue; // Advance to verify k + 1!
                    } else {
                        // Draft mismatch at k: rollback rejected KV cells `[sl.n_pos, -1)` and emit `target_tok`
                        bool alive = false;
                        {
                            std::lock_guard<std::mutex> lock(sched_mutex_);
                            llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
                            alive = emit_and_track_token(sl, target_tok, /*is_forced_wrapup=*/false);
                        }
                        if (alive) {
                            sl.has_next_token = true;
                            sl.next_token = target_tok;
                        }
                        if (prof_decode) {
                            ++sl.prof_tokens_committed;
                        }
                        break;
                    }
                } else {
                    // Exact Stochastic Speculative Rejection Sampling (Leviathan et al. / Chen et al.)
                    const float* raw_logits = llama_get_logits_ith(ctx_, bidx);
                    compute_sparse_filtered_probs(
                        sl.filter_sampler, raw_logits, n_vocab, req->params, cand_scratch, target_probs_scratch,
                        slot_sup_tid, nullptr, 0, slot_sup_close_tid);

                    const float p_tgt = lookup_sparse_prob(target_probs_scratch, draft_tok);
                    const float q_dft = draft.is_point_mass ? 1.0f : draft.q_selected;

                    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                    float u = udist(sl.spec_rng);
                    bool accept = (p_tgt > 0.0f) && (q_dft <= 0.0f || u <= std::min(1.0f, p_tgt / q_dft));

                    if (accept) {
                        llama_sampler_accept(sl.sampler, draft_tok);
                        llama_sampler_accept(sl.filter_sampler, draft_tok);
                        ++accepted_in_step;
                        bool alive = false;
                        bool interrupt_drafts = false;
                        {
                            std::lock_guard<std::mutex> lock(sched_mutex_);
                            ++req->result.stats.accepted_draft_tokens;
                            if (prof_decode) {
                                ++sl.prof_accepted;
                            }
                            alive = emit_and_track_token(sl, draft_tok, /*is_forced_wrapup=*/false);
                            interrupt_drafts =
                                !sl.forced_tokens.empty() ||
                                (!sl.think_closed && req->params.live_control &&
                                 req->params.live_control->has_pending()) ||
                                (req->params.rewind_control &&
                                 req->params.rewind_control->has_pending_rewind.load(std::memory_order_acquire));
                            if (alive && !interrupt_drafts) {
                                ++sl.n_pos;
                                ++committed_count;
                                if (prof_decode) {
                                    ++sl.prof_tokens_committed;
                                }
                                if (opts_.enable_prefix_cache) {
                                    sl.cached_tokens.push_back(static_cast<uint32_t>(draft_tok));
                                    if (!sl.cached_cell_next_pos.empty()) {
                                        sl.cached_cell_next_pos.push_back(static_cast<int32_t>(sl.n_pos));
                                    }
                                }
                            } else if (alive) {
                                llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
                            }
                        }
                        if (!alive) break;
                        if (interrupt_drafts) {
                            sl.has_next_token = true;
                            sl.next_token = draft_tok;
                            break;
                        }
                        continue;
                    } else {
                        // Form exact sparse residual distribution max(0, P(x) - Q(x))
                        llama_token res_tok = 0;
                        if (!target_probs_scratch.empty()) {
                            res_tok = sample_sparse_residual(
                                target_probs_scratch, draft, residual_weights_scratch, sl.spec_rng);
                            llama_sampler_accept(sl.sampler, res_tok);
                        } else {
                            res_tok = llama_sampler_sample(sl.sampler, ctx_, bidx);
                        }
                        llama_sampler_accept(sl.filter_sampler, res_tok);

                        bool alive = false;
                        {
                            std::lock_guard<std::mutex> lock(sched_mutex_);
                            llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(sl.n_pos), -1);
                            alive = emit_and_track_token(sl, res_tok, /*is_forced_wrapup=*/false);
                        }
                        if (alive) {
                            sl.has_next_token = true;
                            sl.next_token = res_tok;
                        }
                        if (prof_decode) {
                            ++sl.prof_tokens_committed;
                        }
                        break;
                    }
                }
            }

            if (prof_decode && sl.prof_in_verify_step) {
                sl.prof_verify_cpu_ms += std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - sl.prof_verify_t0)
                                             .count();
                sl.prof_in_verify_step = false;
            }
            const auto tm0 = prof_decode ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            const bool is_paused_step = (m == 0) && plan.spec_paused_for_step;
            if (sl.req && sl.has_next_token && !sl.stop_triggered && sl.forced_tokens.empty()) {
                prefetch_ple_for_slot_next_token(sl);
            }
            const bool keep_draft_prefix_verify =
                (sl.req != nullptr) || (opts_.enable_prefix_cache && req && req->error_msg.empty());
            double inject_ms = 0.0;
            if (keep_draft_prefix_verify && draft_is_dflash_family_ && draft_ctx_ && draft_batch &&
                sl.dspark_synced && committed_count > 0) {
                const auto td0 = std::chrono::steady_clock::now();
                bool inj_ok = false;
                if (plan.is_tree_verify && tree_accepted_len > 0) {
                    const size_t n_inj = std::min(committed_count, tree_accepted_len);
                    std::array<int32_t, 16> acc_bidxs{};
                    for (size_t r = 0; r < n_inj; ++r) {
                        acc_bidxs[r] = plan.submitted_batch_indices[static_cast<size_t>(tree_accepted_nodes[r])];
                    }
                    inj_ok = dspark_inject_rows(sl, draft_batch, acc_bidxs.data(), plan.step_start_pos, n_inj);
                    if (inj_ok) {
                        if (sl.draft_cached_tokens.size() > plan.step_start_pos) {
                            sl.draft_cached_tokens.resize(plan.step_start_pos);
                        }
                        for (size_t r = 0; r < n_inj; ++r) {
                            sl.draft_cached_tokens.push_back(
                                plan.submitted_tokens[static_cast<size_t>(tree_accepted_nodes[r])]);
                        }
                    }
                } else {
                    inj_ok = dspark_inject_rows(sl, draft_batch, plan.submitted_batch_indices.data(),
                                                plan.step_start_pos, committed_count);
                    if (inj_ok) {
                        if (sl.draft_cached_tokens.size() > plan.step_start_pos) {
                            sl.draft_cached_tokens.resize(plan.step_start_pos);
                        }
                        sl.draft_cached_tokens.insert(
                            sl.draft_cached_tokens.end(),
                            plan.submitted_tokens.begin(),
                            plan.submitted_tokens.begin() + static_cast<ptrdiff_t>(committed_count));
                    }
                }
                if (!inj_ok) {
                    sl.dspark_synced = false;
                }
                inject_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - td0)
                                .count();
                if (prof_decode) {
                    sl.prof_mtp_catchup_ms += inject_ms;
                }
            }

            if (draft_is_dflash_family_ && sl.req && !sl.stop_triggered && sl.forced_tokens.empty()) {
                const bool moe_verify_io = moe_offload_active_ || llama_has_ext_moe_cache(ctx_);
                // Invariant D1: keep greedy decode (temperature == 0) isolated from wall-clock jitter.
                if (sl.req->params.temperature > 0.0f) {
                    if (m > 0 && sl.dflash_last_propose_ms > 0.0) {
                        sl.dflash_draft_ms_ema = (sl.dflash_draft_ms_ema <= 0.0)
                                                     ? sl.dflash_last_propose_ms
                                                     : (0.80 * sl.dflash_draft_ms_ema + 0.20 * sl.dflash_last_propose_ms);
                    }
                    const double verify_total_ms =
                        (plans.size() > 0 ? (batch_target_ms / static_cast<double>(plans.size())) : batch_target_ms) +
                        inject_ms;
                    const bool skip_cold_tree_obs = plan.is_tree_verify && (sl.dflash_tree_steps < 2u);
                    if (verify_total_ms > 0.0 && !skip_cold_tree_obs) {
                        const bool io_heavy = moe_verify_io || ple_stream_active_;
                        const double cur_crel = (sl.dflash_c_rel_ema > 0.0)
                                                    ? sl.dflash_c_rel_ema
                                                    : (io_heavy ? 0.18 : 0.055);
                        const double est_t0 = verify_total_ms / (1.0 + cur_crel * static_cast<double>(m));
                        sl.dflash_t0_ms_ema = (sl.dflash_t0_ms_ema <= 0.0)
                                                  ? est_t0
                                                  : (0.82 * sl.dflash_t0_ms_ema + 0.18 * est_t0);
                        const double obs_alpha = plan.is_tree_verify ? 0.25 : 0.15;
                        const double obs_keep = 1.0 - obs_alpha;
                        if (m <= 4u) {
                            const double md = static_cast<double>(m);
                            sl.dflash_obs_low_m = (sl.dflash_obs_low_ms <= 0.0) ? md : (obs_keep * sl.dflash_obs_low_m + obs_alpha * md);
                            sl.dflash_obs_low_ms = (sl.dflash_obs_low_ms <= 0.0) ? verify_total_ms : (obs_keep * sl.dflash_obs_low_ms + obs_alpha * verify_total_ms);
                            if (plan.is_tree_verify) {
                                sl.dflash_b4_last_step = sl.dflash_tree_steps;
                            }
                        } else {
                            const double md = static_cast<double>(m);
                            sl.dflash_obs_high_m = (sl.dflash_obs_high_ms <= 0.0) ? md : (obs_keep * sl.dflash_obs_high_m + obs_alpha * md);
                            sl.dflash_obs_high_ms = (sl.dflash_obs_high_ms <= 0.0) ? verify_total_ms : (obs_keep * sl.dflash_obs_high_ms + obs_alpha * verify_total_ms);
                            if (plan.is_tree_verify) {
                                sl.dflash_b8_last_step = sl.dflash_tree_steps;
                            }
                        }
                        if (sl.dflash_obs_low_ms > 0.0 && sl.dflash_obs_high_ms > 0.0 &&
                            sl.dflash_obs_high_m > sl.dflash_obs_low_m + 0.5) {
                            const double slope = (sl.dflash_obs_high_ms - sl.dflash_obs_low_ms) /
                                                 ((sl.dflash_obs_high_m - sl.dflash_obs_low_m) * std::max(1.0, sl.dflash_t0_ms_ema));
                            const double c_rel_max = io_heavy ? 0.45 : 0.135;
                            sl.dflash_c_rel_ema = std::clamp(slope, 0.035, c_rel_max);
                        }
                    }
                }
                if (m > 0) {
                    if (sl.dflash_cal_steps < 6u) {
                        ++sl.dflash_cal_steps;
                    }
                    const size_t tested_max = std::min<size_t>(m, 16u);
                    for (size_t j = 0; j < tested_max; ++j) {
                        if (j < accepted_in_step) {
                            sl.dflash_depth_acc_ema[j] =
                                std::clamp(0.85 * sl.dflash_depth_acc_ema[j] + 0.15 * 1.0, 0.02, 0.98);
                        } else {
                            sl.dflash_depth_acc_ema[j] =
                                std::clamp(0.85 * sl.dflash_depth_acc_ema[j] + 0.15 * 0.0, 0.02, 0.98);
                            break;
                        }
                    }
                    sl.dflash_last_all_accepted = (accepted_in_step == m) ? 1u : 0u;
                    if (plan.is_tree_verify) {
                        ++sl.dflash_tree_steps;
                        double step_pred = 0.0;
                        double step_pred_head = 0.0;
                        double step_acc_head = 0.0;
                        double step_pred_tail = 0.0;
                        double step_acc_tail = 0.0;
                        std::array<bool, 16> draft_accepted{};
                        for (size_t r = 0; r < tree_accepted_len; ++r) {
                            const int32_t nid = tree_accepted_nodes[r];
                            if (nid >= 1 && static_cast<size_t>(nid - 1) < m && static_cast<size_t>(nid - 1) < 16u) {
                                draft_accepted[static_cast<size_t>(nid - 1)] = true;
                            }
                        }
                        bool has_raw_gain = false;
                        for (size_t d = 0; d < m && d + 1u < 16u; ++d) {
                            if (plan.drafts[d].pred_raw_gain > 0.0f) {
                                has_raw_gain = true;
                                const double g = static_cast<double>(plan.drafts[d].pred_raw_gain);
                                step_pred += g;
                                if (plan.drafts[d].sel_rank >= 1u && plan.drafts[d].sel_rank <= 3u) {
                                    step_pred_head += g;
                                    if (draft_accepted[d]) step_acc_head += 1.0;
                                } else if (plan.drafts[d].sel_rank >= 4u) {
                                    step_pred_tail += g;
                                    if (draft_accepted[d]) step_acc_tail += 1.0;
                                }
                            }
                        }
                        if (!has_raw_gain) {
                            std::array<double, 16> u_prob{};
                            u_prob[0] = 1.0;
                            for (size_t d = 0; d < m && d + 1u < 16u; ++d) {
                                const int32_t par = plan.tree_parents[d + 1u];
                                const double pp = (par >= 0 && par <= static_cast<int32_t>(d)) ? u_prob[static_cast<size_t>(par)] : 0.0;
                                const double qp = std::clamp(static_cast<double>(plan.drafts[d].q_selected), 0.0, 1.0);
                                u_prob[d + 1u] = pp * qp;
                                step_pred += u_prob[d + 1u];
                            }
                        }
                        const double step_acc = static_cast<double>(accepted_in_step);
                        const bool first_tree = (sl.dflash_tree_pred_ema <= 0.0);
                        sl.dflash_tree_pred_ema = first_tree
                                                      ? std::max(0.05, step_pred)
                                                      : (0.85 * sl.dflash_tree_pred_ema + 0.15 * step_pred);
                        sl.dflash_tree_acc_ema = first_tree
                                                     ? step_acc
                                                     : (0.85 * sl.dflash_tree_acc_ema + 0.15 * step_acc);
                        if (step_pred_head > 0.0) {
                            sl.dflash_tree_head_pred_ema = 0.85 * sl.dflash_tree_head_pred_ema + step_pred_head;
                            sl.dflash_tree_head_acc_ema  = 0.85 * sl.dflash_tree_head_acc_ema  + step_acc_head;
                        }
                        if (step_pred_tail > 0.0) {
                            sl.dflash_tree_tail_pred_ema = 0.85 * sl.dflash_tree_tail_pred_ema + step_pred_tail;
                            sl.dflash_tree_tail_acc_ema  = 0.85 * sl.dflash_tree_tail_acc_ema  + step_acc_tail;
                        }
                    }
                } else {
                    sl.dflash_last_all_accepted = 0u;
                }
            }

            if (is_paused_step) {
                if (sl.spec_baseline_probes_left > 0) {
                    --sl.spec_baseline_probes_left;
                } else if (sl.spec_pause_remaining > 0) {
                    --sl.spec_pause_remaining;
                }
                if (sl.req) {
                    const double step_ms = std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - plan.step_t0)
                                               .count();
                    sl.nospec_ema_ms_per_tok = (sl.nospec_ema_ms_per_tok <= 0.0)
                                                   ? step_ms
                                                   : (0.75 * sl.nospec_ema_ms_per_tok + 0.25 * step_ms);
                }
                const bool will_resume_soon =
                    sl.mtp_kv_synced &&
                    (sl.spec_baseline_probes_left > 0 || sl.spec_pause_remaining <= 32u);
                if (sl.req && mtp_ctx_ && mtp_batch && will_resume_soon &&
                    gather_h_rows(plan.submitted_batch_indices, 1)) {
                    if (sl.mtp_deferred_toks.empty()) {
                        if (sl.mtp_step0_cached) {
                            llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(plan.step_start_pos), -1);
                            sl.mtp_pos = plan.step_start_pos;
                            sl.mtp_step0_cached = false;
                            sl.mtp_prop0_ready = false;
                        }
                        sl.mtp_deferred_start_pos = plan.step_start_pos;
                    }
                    sl.mtp_deferred_toks.push_back(plan.submitted_tokens[0]);
                    sl.mtp_deferred_h.insert(sl.mtp_deferred_h.end(),
                                             h_rows_scratch.begin(),
                                             h_rows_scratch.begin() + static_cast<ptrdiff_t>(mtp_n_embd_));
                    if (sl.spec_baseline_probes_left == 0 && sl.spec_pause_remaining == 0 &&
                        sl.has_next_token && !sl.stop_triggered && sl.forced_tokens.empty()) {
                        const bool can_fuse_step0 =
                            sl.req->params.enable_speculative &&
                            (sl.generated_count + 1 < sl.req->params.max_tokens);
                        mtp_catchup_tokens(
                            sl, mtp_batch,
                            sl.mtp_deferred_toks.data(),
                            sl.mtp_deferred_toks.size(),
                            sl.mtp_deferred_start_pos,
                            sl.mtp_deferred_h.data(),
                            can_fuse_step0,
                            sl.next_token);
                        sl.mtp_deferred_toks.clear();
                        sl.mtp_deferred_h.clear();
                        sl.spec_ema_ms_per_tok = 0.0;
                        sl.spec_ema_step_ms = 0.0;
                        sl.spec_ema_toks = 0.0;
                        sl.spec_steps_in_window = 0;
                    }
                } else {
                    sl.mtp_step0_cached = false;
                    sl.mtp_prop0_ready = false;
                    sl.mtp_deferred_toks.clear();
                    sl.mtp_deferred_h.clear();
                    if (sl.spec_pause_remaining > 32u) {
                        sl.mtp_kv_synced = false;
                    }
                }
            } else {
                if (!sl.mtp_deferred_toks.empty()) {
                    if (mtp_ctx_ && mtp_batch && sl.mtp_kv_synced) {
                        mtp_catchup_tokens(
                            sl, mtp_batch,
                            sl.mtp_deferred_toks.data(),
                            sl.mtp_deferred_toks.size(),
                            sl.mtp_deferred_start_pos,
                            sl.mtp_deferred_h.data(),
                            false,
                            0);
                    }
                    sl.mtp_deferred_toks.clear();
                    sl.mtp_deferred_h.clear();
                }
                if (sl.req && mtp_ctx_ && mtp_batch && sl.mtp_kv_synced &&
                    gather_h_rows(plan.submitted_batch_indices, committed_count)) {
                    const bool can_fuse_step0 =
                        sl.has_next_token &&
                        sl.forced_tokens.empty() &&
                        !sl.stop_triggered &&
                        sl.req->params.enable_speculative &&
                        (sl.generated_count + 1 < sl.req->params.max_tokens);
                    if (sl.mtp_step0_cached) {
                        sl.mtp_step0_cached = false;
                        sl.mtp_prop0_ready = false;
                        // step 0 was already processed with (sl.next_token, sl.mtp_pending_h) at plan.step_start_pos
                        if (sl.mtp_pending_h.size() != mtp_n_embd_) {
                            sl.mtp_pending_h.assign(mtp_n_embd_, 0.0f);
                        }
                        std::memcpy(sl.mtp_pending_h.data(),
                                    h_rows_scratch.data(),
                                    static_cast<size_t>(mtp_n_embd_) * sizeof(float));
                        if (committed_count == 1) {
                            llama_memory_seq_rm(mtp_mem, sl.seq_id, static_cast<llama_pos>(plan.step_start_pos + 1), -1);
                            sl.mtp_pos = plan.step_start_pos + 1;
                        } else {
                            mtp_catchup_tokens(
                                sl, mtp_batch,
                                plan.submitted_tokens.data() + 1,
                                committed_count - 1,
                                plan.step_start_pos + 1,
                                h_rows_scratch.data() + static_cast<size_t>(mtp_n_embd_),
                                can_fuse_step0,
                                sl.next_token);
                        }
                    } else {
                        mtp_catchup_tokens(
                            sl, mtp_batch, plan.submitted_tokens.data(),
                            committed_count, plan.step_start_pos, h_rows_scratch.data(),
                            can_fuse_step0,
                            sl.next_token);
                    }
                } else {
                    sl.mtp_step0_cached = false;
                    sl.mtp_prop0_ready = false;
                }

                if (sl.req && plan.spec_enabled_for_step && adaptive_spec_enabled &&
                    sl.req->params.temperature > 0.0f &&
                    !sl.stop_triggered && sl.forced_tokens.empty()) {
                    const double step_ms = std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - plan.step_t0)
                                               .count();
                    if (m > 0) {
                        const double toks_in_step = static_cast<double>(accepted_in_step + 1);
                        const double step_acc = static_cast<double>(accepted_in_step) / static_cast<double>(m);
                        sl.spec_ema_step_ms = (sl.spec_ema_step_ms <= 0.0)
                                                  ? step_ms
                                                  : (0.85 * sl.spec_ema_step_ms + 0.15 * step_ms);
                        sl.spec_ema_toks = (sl.spec_ema_toks <= 0.0)
                                               ? toks_in_step
                                               : (0.85 * sl.spec_ema_toks + 0.15 * toks_in_step);
                        sl.spec_ema_ms_per_tok = sl.spec_ema_step_ms / std::max(1.0, sl.spec_ema_toks);
                        sl.spec_acc_ema = 0.75 * sl.spec_acc_ema + 0.25 * step_acc;
                        ++sl.spec_steps_in_window;
                        if (sl.spec_steps_in_window >= 16u) {
                            if (sl.nospec_ema_ms_per_tok <= 0.0) {
                                if (sl.spec_acc_ema < 0.25) {
                                    sl.spec_baseline_probes_left = 2u;
                                }
                            } else if (sl.spec_ema_ms_per_tok > sl.nospec_ema_ms_per_tok * 1.08) {
                                sl.spec_pause_remaining = std::min<uint32_t>(12u, sl.spec_pause_length);
                                sl.spec_pause_length = 12u;
                                sl.spec_steps_in_window = 0;
                            } else {
                                sl.spec_pause_length = 12u;
                                sl.spec_steps_in_window = 0;
                            }
                        }
                    } else {
                        sl.nospec_ema_ms_per_tok = (sl.nospec_ema_ms_per_tok <= 0.0)
                                                       ? step_ms
                                                       : (0.75 * sl.nospec_ema_ms_per_tok + 0.25 * step_ms);
                    }
                }
            }

            if (prof_decode) {
                sl.prof_mtp_catchup_ms += std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - tm0)
                                              .count();
            }

            if (m > 0 && sl.req) {
                if (accepted_in_step > 0) {
                    sl.ngram_consec_rejects = 0;
                    ++sl.ngram_hit_streak;
                } else if (sl.last_draft_was_pure_ngram) {
                    ++sl.ngram_consec_rejects;
                    sl.ngram_hit_streak = 0;
                }
                uint32_t wanted = effective_wanted_draft(*req);
                if (wanted > 0 && !draft_is_dflash_family_) {
                    const bool mtp_moe_stream = (mtp_ctx_ != nullptr && moe_offload_active_);
                    if (accepted_in_step == m) {
                        sl.adaptive_draft_cap =
                            std::min<uint32_t>(wanted, std::max<uint32_t>(2u, sl.adaptive_draft_cap * 2u));
                    } else if (accepted_in_step > 0) {
                        const uint32_t next_pad =
                            mtp_moe_stream ? 2u : ((req->params.temperature > 0.0f && effective_gpu_layers_ > 0) ? 1u : 2u);
                        sl.adaptive_draft_cap =
                            std::clamp<uint32_t>(static_cast<uint32_t>(accepted_in_step + next_pad), 1u, wanted);
                    } else {
                        sl.adaptive_draft_cap =
                            (effective_gpu_layers_ > 0)
                                ? std::max<uint32_t>(mtp_moe_stream ? 2u : 1u, sl.adaptive_draft_cap / 2u)
                                : 1u;
                    }
                }
            }

            if (sl.req) {
                std::lock_guard<std::mutex> tl(telemetry_mutex_);
                size_t sidx = static_cast<size_t>(sl.seq_id);
                if (sidx < live_telemetry_.slots.size()) {
                    auto& st = live_telemetry_.slots[sidx];
                    st.n_pos = sl.n_pos;
                    st.generated_tokens = sl.generated_count;
                    st.decoded_tokens = sl.decoded_count;
                    st.thinking_tokens = sl.thinking_tokens;
                    st.drafted_tokens = sl.req->result.stats.drafted_tokens;
                    st.accepted_draft_tokens = sl.req->result.stats.accepted_draft_tokens;
                    if (sl.t_after_prefill != std::chrono::steady_clock::time_point{}) {
                        double dms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - sl.t_after_prefill)
                                         .count();
                        st.decode_ms = dms;
                        if (dms > 1.0 && sl.decoded_count > 0) {
                            st.current_tok_per_sec = static_cast<double>(sl.decoded_count) * 1000.0 / dms;
                            live_telemetry_.last_decode_tps = st.current_tok_per_sec;
                        }
                    }
                }
            }
        }
    }
}

std::string LlamaEngine::inspect_report() const {
    size_t radix_cap = 0;
    size_t radix_used = 0;
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        radix_used = radix_entries_.size();
        radix_cap = radix_used + free_radix_seq_ids_.size();
    }

    std::ostringstream oss;
    oss << "Model Name         : " << metadata_.model_name << "\n"
        << "Backend            : llama.cpp (static)\n"
        << "Architecture       : " << metadata_.architecture << "\n"
        << "Format             : " << metadata_.format << "\n"
        << "Quantization       : " << metadata_.quantization << "\n"
        << "Parameters         : " << metadata_.parameter_count << "\n"
        << "Weight Size        : " << format_bytes_human(metadata_.weight_bytes) << "\n"
        << "Vocab Size         : " << metadata_.vocab_size << "\n"
        << "Layers / Embd      : " << n_layer_ << " layers, d_model=" << n_embd_
        << ", heads=" << n_head_ << " (KV=" << n_head_kv_ << ")\n"
        << "Context Window     : " << n_ctx_per_slot_ << " tok/slot x " << n_slots_
        << " parallel slots (total=" << n_ctx_total_ << ", trained=" << n_ctx_train_ << ")\n"
        << "CPU Threads        : " << effective_threads_ << " threads\n"
        << "GPU Offload Layers : " << effective_gpu_layers_
        << (llama_supports_gpu_offload() ? " (Metal/GPU enabled)" : " (CPU only)") << "\n"
        << "MoE Offload        : " << (moe_offload_active_ ? "CPU/RAM expert tiering active" : "standard")
        << (effective_moe_cache_bytes_ > 0
                ? (" + " + format_bytes_human(effective_moe_cache_bytes_) + " GPU hot-expert cache")
                : "")
        << "\n"
        << "Quantization Mode  : moe_quant="
        << (metadata_.extra_details.count("moe_quant") ? metadata_.extra_details.at("moe_quant").as_string_or("none") : std::string("none"))
        << ", dense_quant="
        << (metadata_.extra_details.count("dense_quant") ? metadata_.extra_details.at("dense_quant").as_string_or("none") : std::string("none"))
        << "\n"
        << "MMap / Lazy        : load_mode=" << load_mode_str_ << ", lazy_mode=" << lazy_mode_str_
        << (!mmap_cache_path_.empty()
                ? (std::string(" (cache=") + (mmap_cache_hit_ ? "hit" : "built") + " -> " + mmap_cache_path_ + ")")
                : "")
        << "\n"
        << "Flash Attention    : " << (opts_.flash_attn ? "enabled" : "auto/disabled") << "\n"
        << "KV Cache DType     : K=" << effective_cache_type_k_str_
        << ", V=" << effective_cache_type_v_str_ << "\n"
        << "Radix Prefix Cache : " << (opts_.enable_prefix_cache ? "enabled" : "disabled")
        << " (" << radix_used << "/" << radix_cap << " virtual Radix branches)\n"
        << "Speculative Decode : "
        << (draft_is_dspark_
                ? ("DSpark native (" + std::to_string(dspark_block_size_) + "-token block)")
                : (draft_is_dflash_family_
                       ? (std::string(draft_is_dflash2_ ? "DFlash2 (" : "DFlash (") +
                          std::to_string(dspark_block_size_) + "-token block, " + opts_.draft_model_path + ")")
                       : (draft_ctx_ ? ("draft model (" + opts_.draft_model_path + ")")
                                     : (opts_.spec_ngram ? "N-gram Prompt Lookup" : "on-demand"))))
        << " (max_draft=" << opts_.spec_draft_max << ")\n"
        << "Continuous Batching: " << n_slots_ << " concurrent slots\n"
        << "Vision Projector   : "
#if defined(PHOLLAMA_HAS_MTMD)
        << [&]() -> std::string {
            std::lock_guard<std::mutex> mm_lock(mtmd_mutex_);
            if (mtmd_ctx_) {
                return std::string("enabled (") + (vision_use_gpu_ ? "gpu" : "cpu") + ", " + vision_source_ +
                       (vision_projector_type_.empty() ? "" : (", " + vision_projector_type_)) + ", " +
                       resolved_mmproj_path_ + ")";
            }
            if (vision_available_) {
                return std::string("enabled (lazy, ") + (vision_use_gpu_ ? "gpu" : "cpu") + ", " + vision_source_ +
                       (vision_projector_type_.empty() ? "" : (", " + vision_projector_type_)) + ")";
            }
            return "disabled";
        }()
#else
        << "unavailable (built without libmtmd)"
#endif
        << "\n"
        << "Multi-GPU Layout   : gpus=" << std::max<int32_t>(1, active_gpu_count_)
        << ", split_mode=" << opts_.split_mode
        << (opts_.layer_split_spec.empty() ? "" : (", layer_split=" + opts_.layer_split_spec))
        << (opts_.enable_peer_device ? ", peer_device=on" : "")
        << (opts_.pipeline_windows > 1 ? (", pipeline_windows=" + std::to_string(opts_.pipeline_windows)) : "")
        << (prefill_decode_disaggregated_
                ? (", disaggregated=prefill:GPU" + std::to_string(effective_prefill_gpu_) +
                   "/decode:GPU" + std::to_string(effective_decode_gpu_) +
                   " (xfers=" + std::to_string(prefill_disagg_transfers_) + ")")
                : "")
        << "\n"
        << "MoE Host / Coact   : pinned_host=" << (moe_pinned_host_active_ ? "on" : "off")
        << ", adapt_mid=" << (opts_.moe_adapt_mid ? "on" : "off")
        << ", arena_pin_gib=" << opts_.moe_arena_pin_gib
        << ", prefill_skip_tail=" << effective_prefill_skip_tail_layers(static_cast<int32_t>(opts_.prefill_skip_tail_layers), n_layer_)
        << ", coactivation=" << (coactivation_tracker_ ? ("on (seeded=" + std::to_string(moe_coactivation_seeded_) + ")") : "off")
        << "\n"
        << "KV Spill Store     : " << (kv_spill_store_ ? kv_spill_store_->spill_dir() : "disabled")
        << "\n"
        << "KV Stream / Grow   : streaming=" << (kv_streaming_active_ ? "on" : "off")
        << " (resident=" << kv_resident_layers_actual_ << ", streamed=" << kv_streamed_layers_actual_ << ")"
        << ", grow=" << (kv_grow_enabled_ ? "on" : "off")
        << " (cap=" << n_ctx_total_ << "/" << n_ctx_max_total_ << ", events=" << kv_grow_events_ << ")"
        << ", hadamard_rot=k:" << kv_rot_k_ << "/v:" << kv_rot_v_;
    {
        llama_kv_runtime_stats kvs{};
        if (ctx_ && llama_get_kv_runtime_stats(ctx_, &kvs) && kvs.kv_streaming_enabled) {
            oss << ", vram=" << format_bytes_human(kvs.kv_vram_bytes)
                << ", host=" << format_bytes_human(kvs.kv_host_bytes)
                << ", stage=" << format_bytes_human(kvs.kv_stage_bytes)
                << ", h2d=" << format_bytes_human(kvs.kv_stream_h2d_bytes)
                << ", d2h=" << format_bytes_human(kvs.kv_stream_d2h_bytes);
        }
    }
    if (nvme_kv_store_) {
        const auto vst = nvme_kv_store_->stats();
        oss << "\nVirtual KV (NVMe)  : enabled (" << (kv_virtual_is_qsa_ ? "qsa_paged" : "reversible_kvzip_box")
            << ", quant=" << opts_.kv_virtual_quant
            << ", direct_io=" << (vst.direct_io_active ? "on" : "off")
            << ", nvme=" << format_bytes_human(vst.active_bytes)
            << ", hits=" << vst.refresh_hits << ", misses=" << vst.refresh_misses
            << ", pread_blocks=" << vst.pread_blocks << ")";
    }
    oss << "\n\n";

    size_t head_dim = (n_head_ > 0 && n_embd_ > 0) ? static_cast<size_t>(n_embd_ / n_head_) : 64u;
    size_t n_kv_elems = static_cast<size_t>(std::max<int32_t>(1, n_head_kv_)) * head_dim;
    size_t layers_cnt = static_cast<size_t>(std::max<int32_t>(1, n_layer_));
    size_t row_k = ggml_row_size(static_cast<ggml_type>(effective_type_k_), static_cast<int64_t>(n_kv_elems));
    size_t row_v = ggml_row_size(static_cast<ggml_type>(effective_type_v_), static_cast<int64_t>(n_kv_elems));
    size_t f16_row_kv = 2ULL * ggml_row_size(GGML_TYPE_F16, static_cast<int64_t>(n_kv_elems));

    oss << "Estimated KV-Cache Footprint (per slot, K=" << effective_cache_type_k_str_
        << " / V=" << effective_cache_type_v_str_ << "):\n";
    for (size_t ctx : {2048ULL, 8192ULL, 32768ULL, 131072ULL}) {
        size_t kv = ctx * layers_cnt * (row_k + row_v);
        size_t f16_kv = ctx * layers_cnt * f16_row_kv;
        double ratio = (kv > 0) ? (static_cast<double>(f16_kv) / static_cast<double>(kv)) : 1.0;
        oss << "  Context " << std::setw(7) << ctx << " tok | KV Cache: "
            << std::setw(10) << format_bytes_human(kv)
            << " (" << std::fixed << std::setprecision(2) << ratio << "x vs F16)\n";
    }
    return oss.str();
}

bool LlamaEngine::supports_vision() const {
#if defined(PHOLLAMA_HAS_MTMD)
    std::lock_guard<std::mutex> mm_lock(mtmd_mutex_);
    return (mtmd_ctx_ != nullptr) || vision_available_;
#else
    return false;
#endif
}

#if defined(PHOLLAMA_HAS_MTMD)
mtmd_context* LlamaEngine::ensure_mtmd_ctx() const {
    std::lock_guard<std::mutex> mm_lock(mtmd_mutex_);
    if (mtmd_ctx_) return mtmd_ctx_;
    if (!vision_available_) return nullptr;

    std::string cand_mmproj = lazy_mmproj_path_;
    if (cand_mmproj.empty() && !lazy_vision_model_path_.empty()) {
        const EmbeddedVisionMaterializeResult mres = materialize_embedded_safetensors_mmproj(
            lazy_vision_model_path_, opts_.gguf_cache_dir, opts_.use_gguf_cache, opts_.verbose);
        if (!mres.ok) {
            throw std::runtime_error("Failed to materialize embedded vision weights: " + mres.error);
        }
        cand_mmproj = mres.mmproj_path;
        if (mres.is_ephemeral) {
            ephemeral_mmproj_path_ = mres.mmproj_path;
        }
    }
    if (cand_mmproj.empty()) {
        throw std::runtime_error("No vision projector (mmproj) available for lazy initialization.");
    }

    mtmd_context_params vparams = mtmd_context_params_default();
    vparams.use_gpu = vision_use_gpu_;
    vparams.n_threads = static_cast<int>(std::max<uint32_t>(1u, effective_threads_));
    if (opts_.image_min_tokens > 0) vparams.image_min_tokens = opts_.image_min_tokens;
    if (opts_.image_max_tokens > 0) vparams.image_max_tokens = opts_.image_max_tokens;
    vparams.print_timings = false;
    vparams.warmup = false;

    mtmd_ctx_ = mtmd_init_from_file(cand_mmproj.c_str(), model_, vparams);
    if (!mtmd_ctx_) {
        if (!ephemeral_mmproj_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(ephemeral_mmproj_path_, ec);
            ephemeral_mmproj_path_.clear();
        }
        throw std::runtime_error("Failed to initialize mtmd from '" + cand_mmproj + "'");
    }
    resolved_mmproj_path_ = cand_mmproj;
    return mtmd_ctx_;
}
#endif

GenerationResult LlamaEngine::generate_multimodal(
    const std::string& prompt_text,
    const std::vector<MediaAttachment>& media,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    if (media.empty()) {
        return generate(tokenize(prompt_text, true), params, on_token);
    }
#if !defined(PHOLLAMA_HAS_MTMD)
    throw std::runtime_error("Multimodal vision support is not enabled in this build (libmtmd unavailable).");
#else
    mtmd_context* mctx = ensure_mtmd_ctx();
    if (!mctx) {
        throw std::runtime_error("No vision projector (mmproj) loaded for this model (pass --mmproj or --vision on).");
    }

    const auto t_mm0 = std::chrono::steady_clock::now();

    // Decode media and run ViT/projector encoding outside sched_mutex_ so active
    // continuous-batching slots continue decoding concurrently.
    std::vector<mtmd_bitmap*> bitmaps;
    bitmaps.reserve(media.size());
    struct BitmapGuard {
        std::vector<mtmd_bitmap*>& b;
        ~BitmapGuard() {
            for (auto* p : b) mtmd_bitmap_free(p);
        }
    } bm_guard{bitmaps};

    auto fnv1a_bytes = [](uint64_t h, const void* data, size_t n) -> uint64_t {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    };

    mtmd_helper_init_opt hopt = mtmd_helper_init_opt_default();
    for (const auto& m : media) {
        auto w = mtmd_helper_bitmap_init_from_buf(mctx, m.bytes.data(), m.bytes.size(), false, hopt);
        if (!w.bitmap) {
            throw std::runtime_error("Failed to decode image/media attachment via libmtmd.");
        }
        uint64_t bh = 14695981039346656037ULL;
        const uint32_t nx = mtmd_bitmap_get_nx(w.bitmap);
        const uint32_t ny = mtmd_bitmap_get_ny(w.bitmap);
        bh = fnv1a_bytes(bh, &nx, sizeof(nx));
        bh = fnv1a_bytes(bh, &ny, sizeof(ny));
        bh = fnv1a_bytes(bh, mtmd_bitmap_get_data(w.bitmap), mtmd_bitmap_get_n_bytes(w.bitmap));
        char id_buf[32];
        std::snprintf(id_buf, sizeof(id_buf), "mm_%016llx", static_cast<unsigned long long>(bh));
        mtmd_bitmap_set_id(w.bitmap, id_buf);
        bitmaps.push_back(w.bitmap);
    }

    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    struct ChunksGuard {
        mtmd_input_chunks* c;
        ~ChunksGuard() { mtmd_input_chunks_free(c); }
    } ch_guard{chunks};

    mtmd_input_text inp{};
    inp.text = prompt_text.c_str();
    inp.text_len = prompt_text.size();
    inp.add_special = true;
    inp.parse_special = true;
    int32_t tok_rc = mtmd_tokenize(mctx, chunks, &inp, bitmaps.data(), bitmaps.size());
    if (tok_rc != 0) {
        throw std::runtime_error("mtmd_tokenize failed (rc=" + std::to_string(tok_rc) + ").");
    }

    const int32_t embd_dim = std::max<int32_t>(1, n_embd_inp_);
    const bool use_mrope = mtmd_decode_use_mrope(mctx);
    const size_t n_chunks = mtmd_input_chunks_size(chunks);

    auto req = std::make_shared<ActiveRequest>();
    req->is_multimodal = true;
    int32_t cur_pos = 0;

    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, ci);
        if (!chunk) continue;
        const mtmd_input_chunk_type ctype = mtmd_input_chunk_get_type(chunk);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_toks = 0;
            const llama_token* toks = mtmd_input_chunk_get_tokens_text(chunk, &n_toks);
            if (!toks || n_toks == 0) continue;
            MultimodalSegment seg;
            seg.is_media = false;
            seg.cell_start = req->prompt.size();
            seg.cell_count = n_toks;
            seg.pos_start = cur_pos;
            seg.pos_count = static_cast<int32_t>(n_toks);
            req->prompt.reserve(req->prompt.size() + n_toks);
            for (size_t k = 0; k < n_toks; ++k) {
                req->prompt.push_back(static_cast<uint32_t>(toks[k]));
            }
            cur_pos += seg.pos_count;
            req->mm_segments.push_back(std::move(seg));
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE || ctype == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            const size_t n_toks = mtmd_input_chunk_get_n_tokens(chunk);
            if (n_toks == 0) continue;
            MultimodalSegment seg;
            seg.is_media = true;
            seg.use_non_causal = mtmd_decode_use_non_causal(mctx, chunk);
            seg.cell_start = req->prompt.size();
            seg.cell_count = n_toks;
            seg.pos_start = cur_pos;
            seg.pos_count = static_cast<int32_t>(mtmd_input_chunk_get_n_pos(chunk));
            if (seg.pos_count <= 0) seg.pos_count = static_cast<int32_t>(n_toks);

            {
                std::lock_guard<std::mutex> mm_lock(mtmd_mutex_);
                const int32_t enc_rc = mtmd_encode_chunk(mctx, chunk);
                if (enc_rc != 0) {
                    throw std::runtime_error("mtmd_encode_chunk failed (rc=" + std::to_string(enc_rc) + ").");
                }
                const float* embd = mtmd_get_output_embd(mctx);
                if (!embd) {
                    throw std::runtime_error("mtmd_get_output_embd returned null.");
                }
                const size_t n_floats = n_toks * static_cast<size_t>(embd_dim);
                seg.embd.assign(embd, embd + n_floats);
            }

            seg.pos4.resize(n_toks);
            if (use_mrope && ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                const mtmd_image_tokens* img_toks = mtmd_input_chunk_get_tokens_image(chunk);
                if (!img_toks) {
                    throw std::runtime_error("mtmd_input_chunk_get_tokens_image returned null for M-RoPE image chunk.");
                }
                for (size_t k = 0; k < n_toks; ++k) {
                    const mtmd_decoder_pos dp = mtmd_image_tokens_get_decoder_pos(img_toks, cur_pos, k);
                    seg.pos4[k] = {static_cast<int32_t>(dp.t), static_cast<int32_t>(dp.x),
                                   static_cast<int32_t>(dp.y), static_cast<int32_t>(dp.z)};
                }
            } else {
                for (size_t k = 0; k < n_toks; ++k) {
                    const int32_t p = cur_pos + static_cast<int32_t>(k);
                    seg.pos4[k] = {p, p, p, 0};
                }
            }

            // Build deterministic chunk hash from mtmd chunk id + shape/modality for sentinel keys.
            uint64_t ch_hash = 14695981039346656037ULL;
            const char* cid = mtmd_input_chunk_get_id(chunk);
            if (cid && cid[0] != '\0') {
                ch_hash = fnv1a_bytes(ch_hash, cid, std::strlen(cid));
            }
            const uint32_t ct_u = static_cast<uint32_t>(ctype);
            ch_hash = fnv1a_bytes(ch_hash, &ct_u, sizeof(ct_u));
            ch_hash = fnv1a_bytes(ch_hash, &n_toks, sizeof(n_toks));
            ch_hash = fnv1a_bytes(ch_hash, &seg.pos_count, sizeof(seg.pos_count));
            // Mix embedding bytes when chunk id is absent so distinct images never collide.
            if (!cid || cid[0] == '\0') {
                const size_t sample_bytes = std::min<size_t>(seg.embd.size() * sizeof(float), 4096u);
                ch_hash = fnv1a_bytes(ch_hash, seg.embd.data(), sample_bytes);
            }
            req->prompt.reserve(req->prompt.size() + n_toks);
            for (size_t k = 0; k < n_toks; ++k) {
                req->prompt.push_back(vision_sched::make_media_sentinel(ch_hash, k));
            }
            cur_pos += seg.pos_count;
            req->mm_segments.push_back(std::move(seg));
        }
    }

    if (req->prompt.empty()) {
        throw std::runtime_error("Multimodal prompt tokenized to 0 tokens/embeddings.");
    }
    if (req->prompt.size() >= n_ctx_per_slot_) {
        throw std::runtime_error("Multimodal prompt length (" + std::to_string(req->prompt.size()) +
                                 " cells) must be smaller than per-slot context window (" +
                                 std::to_string(n_ctx_per_slot_) + ")");
    }
    req->total_prompt_pos = cur_pos;
    req->params = params;
    if (!req->params.cancel_flag) {
        req->params.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    }
    req->on_token = on_token;
    req->result.stats.mode = InferenceMode::RecGen;
    req->result.stats.prompt_tokens = req->prompt.size();
    req->result.stats.is_photon = false;
    req->result.stats.backend = "llama.cpp+mtmd";
    req->result.stats.architecture = metadata_.architecture;
    req->result.stats.kv_cache_type_k = effective_cache_type_k_str_;
    req->result.stats.kv_cache_type_v = effective_cache_type_v_str_;

    const double encode_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mm0).count();

    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_ || abort_requested_.load(std::memory_order_acquire)) {
            throw std::runtime_error("LlamaEngine is shutting down");
        }
        if (req->params.cancel_flag->load(std::memory_order_relaxed)) {
            throw std::runtime_error("Client disconnected");
        }
        pending_queue_.push_back(req);
        pending_count_atomic_.store(pending_queue_.size(), std::memory_order_relaxed);
    }
    sched_cv_.notify_one();

    std::unique_lock<std::mutex> rl(req->mtx);
    req->cv.wait(rl, [&req]() { return req->done; });
    if (!req->error_msg.empty()) {
        throw std::runtime_error(req->error_msg);
    }
    req->result.stats.prefill_ms += encode_ms;
    if (encode_ms > 0.0 && !req->capture_logits_only) {
        std::lock_guard<std::mutex> tl(telemetry_mutex_);
        live_telemetry_.last_prefill_ms = req->result.stats.prefill_ms;
    }
    return std::move(req->result);
#endif
}

ImatrixCollectResult LlamaEngine::collect_imatrix_to_gguf(
    const std::string& text,
    const std::string& out_path,
    const std::string& dataset_label,
    int32_t chunk_size,
    int32_t max_chunks) const {
    if (out_path.empty()) {
        throw std::runtime_error("collect_imatrix_to_gguf requires a non-empty output path");
    }
    if (!model_ || !vocab_) {
        throw std::runtime_error("LlamaEngine model is not loaded");
    }
    if (chunk_size < 32) {
        throw std::runtime_error("imatrix chunk_size must be >= 32");
    }
    const std::vector<uint32_t> tokens = tokenize(text, true);
    if (tokens.size() < static_cast<size_t>(chunk_size)) {
        throw std::runtime_error(
            "Calibration text tokenized to " + std::to_string(tokens.size()) +
            " tokens, which is fewer than chunk_size=" + std::to_string(chunk_size));
    }
    const int32_t total_chunks = static_cast<int32_t>(tokens.size() / static_cast<size_t>(chunk_size));
    const int32_t n_chunks = (max_chunks > 0) ? std::min(total_chunks, max_chunks) : total_chunks;
    if (n_chunks < 1) {
        throw std::runtime_error("No full calibration chunks available for imatrix collection");
    }

    struct ImatStat {
        std::vector<float> sum2;
        std::vector<float> sum1;
        std::vector<int64_t> counts;
        bool is_moe = false;
    };
    struct CollectorState {
        std::mutex mtx;
        std::map<std::string, ImatStat> stats;
        std::vector<uint8_t> src1_host;
        std::vector<uint8_t> ids_host;
        bool active = false;
        std::string error;

        static std::string filter_name(const char* raw) {
            if (!raw) return {};
            const char* p = std::strchr(raw, '#');
            if (p) {
                ++p;
                const char* q = std::strchr(p, '#');
                return q ? std::string(p, static_cast<size_t>(q - p)) : std::string(p);
            }
            return std::string(raw);
        }

        static bool cb(struct ggml_tensor* t, bool ask, void* ud) {
            auto* st = static_cast<CollectorState*>(ud);
            if (!st || !st->active || !t) return false;
            const struct ggml_tensor* src0 = t->src[0];
            const struct ggml_tensor* src1 = t->src[1];
            if (!src0 || !src1) return false;

            const std::string wname = filter_name(src0->name);
            if (ask) {
                if (t->op == GGML_OP_MUL_MAT_ID) {
                    if (wname.rfind("moe_cache.", 0) == 0) return false;
                    if (wname.rfind("blk.", 0) != 0) return false;
                    if (src1->type != GGML_TYPE_F32 || !t->src[2]) return false;
                    return true;
                }
                if (t->op != GGML_OP_MUL_MAT) return false;
                if (src1->ne[1] < 16 || src1->type != GGML_TYPE_F32) return false;
                return (wname.rfind("blk.", 0) == 0);
            }

            std::lock_guard<std::mutex> lk(st->mtx);
            if (!st->error.empty()) return true;

            if (src1->buffer == nullptr || src1->nb[0] != sizeof(float)) {
                return true;
            }
            const bool src1_is_host = ggml_backend_buffer_is_host(src1->buffer);
            const uint8_t* src1_ptr = nullptr;
            if (src1_is_host) {
                src1_ptr = static_cast<const uint8_t*>(src1->data);
            } else {
                const size_t nbytes = ggml_nbytes(src1);
                if (st->src1_host.size() < nbytes) st->src1_host.resize(nbytes);
                ggml_backend_tensor_get(src1, st->src1_host.data(), 0, nbytes);
                src1_ptr = st->src1_host.data();
            }

            if (t->op == GGML_OP_MUL_MAT_ID) {
                const struct ggml_tensor* ids = t->src[2];
                if (!ids || ids->buffer == nullptr) return true;
                const bool ids_is_host = ggml_backend_buffer_is_host(ids->buffer);
                const uint8_t* ids_ptr = nullptr;
                if (ids_is_host) {
                    ids_ptr = static_cast<const uint8_t*>(ids->data);
                } else {
                    const size_t nbytes = ggml_nbytes(ids);
                    if (st->ids_host.size() < nbytes) st->ids_host.resize(nbytes);
                    ggml_backend_tensor_get(ids, st->ids_host.data(), 0, nbytes);
                    ids_ptr = st->ids_host.data();
                }

                const int64_t n_as = src0->ne[2];
                const int64_t n_ids = ids->ne[0];
                const int64_t ne0 = src1->ne[0];
                const int64_t n_tokens = src1->ne[2];
                if (n_as <= 0 || ne0 <= 0 || n_tokens <= 0 || ids->ne[1] != n_tokens) return true;

                auto& e = st->stats[wname];
                if (e.sum2.empty()) {
                    e.sum2.assign(static_cast<size_t>(ne0 * n_as), 0.0f);
                    e.sum1.assign(static_cast<size_t>(ne0 * n_as), 0.0f);
                    e.counts.assign(static_cast<size_t>(n_as), 0);
                    e.is_moe = true;
                } else if (e.sum2.size() != static_cast<size_t>(ne0 * n_as) ||
                           e.counts.size() != static_cast<size_t>(n_as)) {
                    st->error = "Inconsistent MoE imatrix shape for " + wname;
                    return true;
                }

                for (int64_t idx = 0; idx < n_ids; ++idx) {
                    for (int64_t row = 0; row < n_tokens; ++row) {
                        const int32_t ex = *reinterpret_cast<const int32_t*>(
                            ids_ptr + row * ids->nb[1] + idx * ids->nb[0]);
                        if (ex < 0 || ex >= n_as) continue;
                        const int64_t i11 = idx % src1->ne[1];
                        const float* x = reinterpret_cast<const float*>(
                            src1_ptr + i11 * src1->nb[1] + row * src1->nb[2]);
                        float* acc2 = e.sum2.data() + static_cast<size_t>(ex) * static_cast<size_t>(ne0);
                        float* acc1 = e.sum1.data() + static_cast<size_t>(ex) * static_cast<size_t>(ne0);
                        e.counts[static_cast<size_t>(ex)] += 1;
                        for (int64_t j = 0; j < ne0; ++j) {
                            const float xv = x[j];
                            if (std::isfinite(xv)) {
                                acc2[j] += xv * xv;
                                acc1[j] += xv;
                            }
                        }
                    }
                }
                return true;
            }

            // Standard GGML_OP_MUL_MAT
            const int64_t ne0 = src1->ne[0];
            const int64_t ne1 = src1->ne[1];
            const int64_t ne2 = src1->ne[2];
            const int64_t ne3 = src1->ne[3];
            if (ne0 <= 0 || ne1 <= 0) return true;

            auto& e = st->stats[wname];
            if (e.sum2.empty()) {
                e.sum2.assign(static_cast<size_t>(ne0), 0.0f);
                e.sum1.assign(static_cast<size_t>(ne0), 0.0f);
                e.counts.assign(1, 0);
                e.is_moe = false;
            } else if (e.sum2.size() != static_cast<size_t>(ne0)) {
                return true;
            }
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        const float* x = reinterpret_cast<const float*>(
                            src1_ptr + i1 * src1->nb[1] + i2 * src1->nb[2] + i3 * src1->nb[3]);
                        e.counts[0] += 1;
                        for (int64_t j = 0; j < ne0; ++j) {
                            const float xv = x[j];
                            if (std::isfinite(xv)) {
                                e.sum2[static_cast<size_t>(j)] += xv * xv;
                                e.sum1[static_cast<size_t>(j)] += xv;
                            }
                        }
                    }
                }
            }
            return true;
        }
    };

    CollectorState col;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(chunk_size);
    cp.n_batch = static_cast<uint32_t>(chunk_size);
    cp.n_ubatch = static_cast<uint32_t>(chunk_size);
    cp.n_seq_max = 1;
    cp.n_outputs_max = chunk_size;
    cp.n_outputs_max_per_seq = chunk_size;
    cp.n_threads = static_cast<int32_t>(effective_threads_);
    cp.n_threads_batch = static_cast<int32_t>(effective_threads_);
    cp.flash_attn_type =
        (opts_.flash_attn || ggml_is_quantized(static_cast<ggml_type>(effective_type_v_)))
            ? LLAMA_FLASH_ATTN_TYPE_ENABLED
            : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.type_k = static_cast<ggml_type>(effective_type_k_);
    cp.type_v = static_cast<ggml_type>(effective_type_v_);
    cp.no_perf = true;
    cp.offload_kqv = (effective_gpu_layers_ > 0);
    cp.op_offload = (effective_gpu_layers_ > 0);
    cp.kv_unified = false;
    cp.cb_eval = &CollectorState::cb;
    cp.cb_eval_user_data = &col;

    llama_context* ectx = llama_init_from_model(model_, cp);
    if (!ectx) {
        throw std::runtime_error("Failed to create dedicated context for imatrix collection");
    }
    struct CtxGuard {
        llama_context* c = nullptr;
        llama_batch_ext* b = nullptr;
        ~CtxGuard() {
            if (b) llama_batch_ext_free(b);
            if (c) llama_free(c);
        }
    } guard{ectx, nullptr};
    guard.b = llama_batch_ext_init(ectx);
    if (!guard.b) {
        throw std::runtime_error("Failed to allocate llama_batch_ext for imatrix collection");
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    const int32_t eval_start = chunk_size / 2;
    double nll_sum = 0.0;
    size_t nll_cnt = 0;

    std::fprintf(stderr, "[phollama] imatrix collect: %d chunk(s) x %d tok (%zu total tok)\n",
                 n_chunks, chunk_size, tokens.size());
    std::fflush(stderr);

    for (int32_t ci = 0; ci < n_chunks; ++ci) {
        llama_memory_clear(llama_get_memory(ectx), true);
        llama_batch_ext_clear(guard.b);
        const size_t base = static_cast<size_t>(ci) * static_cast<size_t>(chunk_size);
        for (int32_t j = 0; j < chunk_size; ++j) {
            const int32_t bi = llama_batch_ext_add_token(
                guard.b, 0, static_cast<llama_token>(tokens[base + static_cast<size_t>(j)]));
            if (bi < 0) {
                throw std::runtime_error("llama_batch_ext_add_token failed during imatrix collection");
            }
            llama_pos pa[4] = {static_cast<llama_pos>(j), static_cast<llama_pos>(j), static_cast<llama_pos>(j), 0};
            llama_batch_ext_set_pos(guard.b, bi, pa);
            const bool want_logits = (j >= eval_start && j + 1 < chunk_size);
            llama_batch_ext_set_output_logits(guard.b, bi, want_logits);
        }
        col.active = true;
        const int rc = llama_process(ectx, LLAMA_PROCESS_TYPE_DECODE, guard.b);
        col.active = false;
        if (rc != 0) {
            throw std::runtime_error("llama_process failed during imatrix collection at chunk " + std::to_string(ci));
        }
        if (!col.error.empty()) {
            throw std::runtime_error(col.error);
        }
        for (int32_t j = eval_start; j + 1 < chunk_size; ++j) {
            const float* logits = llama_get_logits_ith(ectx, j);
            const int32_t target = static_cast<int32_t>(tokens[base + static_cast<size_t>(j + 1)]);
            if (!logits || target < 0 || target >= n_vocab) continue;
            float max_l = -1e30f;
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (logits[v] > max_l) max_l = logits[v];
            }
            double lse = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                lse += std::exp(static_cast<double>(logits[v] - max_l));
            }
            const double nll = std::log(std::max(lse, 1e-30)) - static_cast<double>(logits[target] - max_l);
            nll_sum += nll;
            ++nll_cnt;
        }
        std::fprintf(stderr, "[phollama] imatrix chunk %d/%d done (running PPL=%.4f, tensors=%zu)\n",
                     ci + 1, n_chunks,
                     (nll_cnt > 0) ? std::exp(nll_sum / static_cast<double>(nll_cnt)) : 0.0,
                     col.stats.size());
        std::fflush(stderr);
    }

    if (col.stats.empty()) {
        throw std::runtime_error("No activation statistics were collected for imatrix");
    }

    // Write standard upstream-compatible GGUF imatrix file
    struct gguf_context* gctx = gguf_init_empty();
    if (!gctx) {
        throw std::runtime_error("Failed to create gguf_context for imatrix output");
    }
    const char* ds_cstr = dataset_label.empty() ? "phollama-calib" : dataset_label.c_str();
    gguf_set_arr_str(gctx, "imatrix.datasets", &ds_cstr, 1);
    gguf_set_val_u32(gctx, "imatrix.chunk_count", static_cast<uint32_t>(n_chunks));
    gguf_set_val_u32(gctx, "imatrix.chunk_size", static_cast<uint32_t>(chunk_size));

    const size_t n_ggml_tensors = col.stats.size() * 3 + 4;
    struct ggml_init_params gp = { ggml_tensor_overhead() * n_ggml_tensors + 4096, nullptr, true };
    struct ggml_context* tctx = ggml_init(gp);
    if (!tctx) {
        gguf_free(gctx);
        throw std::runtime_error("Failed to allocate ggml_context for imatrix tensors");
    }
    struct GgufGuard {
        struct gguf_context* g = nullptr;
        struct ggml_context* c = nullptr;
        ~GgufGuard() {
            if (c) ggml_free(c);
            if (g) gguf_free(g);
        }
    } gguard{gctx, tctx};

    std::vector<std::vector<float>> counts_f32_backing;
    counts_f32_backing.reserve(col.stats.size());
    size_t n_moe = 0;

    for (const auto& [name, st] : col.stats) {
        if (st.is_moe) ++n_moe;
        const int64_t ncnt = static_cast<int64_t>(st.counts.size());
        const int64_t nval = static_cast<int64_t>(st.sum2.size());
        const int64_t ne0 = (ncnt > 0) ? (nval / ncnt) : nval;

        struct ggml_tensor* t_s2 = (ncnt > 1)
            ? ggml_new_tensor_2d(tctx, GGML_TYPE_F32, ne0, ncnt)
            : ggml_new_tensor_1d(tctx, GGML_TYPE_F32, nval);
        ggml_set_name(t_s2, (name + ".in_sum2").c_str());
        t_s2->data = const_cast<float*>(st.sum2.data());
        gguf_add_tensor(gctx, t_s2);

        struct ggml_tensor* t_s1 = (ncnt > 1)
            ? ggml_new_tensor_2d(tctx, GGML_TYPE_F32, ne0, ncnt)
            : ggml_new_tensor_1d(tctx, GGML_TYPE_F32, nval);
        ggml_set_name(t_s1, (name + ".in_sum").c_str());
        t_s1->data = const_cast<float*>(st.sum1.data());
        gguf_add_tensor(gctx, t_s1);

        std::vector<float> cnt_f32(st.counts.size());
        for (size_t i = 0; i < st.counts.size(); ++i) {
            cnt_f32[i] = static_cast<float>(st.counts[i]);
        }
        counts_f32_backing.push_back(std::move(cnt_f32));
        struct ggml_tensor* t_c = ggml_new_tensor_1d(tctx, GGML_TYPE_F32, ncnt);
        ggml_set_name(t_c, (name + ".counts").c_str());
        t_c->data = counts_f32_backing.back().data();
        gguf_add_tensor(gctx, t_c);
    }

    if (!gguf_write_to_file(gctx, out_path.c_str(), false)) {
        throw std::runtime_error("Failed writing GGUF imatrix to: " + out_path);
    }

    ImatrixCollectResult res;
    res.n_tensors = col.stats.size();
    res.n_moe_tensors = n_moe;
    res.chunks_processed = n_chunks;
    res.ppl = (nll_cnt > 0) ? std::exp(nll_sum / static_cast<double>(nll_cnt)) : 0.0;
    return res;
}

PerplexityEvalResult LlamaEngine::evaluate_perplexity(
    const std::string& text,
    int32_t chunk_size,
    int32_t max_chunks,
    const std::string& save_logits_path,
    const std::string& ref_logits_path) const {
    if (!model_ || !vocab_) {
        throw std::runtime_error("LlamaEngine model is not loaded");
    }
    if (chunk_size < 16) {
        throw std::runtime_error("ppl chunk_size must be >= 16");
    }
    const std::vector<uint32_t> tokens = tokenize(text, true);
    if (tokens.size() < static_cast<size_t>(chunk_size)) {
        throw std::runtime_error(
            "Evaluation text tokenized to " + std::to_string(tokens.size()) +
            " tokens, which is fewer than chunk_size=" + std::to_string(chunk_size));
    }
    const int32_t total_chunks = static_cast<int32_t>(tokens.size() / static_cast<size_t>(chunk_size));
    const int32_t n_chunks = (max_chunks > 0) ? std::min(total_chunks, max_chunks) : total_chunks;
    const int32_t eval_start = chunk_size / 2;
    const uint64_t expected_eval_toks =
        static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(chunk_size - 1 - eval_start);

    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    if (n_vocab <= 0) {
        throw std::runtime_error("Invalid vocabulary size for perplexity evaluation");
    }

    std::ofstream save_f;
    if (!save_logits_path.empty()) {
        save_f.open(save_logits_path, std::ios::binary | std::ios::trunc);
        if (!save_f) {
            throw std::runtime_error("Failed to open save-logits path for writing: " + save_logits_path);
        }
        const char magic[8] = {'P', 'H', 'L', 'G', '0', '0', '0', '1'};
        const uint32_t uv = static_cast<uint32_t>(n_vocab);
        save_f.write(magic, 8);
        save_f.write(reinterpret_cast<const char*>(&uv), sizeof(uv));
        save_f.write(reinterpret_cast<const char*>(&expected_eval_toks), sizeof(expected_eval_toks));
    }

    std::ifstream ref_f;
    if (!ref_logits_path.empty()) {
        ref_f.open(ref_logits_path, std::ios::binary);
        if (!ref_f) {
            throw std::runtime_error("Failed to open ref-logits path for reading: " + ref_logits_path);
        }
        char magic[8] = {};
        uint32_t ref_v = 0;
        uint64_t ref_n = 0;
        ref_f.read(magic, 8);
        ref_f.read(reinterpret_cast<char*>(&ref_v), sizeof(ref_v));
        ref_f.read(reinterpret_cast<char*>(&ref_n), sizeof(ref_n));
        if (!ref_f || std::memcmp(magic, "PHLG0001", 8) != 0) {
            throw std::runtime_error("Invalid PHLG0001 header in ref-logits: " + ref_logits_path);
        }
        if (ref_v != static_cast<uint32_t>(n_vocab)) {
            throw std::runtime_error("ref-logits vocab size mismatch");
        }
        if (ref_n < expected_eval_toks) {
            throw std::runtime_error("ref-logits contains fewer evaluated tokens than requested");
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(chunk_size);
    cp.n_batch = static_cast<uint32_t>(chunk_size);
    cp.n_ubatch = static_cast<uint32_t>(chunk_size);
    cp.n_seq_max = 1;
    cp.n_outputs_max = chunk_size;
    cp.n_outputs_max_per_seq = chunk_size;
    cp.n_threads = static_cast<int32_t>(effective_threads_);
    cp.n_threads_batch = static_cast<int32_t>(effective_threads_);
    cp.flash_attn_type =
        (opts_.flash_attn || ggml_is_quantized(static_cast<ggml_type>(effective_type_v_)))
            ? LLAMA_FLASH_ATTN_TYPE_ENABLED
            : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.type_k = static_cast<ggml_type>(effective_type_k_);
    cp.type_v = static_cast<ggml_type>(effective_type_v_);
    cp.no_perf = true;
    cp.offload_kqv = (effective_gpu_layers_ > 0);
    cp.op_offload = (effective_gpu_layers_ > 0);
    cp.kv_unified = false;

    llama_context* ectx = llama_init_from_model(model_, cp);
    if (!ectx) {
        throw std::runtime_error("Failed to create dedicated context for perplexity evaluation");
    }
    struct CtxGuard {
        llama_context* c = nullptr;
        llama_batch_ext* b = nullptr;
        ~CtxGuard() {
            if (b) llama_batch_ext_free(b);
            if (c) llama_free(c);
        }
    } guard{ectx, nullptr};
    guard.b = llama_batch_ext_init(ectx);
    if (!guard.b) {
        throw std::runtime_error("Failed to allocate llama_batch_ext for perplexity evaluation");
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> log_p(static_cast<size_t>(n_vocab));
    std::vector<float> ref_log_p(ref_f.is_open() ? static_cast<size_t>(n_vocab) : 0);
    double nll_sum = 0.0;
    double kld_sum = 0.0;
    size_t top1_hits = 0;
    size_t eval_count = 0;

    for (int32_t ci = 0; ci < n_chunks; ++ci) {
        llama_memory_clear(llama_get_memory(ectx), true);
        llama_batch_ext_clear(guard.b);
        const size_t base = static_cast<size_t>(ci) * static_cast<size_t>(chunk_size);
        for (int32_t j = 0; j < chunk_size; ++j) {
            const int32_t bi = llama_batch_ext_add_token(
                guard.b, 0, static_cast<llama_token>(tokens[base + static_cast<size_t>(j)]));
            if (bi < 0) {
                throw std::runtime_error("llama_batch_ext_add_token failed during perplexity evaluation");
            }
            llama_pos pa[4] = {static_cast<llama_pos>(j), static_cast<llama_pos>(j), static_cast<llama_pos>(j), 0};
            llama_batch_ext_set_pos(guard.b, bi, pa);
            const bool want_logits = (j >= eval_start && j + 1 < chunk_size);
            llama_batch_ext_set_output_logits(guard.b, bi, want_logits);
        }
        if (llama_process(ectx, LLAMA_PROCESS_TYPE_DECODE, guard.b) != 0) {
            throw std::runtime_error("llama_process failed during perplexity evaluation at chunk " + std::to_string(ci));
        }

        for (int32_t j = eval_start; j + 1 < chunk_size; ++j) {
            const float* logits = llama_get_logits_ith(ectx, j);
            const int32_t target = static_cast<int32_t>(tokens[base + static_cast<size_t>(j + 1)]);
            if (!logits || target < 0 || target >= n_vocab) {
                throw std::runtime_error("Invalid logits pointer or target token id in perplexity evaluation");
            }
            float max_l = -1e30f;
            int32_t argmax_q = 0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (logits[v] > max_l) {
                    max_l = logits[v];
                    argmax_q = v;
                }
            }
            double sum_exp = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
            }
            const float lse_shift = max_l + static_cast<float>(std::log(std::max(sum_exp, 1e-30)));
            for (int32_t v = 0; v < n_vocab; ++v) {
                log_p[static_cast<size_t>(v)] = logits[v] - lse_shift;
            }
            nll_sum += static_cast<double>(-log_p[static_cast<size_t>(target)]);

            if (save_f.is_open()) {
                save_f.write(reinterpret_cast<const char*>(log_p.data()),
                             static_cast<std::streamsize>(static_cast<size_t>(n_vocab) * sizeof(float)));
            }
            if (ref_f.is_open()) {
                ref_f.read(reinterpret_cast<char*>(ref_log_p.data()),
                           static_cast<std::streamsize>(static_cast<size_t>(n_vocab) * sizeof(float)));
                if (!ref_f) {
                    throw std::runtime_error("Unexpected EOF reading ref-logits");
                }
                double kld = 0.0;
                float best_r = -1e30f;
                int32_t argmax_r = 0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    const float rl = ref_log_p[static_cast<size_t>(v)];
                    if (rl > best_r) {
                        best_r = rl;
                        argmax_r = v;
                    }
                    const double rp = std::exp(static_cast<double>(rl));
                    kld += rp * (static_cast<double>(rl) - static_cast<double>(log_p[static_cast<size_t>(v)]));
                }
                kld_sum += std::max(0.0, kld);
                if (argmax_r == argmax_q) ++top1_hits;
            }
            ++eval_count;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    PerplexityEvalResult res;
    res.evaluated_tokens = eval_count;
    res.chunks_processed = n_chunks;
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    if (eval_count > 0) {
        res.mean_nll = nll_sum / static_cast<double>(eval_count);
        res.ppl = std::exp(res.mean_nll);
        if (ref_f.is_open()) {
            res.mean_kld = kld_sum / static_cast<double>(eval_count);
            res.top1_match_pct = (static_cast<double>(top1_hits) * 100.0) / static_cast<double>(eval_count);
        }
    }
    return res;
}

DiscreteGpuMemoryInfo query_discrete_gpu_memory(const EngineLoadOptions* opts) {
    DiscreteGpuMemoryInfo info;
#if defined(__APPLE__)
    // Apple Silicon Metal is UMA and reports GGML_BACKEND_DEVICE_TYPE_GPU.
    (void)opts;
    return info;
#else
    if (opts && opts->n_gpu_layers == 0) {
        return info;
    }
    if (g_gpu_backend_unavailable.load(std::memory_order_relaxed)) {
        return info;
    }
    auto set_env_default = [](const char* key, const char* val) {
        if (std::getenv(key) == nullptr) {
#ifdef _WIN32
            _putenv_s(key, val);
#else
            ::setenv(key, val, 0);
#endif
        }
    };
    if (opts && opts->enable_peer_device) {
        set_env_default("PHOLLAMA_PEER_DEVICE", "1");
        set_env_default("GGML_CUDA_P2P", "1");
    }
    struct QuietGpuProbeGuard {
        bool active = false;
        explicit QuietGpuProbeGuard(bool enable) : active(enable) {
            if (active) g_quiet_gpu_probe_depth.fetch_add(1, std::memory_order_relaxed);
        }
        ~QuietGpuProbeGuard() {
            if (active) g_quiet_gpu_probe_depth.fetch_sub(1, std::memory_order_relaxed);
        }
    } quiet_probe_guard(!opts || !opts->verbose);
    ensure_llama_backend(opts ? opts->verbose : false);

    bool cuda_uma_env = false;
    if (const char* env = std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY"); env && env[0] != '\0') {
        const std::string low = ascii_lower(env);
        if (low != "0" && low != "false" && low != "off" && low != "no") {
            cuda_uma_env = true;
        }
    }

    bool linux_apu_uma = false;
#if defined(__linux__)
    {
        std::ifstream cpuinfo("/proc/cpuinfo");
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (line.rfind("model name", 0) == 0) {
                const std::string low = ascii_lower(line);
                if (low.find("ryzen ai max") != std::string::npos ||
                    low.find("strix halo") != std::string::npos) {
                    linux_apu_uma = true;
                }
                break;
            }
        }
    }
#endif

    std::vector<ggml_backend_dev_t> discrete_gpus;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        const char* raw_name = ggml_backend_dev_name(dev);
        const char* raw_desc = ggml_backend_dev_description(dev);
        const std::string dname = ascii_lower(raw_name ? raw_name : "");
        const std::string ddesc = ascii_lower(raw_desc ? raw_desc : "");
        const bool is_cuda = (dname.rfind("cuda", 0) == 0);
        const bool is_rocm_hip = (dname.rfind("rocm", 0) == 0 || dname.rfind("hip", 0) == 0);
        const bool is_vulkan = (dname.rfind("vulkan", 0) == 0);
        if (cuda_uma_env && (is_cuda || is_rocm_hip)) {
            continue;
        }
        const bool is_strix_halo_desc =
            (ddesc.find("8060s") != std::string::npos ||
             ddesc.find("8050s") != std::string::npos ||
             ddesc.find("strix halo") != std::string::npos);
        if (!is_cuda && (is_rocm_hip || is_vulkan) &&
            (is_strix_halo_desc ||
             (linux_apu_uma && (ddesc.find("radeon") != std::string::npos || ddesc.find("amd") != std::string::npos)))) {
            continue;
        }
        discrete_gpus.push_back(dev);
    }
    if (discrete_gpus.empty()) {
        return info;
    }

    std::vector<ggml_backend_dev_t> selected_gpus;
    if (opts != nullptr) {
        const GpuRolePlan plan = resolve_gpu_role_assignment(
            opts->prefill_gpu, opts->decode_gpu, opts->main_gpu,
            opts->gpu_indices, static_cast<int32_t>(discrete_gpus.size()));
        if (plan.disaggregated && plan.decode_gpu >= 0 &&
            static_cast<size_t>(plan.decode_gpu) < discrete_gpus.size()) {
            selected_gpus.push_back(discrete_gpus[static_cast<size_t>(plan.decode_gpu)]);
        } else if (!opts->gpu_indices.empty()) {
            std::vector<bool> seen(discrete_gpus.size(), false);
            for (int32_t idx : opts->gpu_indices) {
                if (idx >= 0 && static_cast<size_t>(idx) < discrete_gpus.size() &&
                    !seen[static_cast<size_t>(idx)]) {
                    seen[static_cast<size_t>(idx)] = true;
                    selected_gpus.push_back(discrete_gpus[static_cast<size_t>(idx)]);
                }
            }
        } else if (opts->split_mode == "none") {
            const int32_t m = (plan.effective_main_gpu >= 0 &&
                               static_cast<size_t>(plan.effective_main_gpu) < discrete_gpus.size())
                                  ? plan.effective_main_gpu
                                  : 0;
            selected_gpus.push_back(discrete_gpus[static_cast<size_t>(m)]);
        } else {
            selected_gpus = discrete_gpus;
        }
    } else {
        selected_gpus = discrete_gpus;
    }

    for (ggml_backend_dev_t dev : selected_gpus) {
        size_t free_b = 0;
        size_t total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        if (total_b == 0) {
            continue;
        }
        if (free_b > total_b) {
            free_b = total_b;
        }
        if (info.device_count == 0) {
            const char* raw_name = ggml_backend_dev_name(dev);
            const char* raw_desc = ggml_backend_dev_description(dev);
            info.primary_backend_name = (raw_name && raw_name[0] != '\0') ? raw_name : "";
            info.primary_device_name = (raw_desc && raw_desc[0] != '\0')
                                           ? raw_desc
                                           : info.primary_backend_name;
        }
        info.total_vram_bytes += static_cast<uint64_t>(total_b);
        info.free_vram_bytes += static_cast<uint64_t>(free_b);
        ++info.device_count;
    }
    info.has_discrete_gpu = (info.total_vram_bytes > 0);
    return info;
#endif
}

#else

LlamaEngine::LlamaEngine(const std::string& model_path, const EngineLoadOptions& opts)
    : opts_(opts) {
    (void)model_path;
    throw std::runtime_error(
        "LlamaEngine is unavailable because Phollama was built without llama.cpp support.");
}

LlamaEngine::~LlamaEngine() = default;

std::vector<uint32_t> LlamaEngine::tokenize(std::string_view, bool) const { return {}; }
std::string LlamaEngine::detokenize(const std::vector<uint32_t>&, bool) const { return ""; }
std::string LlamaEngine::format_chat(const std::vector<ChatMessage>&, const JsonArray&, bool) const { return ""; }
ParsedAssistantReply LlamaEngine::parse_assistant_output(std::string_view) const { return {}; }
std::vector<std::string> LlamaEngine::default_stop_sequences() const { return {}; }
GenerationResult LlamaEngine::generate(
    const std::vector<uint32_t>&,
    const SamplingParams&,
    const std::function<bool(uint32_t, std::string_view)>&) const {
    return {};
}
bool LlamaEngine::is_eog_token(uint32_t) const { return false; }
bool LlamaEngine::supports_vision() const { return false; }
GenerationResult LlamaEngine::generate_multimodal(
    const std::string& prompt_text,
    const std::vector<MediaAttachment>& media,
    const SamplingParams& params,
    const std::function<bool(uint32_t, std::string_view)>& on_token) const {
    return InferenceEngine::generate_multimodal(prompt_text, media, params, on_token);
}
bool LlamaEngine::eval_next_logits(const std::vector<uint32_t>&, std::vector<float>&, double*, size_t*, const std::atomic<bool>*) const { return false; }
std::string LlamaEngine::inspect_report() const { return ""; }
EngineTelemetry LlamaEngine::telemetry_snapshot() const { return {}; }
void LlamaEngine::request_abort_async_safe() noexcept {}
void LlamaEngine::request_shutdown() {}
void LlamaEngine::clear_prefix_cache() const {}
void LlamaEngine::cancel_active_requests() const {}
size_t LlamaEngine::radix_cache_entry_count() const { return 0; }
ImatrixCollectResult LlamaEngine::collect_imatrix_to_gguf(
    const std::string&, const std::string&, const std::string&, int32_t, int32_t) const {
    throw std::runtime_error("Phollama imatrix requires llama.cpp backend");
}
PerplexityEvalResult LlamaEngine::evaluate_perplexity(
    const std::string&, int32_t, int32_t, const std::string&, const std::string&) const {
    throw std::runtime_error("Phollama ppl requires llama.cpp backend");
}

DiscreteGpuMemoryInfo query_discrete_gpu_memory(const EngineLoadOptions*) {
    return {};
}

#endif

} // namespace phollama
