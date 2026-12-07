#include "phollama/llama_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "llama.h"
#endif

namespace phollama {

#if defined(PHOLLAMA_HAS_LLAMACPP)

namespace {

std::atomic<bool> g_llama_verbose{false};
std::once_flag g_llama_backend_once;

void phollama_llama_log_cb(enum ggml_log_level level, const char* text, void* /*user_data*/) {
    if (!text) return;
    // Never write to stdout (breaks `--stdio` HTTP transport).
    if (level == GGML_LOG_LEVEL_ERROR || g_llama_verbose.load(std::memory_order_relaxed)) {
        std::fputs(text, stderr);
    }
}

void ensure_llama_backend(bool verbose) {
    if (verbose) {
        g_llama_verbose.store(true, std::memory_order_relaxed);
    }
    std::call_once(g_llama_backend_once, []() {
        llama_log_set(phollama_llama_log_cb, nullptr);
        llama_backend_init();
    });
}

struct BatchExtGuard {
    llama_batch_ext* batch = nullptr;
    explicit BatchExtGuard(llama_context* ctx) : batch(llama_batch_ext_init(ctx)) {}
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
    size_t slash = path.find_last_of('/');
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) return base.substr(0, dot);
    return base;
}

uint64_t get_file_size_bytes(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    return static_cast<uint64_t>(st.st_size);
}

size_t utf8_safe_prefix_len(const std::string& s, size_t max_len) {
    if (max_len >= s.size()) return s.size();
    if (max_len == 0) return 0;

    size_t pos = max_len;
    uint8_t next_b = static_cast<uint8_t>(s[pos]);
    if ((next_b & 0xC0) == 0x80) {
        size_t back = 0;
        while (pos > 0 && back < 4) {
            --pos;
            ++back;
            uint8_t b = static_cast<uint8_t>(s[pos]);
            if ((b & 0xC0) != 0x80) {
                return pos;
            }
        }
        return 0;
    }
    return max_len;
}

size_t longest_common_prefix(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

llama_sampler* create_sampler_chain(const llama_vocab* vocab,
                                    const SamplingParams& params,
                                    std::string& error_out) {
    llama_sampler_chain_params sp_chain = llama_sampler_chain_default_params();
    sp_chain.no_perf = true;
    llama_sampler* smpl = llama_sampler_chain_init(sp_chain);
    if (!smpl) {
        error_out = "llama_sampler_chain_init failed";
        return nullptr;
    }

    if (params.repeat_penalty != 1.0f || params.frequency_penalty != 0.0f || params.presence_penalty != 0.0f) {
        llama_sampler_chain_add(
            smpl,
            llama_sampler_init_penalties(
                llama_vocab_n_tokens(vocab),
                64,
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
            for (const auto& p : params.grammar_trigger_patterns) {
                ptrs.push_back(p.c_str());
            }
            gsmpl = llama_sampler_init_grammar_lazy_patterns(
                vocab,
                params.grammar.c_str(),
                root_rule,
                ptrs.data(),
                ptrs.size(),
                nullptr,
                0);
        }
        if (!gsmpl) {
            llama_sampler_free(smpl);
            error_out = "Failed to initialize GBNF grammar sampler";
            return nullptr;
        }
        llama_sampler_chain_add(smpl, gsmpl);
    }

    if (params.temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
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
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(static_cast<uint32_t>(params.seed)));
    }
    return smpl;
}

} // namespace

struct LlamaEngine::ActiveRequest {
    std::vector<uint32_t> prompt;
    SamplingParams params;
    std::function<bool(uint32_t, std::string_view)> on_token;
    GenerationResult result;
    std::string error_msg;
    bool done = false;
    std::mutex mtx;
    std::condition_variable cv;
};

LlamaEngine::LlamaEngine(const std::string& model_path, const EngineLoadOptions& opts)
    : opts_(opts) {
    ensure_llama_backend(opts_.verbose);

    ggml_backend_dev_t no_gpu_devs[1] = {nullptr};

    llama_model_params mparams = llama_model_default_params();
    int32_t req_gpu_layers = (opts_.n_gpu_layers < 0) ? 999 : opts_.n_gpu_layers;
    mparams.n_gpu_layers = req_gpu_layers;
    if (req_gpu_layers == 0) {
        mparams.devices = no_gpu_devs;
    }
    mparams.load_mode = opts_.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    if (!opts_.verbose) {
        mparams.progress_callback = [](float, void*) { return true; };
    }

    model_ = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model_ && req_gpu_layers > 0) {
        req_gpu_layers = 0;
        mparams.n_gpu_layers = 0;
        mparams.devices = no_gpu_devs;
        model_ = llama_model_load_from_file(model_path.c_str(), mparams);
    }
    if (!model_) {
        throw std::runtime_error("Failed to load GGUF model via llama.cpp: " + model_path);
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
    if (per_slot_ctx < 32) per_slot_ctx = 32;

    uint32_t total_ctx = per_slot_ctx * n_slots_;
    uint32_t target_batch = std::min<uint32_t>(opts_.n_batch > 0 ? opts_.n_batch : 512u, total_ctx);
    if (target_batch < n_slots_) target_batch = n_slots_;

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    uint32_t n_thr = (opts_.n_threads > 0) ? opts_.n_threads : std::max<uint32_t>(1u, std::min<uint32_t>(8u, hw));
    uint32_t n_thr_batch = (opts_.n_threads > 0) ? opts_.n_threads : hw;

    auto make_ctx_params = [&](uint32_t ctx_sz, uint32_t batch_sz, bool fa, bool gpu_offload) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = ctx_sz;
        cp.n_batch = batch_sz;
        cp.n_ubatch = batch_sz;
        cp.n_seq_max = n_slots_;
        cp.n_threads = static_cast<int32_t>(n_thr);
        cp.n_threads_batch = static_cast<int32_t>(n_thr_batch);
        cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.no_perf = true;
        cp.offload_kqv = gpu_offload;
        cp.op_offload = gpu_offload;
        cp.kv_unified = true;
        return cp;
    };

    ctx_ = llama_init_from_model(model_, make_ctx_params(total_ctx, target_batch, opts_.flash_attn, req_gpu_layers > 0));
    if (!ctx_ && opts_.flash_attn) {
        ctx_ = llama_init_from_model(model_, make_ctx_params(total_ctx, target_batch, false, req_gpu_layers > 0));
    }
    if (!ctx_ && req_gpu_layers > 0) {
        llama_model_free(model_);
        model_ = nullptr;
        req_gpu_layers = 0;
        mparams.n_gpu_layers = 0;
        mparams.devices = no_gpu_devs;
        model_ = llama_model_load_from_file(model_path.c_str(), mparams);
        if (model_) {
            vocab_ = llama_model_get_vocab(model_);
            ctx_ = llama_init_from_model(model_, make_ctx_params(total_ctx, target_batch, false, false));
        }
    }
    if (!ctx_) {
        if (model_) llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("Failed to create llama_context for model: " + model_path);
    }

    n_ctx_total_ = llama_n_ctx(ctx_);
    uint32_t ctx_seq = llama_n_ctx_seq(ctx_);
    n_ctx_per_slot_ = std::min<uint32_t>(
        (ctx_seq > 0) ? ctx_seq : (n_ctx_total_ / n_slots_),
        std::max<uint32_t>(32u, n_ctx_total_ / n_slots_));
    n_batch_ = llama_n_batch(ctx_);
    n_layer_ = llama_model_n_layer(model_);
    n_embd_ = llama_model_n_embd(model_);
    n_head_ = llama_model_n_head(model_);
    n_head_kv_ = llama_model_n_head_kv(model_);
    effective_gpu_layers_ = req_gpu_layers;

    slots_.resize(n_slots_);
    for (uint32_t s = 0; s < n_slots_; ++s) {
        slots_[s].seq_id = static_cast<int32_t>(s);
    }

    const char* tmpl = llama_model_chat_template(model_, nullptr);
    if (tmpl != nullptr) {
        chat_template_ = tmpl;
    }

    std::string arch = get_meta_str(model_, "general.architecture");
    if (arch.empty()) arch = "llama";
    std::string gname = get_meta_str(model_, "general.name");
    const char* ftype_str = llama_ftype_name(llama_model_ftype(model_));

    metadata_.model_name = !opts_.model_alias.empty()
                               ? opts_.model_alias
                               : (!gname.empty() ? gname : filename_stem(model_path));
    metadata_.architecture = arch;
    metadata_.format = "gguf";
    metadata_.quantization = (ftype_str && ftype_str[0] != '\0') ? ftype_str : "GGUF";
    metadata_.path = model_path;
    metadata_.vocab_size = static_cast<uint32_t>(std::max<int32_t>(0, llama_vocab_n_tokens(vocab_)));
    metadata_.max_context_tokens = n_ctx_per_slot_;
    metadata_.parameter_count = llama_model_n_params(model_);
    uint64_t msize = llama_model_size(model_);
    metadata_.weight_bytes = (msize > 0) ? msize : get_file_size_bytes(model_path);
    metadata_.is_photon = false;
    metadata_.supports_prefix_cache = opts_.enable_prefix_cache;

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
    extra["n_parallel"] = static_cast<int64_t>(n_slots_);
    extra["n_gpu_layers"] = static_cast<int64_t>(effective_gpu_layers_);
    extra["flash_attn"] = opts_.flash_attn;
    extra["prefix_cache"] = opts_.enable_prefix_cache;
    extra["continuous_batching"] = (n_slots_ > 1);
    extra["gpu_offload_supported"] = llama_supports_gpu_offload();
    metadata_.extra_details = std::move(extra);

    scheduler_thread_ = std::thread(&LlamaEngine::scheduler_loop, this);
}

LlamaEngine::~LlamaEngine() {
    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        stop_scheduler_ = true;
    }
    sched_cv_.notify_all();
    if (scheduler_thread_.joinable()) {
        scheduler_thread_.join();
    }
    for (auto& sl : slots_) {
        if (sl.sampler) {
            llama_sampler_free(sl.sampler);
            sl.sampler = nullptr;
        }
    }
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
}

void LlamaEngine::clear_prefix_cache() const {
    std::unique_lock<std::mutex> lock(sched_mutex_);
    clear_cache_requested_ = true;
    sched_cv_.notify_all();
    cache_cv_.wait(lock, [this]() { return !clear_cache_requested_ || stop_scheduler_; });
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
    struct OwnedMsg {
        std::string role;
        std::string content;
    };
    std::vector<OwnedMsg> owned;
    owned.reserve(messages.size() + 1);

    std::string tool_preamble;
    if (!tools.empty()) {
        tool_preamble =
            "You may call tools using <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>.\n"
            "Available tools:\n" +
            JsonValue(tools).dump();
    }

    bool merged_tools = false;
    for (const auto& m : messages) {
        std::string c = m.content;
        if (!m.tool_calls.empty()) {
            for (const auto& tc : m.tool_calls) {
                const JsonValue& fn = tc.at_or_null("function");
                JsonObject call_obj;
                call_obj["name"] = fn.at_or_null("name").as_string();
                const std::string& args_str = fn.at_or_null("arguments").as_string();
                try {
                    call_obj["arguments"] = JsonValue::parse(args_str);
                } catch (...) {
                    call_obj["arguments"] = args_str;
                }
                c += "<tool_call>" + JsonValue(std::move(call_obj)).dump() + "</tool_call>";
            }
        }
        if (!merged_tools && !tool_preamble.empty() && m.role == "system") {
            c = tool_preamble + (c.empty() ? "" : ("\n\n" + c));
            merged_tools = true;
        }
        owned.push_back({m.role, std::move(c)});
    }
    if (!merged_tools && !tool_preamble.empty()) {
        owned.insert(owned.begin(), {"system", std::move(tool_preamble)});
    }

    if (!chat_template_.empty()) {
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
            return buf;
        }
    }

    std::string out;
    for (const auto& om : owned) {
        out += "<|im_start|>" + om.role + "\n" + om.content + "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

ParsedAssistantReply LlamaEngine::parse_assistant_output(std::string_view raw_text) const {
    return parse_assistant_output_text(raw_text);
}

std::vector<std::string> LlamaEngine::default_stop_sequences() const {
    return {"<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>"};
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
        throw std::runtime_error("Prompt length (" + std::to_string(req->prompt.size()) +
                                 ") must be smaller than per-slot context window (" +
                                 std::to_string(n_ctx_per_slot_) + ")");
    }

    req->params = params;
    req->on_token = on_token;
    req->result.stats.mode = InferenceMode::RecGen;
    req->result.stats.prompt_tokens = req->prompt.size();
    req->result.stats.is_photon = false;
    req->result.stats.backend = "llama.cpp";
    req->result.stats.architecture = metadata_.architecture;

    {
        std::lock_guard<std::mutex> lock(sched_mutex_);
        if (stop_scheduler_) {
            throw std::runtime_error("LlamaEngine is shutting down");
        }
        pending_queue_.push_back(req);
    }
    sched_cv_.notify_one();

    std::unique_lock<std::mutex> rl(req->mtx);
    req->cv.wait(rl, [&req]() { return req->done; });
    if (!req->error_msg.empty()) {
        throw std::runtime_error(req->error_msg);
    }
    return std::move(req->result);
}

void LlamaEngine::scheduler_loop() const {
    BatchExtGuard batch_guard(ctx_);
    llama_batch_ext* batch = batch_guard.batch;
    llama_memory_t mem = llama_get_memory(ctx_);

    auto finish_slot = [&](Slot& sl, const std::string& err_msg) {
        auto req = sl.req;
        if (!req) return;
        if (sl.sampler) {
            llama_sampler_free(sl.sampler);
            sl.sampler = nullptr;
        }
        if (err_msg.empty()) {
            if (!sl.stop_triggered && !sl.pending.empty()) {
                sl.emitted_text += sl.pending;
                if (req->on_token) {
                    req->on_token(static_cast<uint32_t>(sl.last_emitted_tok), sl.pending);
                }
                sl.pending.clear();
            }
            req->result.text = std::move(sl.emitted_text);
            auto t_end = std::chrono::steady_clock::now();
            auto prefill_tp = sl.prefill_done ? sl.t_after_prefill : t_end;
            req->result.stats.decode_ms =
                std::chrono::duration<double, std::milli>(t_end - prefill_tp).count();
            req->result.stats.completion_tokens = req->result.token_ids.size();

            size_t head_dim = (n_head_ > 0 && n_embd_ > 0) ? static_cast<size_t>(n_embd_ / n_head_) : 64u;
            size_t kv_bytes = sl.n_pos * static_cast<size_t>(std::max<int32_t>(1, n_layer_)) * 2ULL *
                              static_cast<size_t>(std::max<int32_t>(1, n_head_kv_)) * head_dim * 2ULL;
            req->result.stats.global_kv_bytes = kv_bytes;
            req->result.stats.local_kv_bytes = 0;
            req->result.stats.vanilla_equivalent_kv_bytes = kv_bytes;
            req->result.stats.kv_reduction_ratio = 1.0;
        } else {
            llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
            sl.cached_tokens.clear();
            req->error_msg = err_msg;
        }

        sl.req.reset();
        {
            std::lock_guard<std::mutex> rl(req->mtx);
            req->done = true;
        }
        req->cv.notify_all();
    };

    while (true) {
        std::vector<std::shared_ptr<ActiveRequest>> fail_immediately;

        {
            std::unique_lock<std::mutex> lock(sched_mutex_);
            auto any_active = [this]() {
                for (const auto& sl : slots_) {
                    if (sl.req) return true;
                }
                return false;
            };
            sched_cv_.wait(lock, [this, &any_active]() {
                return stop_scheduler_ || clear_cache_requested_ || !pending_queue_.empty() || any_active();
            });

            if (stop_scheduler_) {
                while (!pending_queue_.empty()) {
                    fail_immediately.push_back(pending_queue_.front());
                    pending_queue_.pop_front();
                }
                for (auto& sl : slots_) {
                    if (sl.req) finish_slot(sl, "LlamaEngine shutting down");
                }
                lock.unlock();
                for (auto& req : fail_immediately) {
                    {
                        std::lock_guard<std::mutex> rl(req->mtx);
                        req->error_msg = "LlamaEngine shutting down";
                        req->done = true;
                    }
                    req->cv.notify_all();
                }
                break;
            }

            if (clear_cache_requested_) {
                for (auto& sl : slots_) {
                    if (!sl.req) {
                        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                        sl.cached_tokens.clear();
                    }
                }
                clear_cache_requested_ = false;
                cache_cv_.notify_all();
            }

            // Assign queued requests to free slots using Prefix-Affinity selection
            while (!pending_queue_.empty()) {
                const auto& next_req = pending_queue_.front();
                int best_slot = -1;
                size_t best_prefix = 0;

                for (size_t i = 0; i < slots_.size(); ++i) {
                    if (slots_[i].req) continue;
                    size_t lcp = 0;
                    if (opts_.enable_prefix_cache && !slots_[i].cached_tokens.empty()) {
                        lcp = longest_common_prefix(slots_[i].cached_tokens, next_req->prompt);
                        if (lcp == next_req->prompt.size() && lcp > 0) --lcp;
                    }
                    if (best_slot < 0 || lcp > best_prefix) {
                        best_slot = static_cast<int>(i);
                        best_prefix = lcp;
                    }
                }
                if (best_slot < 0) break; // All slots busy

                auto req = pending_queue_.front();
                pending_queue_.pop_front();

                Slot& sl = slots_[static_cast<size_t>(best_slot)];
                std::string smpl_err;
                llama_sampler* smpl = create_sampler_chain(vocab_, req->params, smpl_err);
                if (!smpl) {
                    req->error_msg = smpl_err;
                    fail_immediately.push_back(std::move(req));
                    continue;
                }

                size_t common = best_prefix;
                if (opts_.enable_prefix_cache && common > 0) {
                    if (!llama_memory_seq_rm(mem, sl.seq_id, static_cast<llama_pos>(common), -1)) {
                        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                        sl.cached_tokens.clear();
                        common = 0;
                    } else {
                        sl.cached_tokens.resize(common);
                    }
                } else {
                    llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
                    sl.cached_tokens.clear();
                    common = 0;
                }

                sl.req = req;
                sl.sampler = smpl;
                sl.prompt_cursor = common;
                sl.n_pos = common;
                sl.prefill_done = false;
                sl.has_next_token = false;
                sl.next_token = 0;
                sl.generated_count = 0;
                sl.last_emitted_tok = 0;
                sl.stop_triggered = false;
                sl.pending.clear();
                sl.emitted_text.clear();
                sl.max_stop_len = 0;
                for (const auto& s : req->params.stop_sequences) {
                    if (s.size() > sl.max_stop_len) sl.max_stop_len = s.size();
                }
                sl.t_start = std::chrono::steady_clock::now();
                req->result.stats.cached_prompt_tokens = common;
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

        struct BatchOutput {
            size_t slot_idx;
            int32_t batch_idx;
            bool completes_prefill;
        };
        struct AddedToken {
            size_t slot_idx;
            uint32_t token;
            bool is_prefill;
        };

        std::vector<BatchOutput> outputs;
        std::vector<AddedToken> added;
        llama_batch_ext_clear(batch);
        size_t batch_count = 0;

        // 1. Add decode tokens for slots currently generating
        for (size_t i = 0; i < slots_.size() && batch_count < n_batch_; ++i) {
            Slot& sl = slots_[i];
            if (!sl.req || !sl.prefill_done || !sl.has_next_token) continue;
            int32_t bidx = llama_batch_ext_add_token(batch, sl.seq_id, static_cast<llama_token>(sl.next_token));
            if (bidx < 0) break;
            llama_pos pos_arr[4] = {
                static_cast<llama_pos>(sl.n_pos),
                static_cast<llama_pos>(sl.n_pos),
                static_cast<llama_pos>(sl.n_pos),
                0};
            llama_batch_ext_set_pos(batch, bidx, pos_arr);
            llama_batch_ext_set_output_logits(batch, bidx, true);
            outputs.push_back({i, bidx, false});
            added.push_back({i, static_cast<uint32_t>(sl.next_token), false});
            ++batch_count;
        }

        // 2. Fill remaining batch budget with prefill tokens from prefilling slots
        for (size_t i = 0; i < slots_.size() && batch_count < n_batch_; ++i) {
            Slot& sl = slots_[i];
            if (!sl.req || sl.prefill_done) continue;
            size_t rem_prompt = sl.req->prompt.size() - sl.prompt_cursor;
            size_t take = std::min(rem_prompt, n_batch_ - batch_count);
            for (size_t j = 0; j < take; ++j) {
                size_t p_idx = sl.prompt_cursor + j;
                uint32_t tok = sl.req->prompt[p_idx];
                int32_t bidx = llama_batch_ext_add_token(batch, sl.seq_id, static_cast<llama_token>(tok));
                if (bidx < 0) break;
                llama_pos pos_arr[4] = {
                    static_cast<llama_pos>(p_idx),
                    static_cast<llama_pos>(p_idx),
                    static_cast<llama_pos>(p_idx),
                    0};
                llama_batch_ext_set_pos(batch, bidx, pos_arr);
                bool is_last = (p_idx + 1 == sl.req->prompt.size());
                llama_batch_ext_set_output_logits(batch, bidx, is_last);
                if (is_last) {
                    outputs.push_back({i, bidx, true});
                }
                added.push_back({i, tok, true});
                ++batch_count;
            }
        }

        if (batch_count == 0) {
            continue;
        }

        int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].req) {
                    finish_slot(slots_[i], "llama_process failed (rc=" + std::to_string(rc) + ")");
                }
            }
            continue;
        }

        // Advance KV cache positions and prefix cache records for all processed tokens
        for (const auto& at : added) {
            Slot& sl = slots_[at.slot_idx];
            if (at.is_prefill) {
                ++sl.prompt_cursor;
            }
            ++sl.n_pos;
            if (opts_.enable_prefix_cache) {
                sl.cached_tokens.push_back(at.token);
            }
        }

        // Sample outputs and advance/complete slots
        for (const auto& out : outputs) {
            Slot& sl = slots_[out.slot_idx];
            if (!sl.req) continue;
            auto req = sl.req;

            if (out.completes_prefill) {
                sl.prefill_done = true;
                sl.t_after_prefill = std::chrono::steady_clock::now();
                req->result.stats.prefill_ms =
                    std::chrono::duration<double, std::milli>(sl.t_after_prefill - sl.t_start).count();
            }

            if (req->params.max_tokens == 0) {
                req->result.finish_reason = "length";
                finish_slot(sl, "");
                continue;
            }

            llama_token next_id = llama_sampler_sample(sl.sampler, ctx_, out.batch_idx);
            if (llama_vocab_is_eog(vocab_, next_id)) {
                req->result.finish_reason = "stop";
                finish_slot(sl, "");
                continue;
            }

            char piece_buf[256];
            int32_t pn = llama_token_to_piece(vocab_, next_id, piece_buf, sizeof(piece_buf), 0, false);
            std::string piece;
            if (pn < 0) {
                piece.resize(static_cast<size_t>(-pn));
                int32_t pn2 = llama_token_to_piece(vocab_, next_id, piece.data(), static_cast<int32_t>(piece.size()), 0, false);
                if (pn2 > 0) piece.resize(static_cast<size_t>(pn2));
                else piece.clear();
            } else if (pn > 0) {
                piece.assign(piece_buf, static_cast<size_t>(pn));
            }

            req->result.token_ids.push_back(static_cast<uint32_t>(next_id));
            ++sl.generated_count;
            sl.last_emitted_tok = next_id;
            sl.pending += piece;

            auto emit_safe = [&](const std::string& chunk) -> bool {
                if (chunk.empty()) return true;
                sl.emitted_text += chunk;
                if (req->on_token) {
                    return req->on_token(static_cast<uint32_t>(next_id), chunk);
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
                emit_safe(before);
                req->result.finish_reason = "stop";
                sl.stop_triggered = true;
                finish_slot(sl, "");
                continue;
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
                        continue;
                    }
                }
            }

            if (sl.generated_count >= req->params.max_tokens || sl.n_pos + 1 >= n_ctx_per_slot_) {
                req->result.finish_reason = "length";
                finish_slot(sl, "");
                continue;
            }

            sl.has_next_token = true;
            sl.next_token = next_id;
        }
    }
}

std::string LlamaEngine::inspect_report() const {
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
        << "GPU Offload Layers : " << effective_gpu_layers_
        << (llama_supports_gpu_offload() ? " (Metal/GPU enabled)" : " (CPU only)") << "\n"
        << "Flash Attention    : " << (opts_.flash_attn ? "enabled" : "auto/disabled") << "\n"
        << "Prefix KV Cache    : " << (opts_.enable_prefix_cache ? "enabled" : "disabled") << "\n"
        << "Continuous Batching: " << n_slots_ << " concurrent slots\n\n";

    size_t head_dim = (n_head_ > 0 && n_embd_ > 0) ? static_cast<size_t>(n_embd_ / n_head_) : 64u;
    oss << "Estimated F16 KV-Cache Footprint (per slot):\n";
    for (size_t ctx : {2048ULL, 8192ULL, 32768ULL, 131072ULL}) {
        size_t kv = ctx * static_cast<size_t>(std::max<int32_t>(1, n_layer_)) * 2ULL *
                    static_cast<size_t>(std::max<int32_t>(1, n_head_kv_)) * head_dim * 2ULL;
        oss << "  Context " << std::setw(7) << ctx << " tok | KV Cache: "
            << std::setw(10) << format_bytes_human(kv) << "\n";
    }
    return oss.str();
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
std::string LlamaEngine::inspect_report() const { return ""; }
void LlamaEngine::clear_prefix_cache() const {}

#endif

} // namespace phollama
