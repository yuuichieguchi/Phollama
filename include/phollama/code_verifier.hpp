#pragma once

#include "phollama/engine.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace phollama {

// ---------------------------------------------------------------------------
// F5: OS-native workspace file watcher (macOS FSEvents / Linux inotify / poll)
// ---------------------------------------------------------------------------

class WorkspaceFileWatcher {
public:
    using ChangeCallback = std::function<void(const std::string& rel_path)>;

    WorkspaceFileWatcher(std::string root_dir, ChangeCallback on_change);
    ~WorkspaceFileWatcher();

    WorkspaceFileWatcher(const WorkspaceFileWatcher&) = delete;
    WorkspaceFileWatcher& operator=(const WorkspaceFileWatcher&) = delete;

    bool start();
    void stop();
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    const char* backend_name() const noexcept;
    const std::string& root_dir() const noexcept { return root_dir_; }

private:
    void dispatch_path(const std::string& abs_or_rel_path);

    std::string root_dir_;
    std::string canonical_root_;
    ChangeCallback on_change_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

#if defined(__APPLE__)
    void* fsevents_stream_ = nullptr;
    void* dispatch_queue_ = nullptr;
#elif defined(__linux__)
    int inotify_fd_ = -1;
    std::unordered_map<int, std::string> wd_to_dir_;
    std::thread watch_thread_;
#else
    std::unordered_map<std::string, uint64_t> mtimes_;
    std::thread watch_thread_;
#endif
};

// ---------------------------------------------------------------------------
// F6: Compiler & stdio LSP incremental verifier with in-turn KV rewind
// ---------------------------------------------------------------------------

struct CodeDiagnostic {
    bool ok = true;
    int error_line = 0;   // 1-indexed (0 if unknown)
    int error_col = 0;    // 1-indexed (0 if unknown)
    std::string summary;  // concise single-line message
    std::string raw_output;
    double elapsed_ms = 0.0;
};

struct CodeVerifierOptions {
    bool enabled = false;
    std::string language;                  // optional explicit language hint (e.g. "cpp", "python", "ts")
    std::string workdir;                   // workspace root for -I include paths & edit_file shadow files
    uint32_t max_rewinds = 3;
    uint32_t timeout_ms = 4000;
    std::vector<std::string> custom_verifier_argv; // optional custom checker argv (temp file appended)
    std::vector<std::string> lsp_argv;             // optional persistent stdio LSP server command
    bool verify_in_think = false;
    bool prompt_opens_think = false;
};

// Persistent JSON-RPC 2.0 stdio LSP client (initialize -> didOpen/didChange -> publishDiagnostics).
class LspStdioClient {
public:
    explicit LspStdioClient(std::vector<std::string> argv, std::string root_dir = "");
    ~LspStdioClient();

    LspStdioClient(const LspStdioClient&) = delete;
    LspStdioClient& operator=(const LspStdioClient&) = delete;

    bool start(std::string* err_out = nullptr);
    void stop();
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

    CodeDiagnostic check_document(const std::string& language_id,
                                  const std::string& virtual_path,
                                  const std::string& content,
                                  uint32_t timeout_ms = 3000);

private:
    bool send_rpc(const std::string& json_body);
    bool recv_rpc(std::string& out_body, uint32_t timeout_ms);

    std::vector<std::string> argv_;
    std::string root_dir_;
    std::atomic<bool> running_{false};
    int stdin_fd_ = -1;
    int stdout_fd_ = -1;
    int pid_ = -1;
    int next_id_ = 1;
    int doc_version_ = 1;
    std::string current_uri_;
    std::string read_buf_;
    std::mutex mu_;
};

// Stateless compiler / syntax checker (execvp without shell, temp scratch file unlinked on exit).
class CodeVerifier {
public:
    explicit CodeVerifier(CodeVerifierOptions opts);
    ~CodeVerifier();

    CodeVerifier(const CodeVerifier&) = delete;
    CodeVerifier& operator=(const CodeVerifier&) = delete;

    static std::string normalize_language(std::string_view lang);
    static bool is_supported_language(std::string_view lang);
    static std::string language_from_path(std::string_view path);

    // Checks `code` (full or prefix). When `synthetic_suffix_start_line > 0`, any diagnostic
    // reported at or after that line (or EOF-only incomplete errors) is treated as incomplete prefix.
    CodeDiagnostic verify(const std::string& lang_or_path,
                          const std::string& code,
                          int synthetic_suffix_start_line = 0);

    size_t checks_run() const noexcept { return checks_run_.load(std::memory_order_relaxed); }

private:
    CodeVerifierOptions opts_;
    std::unique_ptr<LspStdioClient> lsp_;
    std::atomic<size_t> checks_run_{0};
};

// Streams assistant tokens while holding back uncommitted code regions until block/fence/tool
// checkpoints pass verification. On failure, triggers `rewind_control->request_rewind(...)`
// and discards uncommitted broken bytes before they reach downstream SSE callbacks.
class IncrementalCodeStreamVerifier {
public:
    using EmitFn = std::function<bool(uint32_t, std::string_view)>;

    IncrementalCodeStreamVerifier(CodeVerifierOptions opts,
                                  std::shared_ptr<InTurnRewindController> rewind_ctrl,
                                  EmitFn downstream);
    ~IncrementalCodeStreamVerifier();

    IncrementalCodeStreamVerifier(const IncrementalCodeStreamVerifier&) = delete;
    IncrementalCodeStreamVerifier& operator=(const IncrementalCodeStreamVerifier&) = delete;

    // Feed one generated token piece. Returns false only if downstream explicitly aborted.
    bool on_token(uint32_t tok_id, std::string_view piece);

    // Flush any remaining verified/pending content at end of generation.
    // Returns false if a rewind was requested on final close (caller should continue if needed).
    bool finish();

    // Notify that the engine executed a rewind (clears uncommitted region buffer).
    void reset_after_rewind();

    size_t checks_run() const noexcept { return verifier_.checks_run(); }
    uint32_t rewinds_requested() const noexcept { return rewinds_requested_; }
    bool all_verified() const noexcept { return !last_check_failed_ && checks_run() > 0; }
    bool saw_code_region() const noexcept { return saw_code_region_; }

    // Pure helper exposed for unit testing: append synthetic closing braces for prefix checking.
    static std::string build_prefix_check_source(const std::string& lang,
                                                 const std::string& code,
                                                 int& out_synthetic_start_line,
                                                 bool& out_at_safe_boundary);

private:
    struct CodeCheckpoint {
        size_t gen_idx = 0;
        size_t kv_pos = 0;
        size_t code_byte_offset = 0;
        size_t raw_byte_offset = 0;
        int line_number = 1;
        int32_t first_token_after_ckpt = -1;
    };

    bool trigger_rewind(const CodeDiagnostic& diag, const std::vector<CodeCheckpoint>& ckpts,
                        size_t fallback_gen_idx, size_t fallback_kv_pos,
                        size_t fallback_raw_offset, int32_t fallback_tok,
                        bool is_tool_call = false);
    bool verify_tool_call_span(const std::string& span, size_t start_gen_idx,
                               size_t start_kv_pos, size_t start_raw_offset);
    void flush_region_prefix(size_t up_to_code_offset);

    CodeVerifierOptions opts_;
    CodeVerifier verifier_;
    std::shared_ptr<InTurnRewindController> rewind_ctrl_;
    EmitFn downstream_;

    size_t gen_idx_ = 0;
    size_t raw_byte_cursor_ = 0;
    size_t skip_reemitted_bytes_ = 0;
    bool in_think_ = false;
    bool saw_code_region_ = false;
    bool last_check_failed_ = false;
    uint32_t rewinds_requested_ = 0;

    // Text accumulator outside active region (used to detect fence/think/tool boundaries).
    std::string scan_buf_;

    // Active fenced code block state.
    bool in_fence_ = false;
    std::string fence_lang_;
    std::string fence_open_header_;
    std::string fence_code_;
    size_t fence_start_gen_idx_ = 0;
    size_t fence_start_kv_pos_ = 0;
    size_t fence_start_raw_offset_ = 0;
    size_t fence_committed_offset_ = 0;
    bool fence_header_emitted_ = false;
    std::vector<CodeCheckpoint> fence_ckpts_;
    bool awaiting_ckpt_first_tok_ = false;

    // Active tool call holdback state (for write_file / edit_file verification).
    bool in_tool_hold_ = false;
    int tool_hold_kind_ = 0; // 1=<tool_call>, 2=<function=, 3=DSML, 4=[TOOL_CALLS]
    std::string tool_buf_;
    size_t tool_start_gen_idx_ = 0;
    size_t tool_start_kv_pos_ = 0;
    size_t tool_start_raw_offset_ = 0;
    int32_t tool_first_tok_ = -1;
};

} // namespace phollama
