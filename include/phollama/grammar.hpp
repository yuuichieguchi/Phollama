#pragma once

#include "phollama/json.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace phollama {

enum class ToolCallFormat {
    Json,
    QwenXml,
    DeepSeekDsmlV4,
    DeepSeekDsmlV41,
    MistralV15,
};

struct ToolGrammarResult {
    std::string grammar;
    std::string root = "root";
    std::vector<std::string> trigger_patterns;
};

// Generic RFC 8259 JSON object GBNF grammar (root ::= ws object ws)
std::string generic_json_object_gbnf();

// Compiles a JSON Schema object into a llama.cpp-compatible GBNF grammar (root rule)
std::string json_schema_to_gbnf(const JsonValue& schema);

// Compiles OpenAI `tools` array into a GBNF grammar matching tool call blocks.
// - If `forced_function_name` is non-empty, only that function is permitted.
// - If `lazy` is true (`tool_choice: "auto"`), `trigger_patterns` is populated so free-form text
//   preceding `<tool_call>` (or DSML block open) is allowed and strict grammar activates upon trigger.
ToolGrammarResult tools_to_gbnf(const JsonArray& tools,
                                const std::string& forced_function_name,
                                bool lazy,
                                ToolCallFormat format);

ToolGrammarResult tools_to_gbnf(const JsonArray& tools,
                                const std::string& forced_function_name = "",
                                bool lazy = true,
                                bool xml_format = false);

// ---------------------------------------------------------------------------
// F2: Entity-grounded constrained decoding for edit-tool arguments.
//
// GBNF guarantees the *shape* of a tool call but not that `old_text` / `old_string` /
// `Target` really occurs inside the file being edited. The classes below add that
// guarantee at the logit level:
//   * SuffixAutomaton   : accepts exactly the set of substrings of a file (O(N) build,
//                         O(1) bitmap + popcount transition per byte).
//   * WorkspacePathTrie : accepts exactly the editable file paths of the workspace.
//   * EntityGroundingTracker : streaming state machine over generated text (JSON,
//                         Mistral v15, Qwen XML and DeepSeek DSML tool calls) that exposes
//                         a pure "can this token piece be accepted" predicate.
// ---------------------------------------------------------------------------

class SuffixAutomaton {
public:
    SuffixAutomaton();

    // Builds the automaton of all substrings of `text` (replaces any previous content).
    void build(std::string_view text);
    // Appends `text` as an independent document: substrings never span document borders.
    void extend_generalized(std::string_view text);
    // Compacts transitions into the final bitmap + popcount layout. Called by build();
    // call manually after the last extend_generalized().
    void finalize();

    // Transition on a byte. Returns -1 when no transition exists. State 0 is the root.
    int32_t step(int32_t state, uint8_t ch) const noexcept;
    int32_t advance(int32_t state, std::string_view bytes) const noexcept;
    bool contains(std::string_view sub) const noexcept;

    size_t state_count() const noexcept { return len_.size(); }
    size_t edge_count() const noexcept;
    bool empty() const noexcept { return text_len_ == 0; }
    size_t text_length() const noexcept { return text_len_; }

    // Introspection for property tests.
    int32_t suffix_link(int32_t state) const noexcept { return link_[static_cast<size_t>(state)]; }
    int32_t state_len(int32_t state) const noexcept { return len_[static_cast<size_t>(state)]; }

private:
    struct Build {
        std::vector<std::vector<std::pair<uint8_t, int32_t>>> next; // sorted-insensitive during build
        int32_t last = 0;
    };

    void ensure_root();
    void extend_byte(uint8_t c);

    std::vector<int32_t> len_;
    std::vector<int32_t> link_;
    // Finalized layout: per state a 256-bit presence mask and a compact target array.
    std::vector<uint64_t> mask_;          // 4 words per state
    std::vector<uint32_t> edge_offset_;   // per state offset into edge_targets_
    std::vector<int32_t> edge_targets_;
    std::vector<int32_t> root_table_;     // 256 entries
    std::unique_ptr<Build> build_;
    size_t text_len_ = 0;
    bool finalized_ = false;
};

class WorkspacePathTrie {
public:
    WorkspacePathTrie();

    void insert(std::string_view path);
    void finalize();

    int32_t step(int32_t node, uint8_t ch) const noexcept;
    bool is_terminal(int32_t node) const noexcept;
    bool empty() const noexcept { return size_ == 0; }
    size_t path_count() const noexcept { return size_; }

private:
    struct Node {
        std::vector<std::pair<uint8_t, int32_t>> kids;
        bool terminal = false;
    };
    std::vector<Node> nodes_;
    size_t size_ = 0;
};

// Process-wide cache of per-file suffix automata and the workspace path trie.
class EntityGroundingCache {
public:
    static EntityGroundingCache& instance();

    // Returns nullptr when the file cannot be read as an editable text file.
    std::shared_ptr<const SuffixAutomaton> get_file_sam(const std::string& tools_root,
                                                        const std::string& rel_path);
    // Generalized automaton over every editable file (only when the workspace is small).
    std::shared_ptr<const SuffixAutomaton> get_workspace_sam(const std::string& tools_root);
    std::shared_ptr<const WorkspacePathTrie> get_path_trie(const std::string& tools_root);
    // Trie restricted to files whose content contains `needle` (nullptr if not computable).
    std::shared_ptr<const WorkspacePathTrie> get_path_trie_containing(const std::string& tools_root,
                                                                      const std::string& needle);
    void clear();

private:
    struct FileEntry {
        std::string key;
        uint64_t mtime_ns = 0;
        uint64_t size = 0;
        std::shared_ptr<const SuffixAutomaton> sam;
        uint64_t last_used = 0;
    };
    struct TrieEntry {
        std::string root;
        std::chrono::steady_clock::time_point built{};
        std::shared_ptr<const WorkspacePathTrie> trie;
    };
    struct WsSamEntry {
        std::string root;
        std::chrono::steady_clock::time_point built{};
        std::shared_ptr<const SuffixAutomaton> sam;
    };
    std::mutex mu_;
    std::vector<FileEntry> files_;
    std::vector<TrieEntry> tries_;
    std::vector<WsSamEntry> ws_sams_;
    uint64_t tick_ = 0;
    size_t total_bytes_ = 0;
};

struct EntityGroundingOptions {
    std::string tools_root;
    std::string forced_tool_name;
    std::vector<std::string> edit_tools; // extra tool names that behave like edit_file
    bool prompt_opens_think = false;
};

class EntityGroundingTracker {
public:
    EntityGroundingTracker() = default;
    explicit EntityGroundingTracker(EntityGroundingOptions opts);

    bool is_constraining() const noexcept { return cursor_active_; }
    // valid_first_byte[b] is true iff a piece starting with byte b can be accepted now.
    void compute_valid_first_bytes(bool valid_first_byte[256], bool allow_close = true) const noexcept;
    // Pure dry run. EOG and empty pieces are rejected while a value is being constrained.
    bool can_accept_piece(std::string_view piece, bool is_eog, bool allow_close = true) const noexcept;
    // True when the model's highest-logit candidate intends to close the constrained parameter.
    bool should_allow_close(std::string_view top_piece, bool top_is_eog) const noexcept;
    void accept_piece(std::string_view piece);
    // Abandons the current constraint (used when no candidate token would survive).
    void drop_constraint();

    uint64_t masked_steps_count() const noexcept { return masked_steps_; }
    void note_masked_step() noexcept { ++masked_steps_; }
    bool enabled() const noexcept { return static_cast<bool>(opts_); }
    // Last file path resolved by a constrained path argument (for tests / telemetry).
    const std::string& current_path() const noexcept { return current_path_; }

private:
    struct JsonDec {
        uint8_t st = 0;        // 0 normal, 1 after backslash, 2 hex digits, 3 expect '\\', 4 expect 'u'
        uint8_t nhex = 0;
        uint32_t code = 0;
        uint32_t high = 0;     // pending high surrogate
    };
    struct Hyp {
        uint8_t pat = 0;
        uint8_t pos = 0;
        bool start_alive = false;
        int32_t start_state = 0;
        uint32_t start_matched = 0;
        uint32_t start_idx = 0;
    };
    enum class Fmt : uint8_t { Json, Xml, Dsml };
    struct Cursor {
        Fmt fmt = Fmt::Json;
        bool is_path = false;
        bool closed = false;
        bool a_alive = true;
        int32_t a_state = 0;
        uint32_t matched = 0;
        uint32_t consumed = 0;
        uint8_t lead = 2;      // XML only: 0 init, 1 pending CR, 2 done
        JsonDec dec;
        uint8_t nh = 0;
        Hyp hyp[6];
        uint32_t close_start_idx = 0; // content length at the winning closing pattern
    };
    enum class Mode : uint8_t {
        Free, ToolCallStart, Json, MistralName, XmlFnName, XmlBody, XmlKey, XmlPlain,
        DsmlFnName, DsmlBody, DsmlKey, DsmlAttrs, DsmlPlain,
    };
    struct JsonFrame {
        bool is_object = true;
        bool expect_key = true;
        uint8_t role = 0; // role of the current key: 0 other, 1 path, 2 old text, 3 name
    };
    bool cursor_feed(Cursor& c, uint8_t b, std::string* sink, bool allow_close = true) const noexcept;
    bool target_step(const Cursor& c, int32_t st, uint8_t b, int32_t& out) const noexcept;
    bool target_terminal(const Cursor& c, int32_t st) const noexcept;
    bool cp_range_reachable(const Cursor& c, int32_t q, uint32_t cp_lo, uint32_t cp_hi) const noexcept;
    bool json_escape_prefix_viable(const Cursor& c) const noexcept;
    void process_byte(uint8_t b);
    void json_byte(uint8_t b);
    bool start_cursor(Fmt fmt, uint8_t role);
    void finish_cursor(bool valid);
    void enter_mode(Mode m);
    bool is_edit_tool(const std::string& name) const;
    void handle_free(uint8_t b);
    uint8_t role_for_key(const std::string& key) const;

    std::shared_ptr<const EntityGroundingOptions> opts_;
    Mode mode_ = Mode::Free;
    bool in_think_ = false;
    std::string tail_;

    // Tool call context
    std::string tool_name_;
    bool tool_is_edit_ = false;
    bool args_only_ = false;
    std::string key_buf_;
    std::string current_path_;
    std::string captured_old_;
    bool captured_old_overflow_ = false;

    // JSON machine
    std::vector<JsonFrame> frames_;
    uint32_t deep_ = 0; // depth beyond the tracked frame stack
    bool json_in_string_ = false;
    bool json_string_is_key_ = false;
    bool json_string_is_name_ = false;
    JsonDec json_dec_;
    std::string json_str_buf_;

    // Constraint cursor
    bool cursor_active_ = false;
    Cursor cursor_;
    uint8_t cursor_role_ = 0;
    std::string cursor_sink_;
    std::shared_ptr<const SuffixAutomaton> sam_;
    std::shared_ptr<const WorkspacePathTrie> trie_;

    uint64_t masked_steps_ = 0;
};

// Edit-capable tool detection shared by server and tests: true when `fn` (an OpenAI function
// object) has a path-like property and an old-text-like property.
bool tool_schema_is_edit_capable(const JsonValue& fn);
bool is_entity_path_key(std::string_view key);
bool is_entity_old_text_key(std::string_view key);

} // namespace phollama
