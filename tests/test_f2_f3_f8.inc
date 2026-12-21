// F2 / F3 / F8 feature tests. Included from test_all.cpp inside its anonymous namespace.

std::string f238_post(const std::string& path, const std::string& body) {
    return "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + body;
}

std::string f238_get(const std::string& path) {
    return "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
}

void f238_write_file(const std::string& path, const std::string& content) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs << content;
}

std::string f238_read_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// F2 formal check 1: L(A(S)) == Substr(S) (exhaustive positives, exhaustive + random negatives).
void f2_check_sam_language(const std::string& s) {
    phollama::SuffixAutomaton sam;
    sam.build(s);
    const size_t n = s.size();
    if (n == 0) {
        CHECK(sam.empty());
        CHECK(!sam.contains("a"));
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t len = 1; i + len <= n; ++len) {
            CHECK(sam.contains(std::string_view(s).substr(i, len)));
        }
    }
    std::vector<unsigned char> alpha;
    for (unsigned char c : s) {
        if (alpha.size() < 5 && std::find(alpha.begin(), alpha.end(), c) == alpha.end()) alpha.push_back(c);
    }
    alpha.push_back(0x01);
    size_t max_len = 1;
    double total = static_cast<double>(alpha.size());
    while (max_len < 7 && total * static_cast<double>(alpha.size()) <= 400000.0) {
        total *= static_cast<double>(alpha.size());
        ++max_len;
    }
    for (size_t len = 1; len <= max_len; ++len) {
        std::vector<size_t> idx(len, 0);
        while (true) {
            std::string x;
            for (size_t k = 0; k < len; ++k) x.push_back(static_cast<char>(alpha[idx[k]]));
            CHECK(sam.contains(x) == (s.find(x) != std::string::npos));
            size_t k = 0;
            while (k < len && ++idx[k] == alpha.size()) {
                idx[k] = 0;
                ++k;
            }
            if (k == len) break;
        }
    }
    std::mt19937 rng(static_cast<uint32_t>(n * 2654435761u));
    std::vector<unsigned char> bytes(s.begin(), s.end());
    bytes.push_back(0x01);
    for (int it = 0; it < 4000; ++it) {
        const size_t len = 2 + rng() % 11;
        std::string x;
        if (rng() % 2 == 0 && len <= n) {
            x = s.substr(rng() % (n - len + 1), len);
            if (rng() % 2 == 0) x[rng() % x.size()] = static_cast<char>(bytes[rng() % bytes.size()]);
        } else {
            for (size_t k = 0; k < len; ++k) x.push_back(static_cast<char>(bytes[rng() % bytes.size()]));
        }
        CHECK(sam.contains(x) == (s.find(x) != std::string::npos));
    }
}

// F2 formal check 2: Blumer-Crochemore size bounds and DAG / suffix-link invariants.
void f2_check_sam_structure(const std::string& s) {
    phollama::SuffixAutomaton sam;
    sam.build(s);
    const size_t N = s.size();
    const size_t Q = sam.state_count();
    if (N == 1) CHECK(Q == 2);
    if (N >= 2) CHECK(Q <= 2 * N - 1);
    if (N >= 3) CHECK(sam.edge_count() <= 3 * N - 4);
    size_t edges = 0;
    for (int32_t q = 0; q < static_cast<int32_t>(Q); ++q) {
        if (q > 0) {
            const int32_t link = sam.suffix_link(q);
            CHECK(link >= 0 && link < static_cast<int32_t>(Q));
            CHECK(sam.state_len(link) < sam.state_len(q));
            int32_t cur = q;
            size_t hops = 0;
            while (cur != 0 && hops <= Q) {
                cur = sam.suffix_link(cur);
                ++hops;
            }
            CHECK(cur == 0);
        }
        for (int c = 0; c < 256; ++c) {
            const int32_t t = sam.step(q, static_cast<uint8_t>(c));
            if (t < 0) continue;
            ++edges;
            CHECK(t > 0 && t < static_cast<int32_t>(Q));
            CHECK(sam.state_len(t) >= sam.state_len(q) + 1);
        }
    }
    CHECK(edges == sam.edge_count());
}

void test_f2_suffix_automaton_entity_grounding(const std::string& tmp_dir) {
    std::cout << "[F2] Testing suffix-automaton entity-grounded edit-tool decoding (formal SAM invariants, 4 wire formats, escapes, real LlamaEngine E2E)...\n";

    // 1. Formal invariants of the suffix automaton
    const std::vector<std::string> corpora = {
        "abaababaabaab",
        "int main() {\n    if ( alpha == 1 ) {\n\treturn 0;\n    }\n}\n",
        "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xF0\x9F\x99\x82 \xE6\x97\xA5\xE6\x9C\xAC",
        "a",
        "aaaa",
        "",
    };
    for (const auto& s : corpora) {
        f2_check_sam_language(s);
        f2_check_sam_structure(s);
    }
    {
        phollama::SuffixAutomaton g;
        g.extend_generalized("alpha_one");
        g.extend_generalized("beta_two");
        g.finalize();
        for (std::string_view doc : {std::string_view("alpha_one"), std::string_view("beta_two")}) {
            for (size_t i = 0; i < doc.size(); ++i) {
                for (size_t len = 1; i + len <= doc.size(); ++len) CHECK(g.contains(doc.substr(i, len)));
            }
        }
        CHECK(!g.contains("onebeta"));
        CHECK(!g.contains("_oneb"));
        CHECK(!g.contains("eb"));
    }

    // 2. Workspace + streaming tracker over the four tool-call wire formats
    const std::string ws = tmp_dir + "/f2_ws";
    const std::string kSrc = "int main() {\n    if ( alpha == 1 ) {\n        return beta_value;\n    }\n}\n";
    f238_write_file(ws + "/src/a.cpp", kSrc);
    f238_write_file(ws + "/docs/b.md", "hello b\n");
    f238_write_file(ws + "/src/u.txt", "mood: \xF0\x9F\x98\x80 ok\n");

    auto make_tracker = [&](bool opens_think = false) {
        phollama::EntityGroundingOptions o;
        o.tools_root = ws;
        o.prompt_opens_think = opens_think;
        return phollama::EntityGroundingTracker(std::move(o));
    };

    {   // JSON <tool_call>
        auto t = make_tracker();
        t.accept_piece("Sure. <tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"");
        CHECK(t.is_constraining());
        CHECK(t.can_accept_piece("src/a.cpp", false));
        CHECK(t.can_accept_piece("src/", false));
        CHECK(!t.can_accept_piece("src/zzz.cpp", false));
        CHECK(!t.can_accept_piece("src/a\"", false));  // closing quote only on a terminal path
        CHECK(!t.can_accept_piece("x", true));         // EOG rejected while constraining
        CHECK(!t.can_accept_piece("", false));
        t.accept_piece("src/a.cpp\"");
        CHECK(!t.is_constraining());
        t.accept_piece(",\"old_text\":\"");
        CHECK(t.is_constraining());
        CHECK(t.current_path() == "src/a.cpp");
        CHECK(t.can_accept_piece("    if ( alpha", false));
        CHECK(t.can_accept_piece("   if", false));               // 3 spaces + if is a substring
        CHECK(t.can_accept_piece("\\n    if (", false));         // JSON-escaped newline
        CHECK(t.can_accept_piece("\\u000a    if", false));       // \u escape
        CHECK(!t.can_accept_piece("\\t", false));               // tab is not in the file
        CHECK(!t.can_accept_piece("  if(", false));
        CHECK(!t.can_accept_piece("return alpha", false));
        CHECK(!t.can_accept_piece("\"", false));                // empty value is not allowed
        t.accept_piece("beta_value");
        CHECK(t.can_accept_piece("\"", false));
        t.accept_piece("\"");
        CHECK(!t.is_constraining());
    }
    {   // spaced JSON as emitted by the GBNF tool grammar, with a forced / custom-named edit tool
        phollama::EntityGroundingOptions o;
        o.tools_root = ws;
        o.forced_tool_name = "replace_in_file";
        o.edit_tools = {"replace_in_file"};
        phollama::EntityGroundingTracker t(std::move(o));
        t.accept_piece("<tool_call> { \"name\": \"replace_in_file\" , \"arguments\": { \"file_path\" : \"");
        CHECK(t.is_constraining());
        CHECK(t.can_accept_piece("src/a", false));
        CHECK(!t.can_accept_piece("zzz", false));
        CHECK(t.can_accept_piece("s\\u0072", false));      // escaped 'r' continues src/
        CHECK(t.can_accept_piece("s\\u00", false));         // prefix of a viable escape
        CHECK(!t.can_accept_piece("s\\ud", false));         // can only become a surrogate, no trie continuation
        CHECK(!t.can_accept_piece("s\\udbAd", false));
        CHECK(!t.can_accept_piece("src/a.cpp\\", false));    // escape cannot be completed into a valid terminal
    }
    {   // the SAM follows the selected file
        auto t = make_tracker();
        t.accept_piece("<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"docs/b.md\",\"old_text\":\"");
        CHECK(t.is_constraining());
        CHECK(t.can_accept_piece("hello b", false));
        CHECK(!t.can_accept_piece("alpha", false));
    }
    {   // Mistral v15
        auto t = make_tracker();
        t.accept_piece("[TOOL_CALLS]edit_file[ARGS]{\"path\":\"src/a.cpp\",\"old_text\":\"");
        CHECK(t.is_constraining());
        CHECK(t.can_accept_piece("return beta_value", false));
        CHECK(!t.can_accept_piece("return alpha", false));
    }
    {   // Qwen XML with newline padding
        auto t = make_tracker();
        t.accept_piece("<function=edit_file>\n<parameter=path>\nsrc/a.cpp\n</parameter>\n<parameter=old_text>\n");
        CHECK(t.is_constraining());
        CHECK(t.can_accept_piece("    if ( alpha", false));
        CHECK(!t.can_accept_piece("return alpha", false));
        CHECK(!t.can_accept_piece("</", false)); // cannot close before any character matches
        t.accept_piece("    if ( alpha");
        CHECK(!t.should_allow_close(" = 1", false));
        CHECK(t.should_allow_close("\n</parameter>", false));
        CHECK(!t.can_accept_piece("\n</parameter>", false, /*allow_close=*/false));
        CHECK(t.can_accept_piece(" == 1", false, /*allow_close=*/false));
        t.accept_piece(" == 1 )\n</parameter>");
        CHECK(!t.is_constraining());
    }
    {   // DeepSeek DSML V4.1
        auto t = make_tracker();
        t.accept_piece("<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">"
                       "<｜DSML｜ parameter name=\"path\" string=\"true\">src/a.cpp</｜DSML｜ parameter>"
                       "<｜DSML｜ parameter name=\"old_text\" string=\"true\">");
        CHECK(t.is_constraining());
        CHECK(t.current_path() == "src/a.cpp");
        CHECK(t.can_accept_piece("return beta_value", false));
        CHECK(!t.can_accept_piece("return alpha", false));
    }
    {   // <think> immunity
        auto t = make_tracker(/*opens_think=*/true);
        t.accept_piece("let me use <tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"");
        CHECK(!t.is_constraining());
        t.accept_piece("</think>");
        CHECK(!t.is_constraining());
        t.accept_piece("<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"");
        CHECK(t.is_constraining());
    }
    {   // UTF-8 / UTF-16 surrogate pair escapes
        auto t = make_tracker();
        t.accept_piece("<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"src/u.txt\",\"old_text\":\"");
        CHECK(t.is_constraining());
        CHECK(t.can_accept_piece("mood: \\ud83d\\ude00 ok", false));
        CHECK(t.can_accept_piece("mood: \xF0\x9F\x98\x80", false));
        CHECK(!t.can_accept_piece("\\ud83d\\ude01", false));
        CHECK(!t.can_accept_piece("\\ude00", false));
    }
    {   // Safety fallback: dropping the constraint leaves every token acceptable
        auto t = make_tracker();
        t.accept_piece("<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"src/a.cpp\",\"old_text\":\"");
        CHECK(t.is_constraining());
        t.drop_constraint();
        CHECK(!t.is_constraining());
        CHECK(t.can_accept_piece("anything at all", false));
    }

    // 3. Grammar: the path argument is generated before the old-text argument
    {
        auto tools_v = phollama::JsonValue::parse(R"([{"type":"function","function":{"name":"edit_file","parameters":{
            "type":"object",
            "properties":{"old_string":{"type":"string"},"path":{"type":"string"}},
            "required":["old_string","path"]}}}])");
        auto g = phollama::tools_to_gbnf(tools_v.as_array(), "edit_file", /*lazy=*/false, phollama::ToolCallFormat::Json);
        const size_t p_path = g.grammar.find("\\\"path\\\"");
        const size_t p_old = g.grammar.find("\\\"old_string\\\"");
        CHECK(p_path != std::string::npos && p_old != std::string::npos);
        CHECK(p_path < p_old);
        CHECK(phollama::tool_schema_is_edit_capable(tools_v.as_array()[0].at_or_null("function")));
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 4. Real LlamaEngine + HttpServer: the generated old_string is always a substring of the real file
    {
        std::string gguf_path = tmp_dir + "/toy-f2.gguf";
        create_toy_gguf_llama_model(gguf_path, 2718);
        phollama::EngineLoadOptions lopts;
        lopts.context_size = 1024;
        lopts.n_parallel = 1;
        auto reg = std::make_shared<phollama::ModelRegistry>(lopts, 1);
        reg->register_model(gguf_path, "toy-f2", true);

        phollama::ServerConfig scfg;
        scfg.enable_local_tools = true;
        scfg.tools_workdir = ws;
        phollama::HttpServer srv(*reg, scfg);

        const std::string body = R"({
            "model": "toy-f2",
            "messages": [{"role": "user", "content": "Edit the file"}],
            "max_tokens": 600,
            "temperature": 0.0,
            "tools": [{"type": "function", "function": {"name": "replace_in_file",
                "parameters": {"type": "object",
                    "properties": {"old_string": {"type": "string"}, "file_path": {"type": "string"}},
                    "required": ["file_path", "old_string"]}}}],
            "tool_choice": {"type": "function", "function": {"name": "replace_in_file"}}
        })";
        auto resp_j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, f238_post("/v1/chat/completions", body))));
        const auto& choice = resp_j.at_or_null("choices").as_array().at(0);
                CHECK(choice.at_or_null("finish_reason").as_string() == "tool_calls");
        const auto& tc = choice.at_or_null("message").at_or_null("tool_calls").as_array().at(0);
        CHECK(tc.at_or_null("function").at_or_null("name").as_string() == "replace_in_file");
        auto args = phollama::JsonValue::parse(tc.at_or_null("function").at_or_null("arguments").as_string());
        const std::string fpath = args.at_or_null("file_path").as_string();
        const std::string old_s = args.at_or_null("old_string").as_string();
        CHECK(fpath == "src/a.cpp" || fpath == "docs/b.md" || fpath == "src/u.txt");
        CHECK(!old_s.empty());
        std::string content;
        std::string err;
        CHECK(phollama::read_workspace_text_file_exact(ws, fpath, content, nullptr, err));
        CHECK(content.find(old_s) != std::string::npos);  // zero-hallucination guarantee

        // The very same arguments must apply cleanly through the real edit tool (alias keys)
        phollama::ServerConfig tcfg;
        tcfg.enable_local_tools = true;
        tcfg.tools_workdir = ws;
        phollama::ToolRuntime rt(tcfg);
        phollama::JsonObject ea;
        ea["file_path"] = fpath;
        ea["old_string"] = old_s;
        ea["new_string"] = "REPLACED";
        ea["replace_all"] = true;
        auto er = rt.execute_tool("edit_file", phollama::JsonValue(std::move(ea)));
        CHECK(er.ok);
        CHECK(f238_read_file(ws + "/" + fpath).find("REPLACED") != std::string::npos);
    }
#endif
}

// Deterministic mock engine for F3: streams a scripted tool-calling reply and models a prefix KV cache.
class MockSpecEngine final : public phollama::InferenceEngine {
public:
    MockSpecEngine() {
        meta_.model_name = "mock-spec";
        meta_.architecture = "qwen2";
        meta_.format = "gguf";
        meta_.vocab_size = 1000;
        meta_.max_context_tokens = 16384;
        meta_.is_photon = false;
        meta_.supports_prefix_cache = true;
    }
    void set_script(std::string text, std::string tail, int tail_delay_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        script_ = std::move(text);
        tail_ = std::move(tail);
        tail_delay_ms_ = tail_delay_ms;
    }
    double last_gen_end_epoch_s() const {
        std::lock_guard<std::mutex> lk(mu_);
        return gen_end_epoch_s_;
    }
    int preprefill_calls() const {
        std::lock_guard<std::mutex> lk(mu_);
        return preprefill_calls_;
    }
    const phollama::ModelMetadata& metadata() const override { return meta_; }
    std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
        std::vector<uint32_t> ids;
        ids.reserve(text.size() + 1);
        for (unsigned char c : text) ids.push_back(static_cast<uint32_t>(c) + 1u);
        if (ids.empty()) ids.push_back(1u);
        return ids;
    }
    std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
    std::string format_chat(const std::vector<phollama::ChatMessage>& msgs, const phollama::JsonArray&, bool) const override {
        std::string out;
        for (const auto& m : msgs) {
            out += "[" + m.role + "]" + m.content;
            for (const auto& tc : m.tool_calls) {
                const auto& fn = tc.at_or_null("function");
                out += "{" + fn.at_or_null("name").as_string() + ":" + fn.at_or_null("arguments").as_string() + "}";
            }
            out += "\n";
        }
        return out + "[assistant]";
    }
    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
        return phollama::parse_assistant_output_text(raw);
    }
    std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
    std::string inspect_report() const override { return "MockSpecEngine\n"; }

    phollama::GenerationResult generate(const std::vector<uint32_t>& prompt,
                                        const phollama::SamplingParams& sp,
                                        const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
        size_t cached = 0;
        std::string script;
        std::string tail;
        int tail_delay = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            size_t lcp = 0;
            while (lcp < prompt.size() && lcp < cache_.size() && prompt[lcp] == cache_[lcp]) ++lcp;
            cached = prompt.empty() ? 0 : std::min(lcp, prompt.size() - 1);
            cache_ = prompt;
            if (sp.max_tokens == 0) ++preprefill_calls_;
            script = script_;
            tail = tail_;
            tail_delay = tail_delay_ms_;
        }
        phollama::GenerationResult res;
        res.stats.prompt_tokens = prompt.size();
        res.stats.cached_prompt_tokens = cached;
        res.stats.is_photon = false;
        res.stats.backend = "mock";
        res.stats.architecture = "qwen2";
        if (sp.max_tokens == 0) {
            res.finish_reason = "length";
            return res;
        }
        res.finish_reason = "stop";
        uint32_t tid = 10;
        auto emit = [&](const std::string& piece) {
            res.text += piece;
            res.token_ids.push_back(tid++);
            return !on_token || on_token(tid, piece);
        };
        bool go = true;
        for (size_t i = 0; i < script.size() && go; i += 9) {
            go = emit(script.substr(i, 9));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (go && !tail.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(tail_delay));
            emit(tail);
        }
        res.stats.completion_tokens = res.token_ids.size();
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_end_epoch_s_ = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        }
        return res;
    }

private:
    phollama::ModelMetadata meta_;
    mutable std::mutex mu_;
    mutable std::vector<uint32_t> cache_;
    mutable int preprefill_calls_ = 0;
    mutable double gen_end_epoch_s_ = 0.0;
    std::string script_;
    std::string tail_;
    int tail_delay_ms_ = 0;
};

void test_f3_speculative_tools_and_kv_preprefill(const std::string& tmp_dir) {
    std::cout << "[F3] Testing speculative read-only tools (PASTE + SWAN), approval boundary, mutation linearizability, next-turn KV pre-prefill...\n";
    namespace fs = std::filesystem;

    const std::string ws = tmp_dir + "/f3_ws";
    f238_write_file(ws + "/src/target.txt", "line1\nline2\nline3\nline4\n");
    f238_write_file(ws + "/notes.txt", "v1\n");
    const std::string mcp_py = tmp_dir + "/f3_mock_mcp.py";
    const std::string mcp_log = tmp_dir + "/f3_mcp_rt.log";
    const std::string mcp_log_http = tmp_dir + "/f3_mcp_http.log";
    f238_write_file(mcp_py, R"PY(import sys, json, time
log_path = sys.argv[1]
def log(name):
    with open(log_path, "a") as f:
        f.write(json.dumps({"tool": name, "t": time.time()}) + "\n")
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "spec", "version": "1"}}}), flush=True)
    elif m == "tools/list":
        schema = {"type": "object", "properties": {"q": {"type": "string"}}}
        tools = [
            {"name": "slow_readonly_lookup", "description": "slow", "inputSchema": schema, "annotations": {"readOnlyHint": True}},
            {"name": "mutating_op", "description": "m", "inputSchema": schema, "annotations": {"readOnlyHint": False}},
            {"name": "destructive_ro", "description": "d", "inputSchema": schema, "annotations": {"readOnlyHint": True, "destructiveHint": True}},
            {"name": "plain_op", "description": "p", "inputSchema": schema},
        ]
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"tools": tools}}), flush=True)
    elif m == "tools/call":
        name = msg["params"]["name"]
        log(name)
        if name == "slow_readonly_lookup":
            time.sleep(0.12)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "result-for-" + name}], "isError": False}}), flush=True)
)PY");

    auto read_log_lines = [](const std::string& p) {
        std::vector<phollama::JsonValue> out;
        std::ifstream ifs(p);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) out.push_back(phollama::JsonValue::parse(line));
        }
        return out;
    };

    // --- Part A: ToolRuntime level (approval boundary + mutation-epoch linearizability) ---
    {
        phollama::ServerConfig cfg;
        cfg.enable_local_tools = true;
        cfg.enable_shell_tool = true;
        cfg.enable_mcp_stdio = true;
        cfg.tools_workdir = ws;
        cfg.tool_timeout_ms = 5000;
        phollama::ToolRuntime rt(cfg);

        phollama::JsonObject body;
        body["name"] = "spec";
        body["transport"] = "stdio";
        body["command"] = "python3";
        phollama::JsonArray margs;
        margs.emplace_back(mcp_py);
        margs.emplace_back(mcp_log);
        body["args"] = std::move(margs);
        phollama::McpServerStatus st = rt.add_mcp_server(phollama::JsonValue(std::move(body)));
        CHECK(st.status == "connected");
        auto exposed = [&](const std::string& orig) {
            for (const auto& t : st.tools) {
                if (t.original_name == orig) return t.exposed_name;
            }
            CHECK(false);
            return std::string();
        };
        const std::string slow = exposed("slow_readonly_lookup");
        const std::string mut = exposed("mutating_op");
        const std::string destr = exposed("destructive_ro");
        const std::string plain = exposed("plain_op");
        for (const auto& t : st.tools) {
            CHECK(t.read_only == (t.original_name == "slow_readonly_lookup"));
        }

        // Approval boundary isolation
        for (const char* n : {"read_file", "list_dir", "search_files", "web_fetch", "web_search"}) {
            CHECK(rt.is_speculatable_readonly_tool(n));
        }
        for (const char* n : {"write_file", "edit_file", "run_shell", "unknown_tool"}) {
            CHECK(!rt.is_speculatable_readonly_tool(n));
        }
        CHECK(rt.is_speculatable_readonly_tool(slow));
        CHECK(!rt.is_speculatable_readonly_tool(mut));
        CHECK(!rt.is_speculatable_readonly_tool(destr));
        CHECK(!rt.is_speculatable_readonly_tool(plain));

        phollama::JsonObject w;
        w["path"] = "unsafe_created.txt";
        w["content"] = "x";
        rt.speculate_readonly_tool("write_file", phollama::JsonValue(std::move(w)));
        phollama::JsonObject e;
        e["path"] = "notes.txt";
        e["old_text"] = "v1";
        e["new_text"] = "HACK";
        rt.speculate_readonly_tool("edit_file", phollama::JsonValue(std::move(e)));
        phollama::JsonObject sh;
        sh["command"] = "touch unsafe_shell.txt";
        rt.speculate_readonly_tool("run_shell", phollama::JsonValue(std::move(sh)));
        rt.speculate_readonly_tool(mut, phollama::JsonValue(phollama::JsonObject{}));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(rt.speculative_stats().paste_rejected_unsafe == 4);
        CHECK(rt.speculative_stats().paste_enqueued == 0);
        CHECK(!fs::exists(ws + "/unsafe_created.txt"));
        CHECK(!fs::exists(ws + "/unsafe_shell.txt"));
        CHECK(f238_read_file(ws + "/notes.txt") == "v1\n");
        for (const auto& l : read_log_lines(mcp_log)) CHECK(l.at_or_null("tool").as_string() != "mutating_op");

        // Mutation-epoch linearizability: a pre-computed v1 result must never be served after the write
        phollama::JsonObject rf;
        rf["path"] = "notes.txt";
        rt.speculate_swan_path("notes.txt");
        rt.speculate_readonly_tool("read_file", phollama::JsonValue(rf));
        phollama::ToolExecutionResult pre;
        CHECK(rt.wait_for_speculated_result("read_file", phollama::JsonValue(rf), 3000, pre));
        CHECK(pre.ok && pre.content == "1: v1\n");
        for (int i = 0; i < 150 && rt.speculative_stats().swan_prefetches < 1; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        CHECK(rt.speculative_stats().swan_prefetches >= 1);
        auto sam1 = phollama::EntityGroundingCache::instance().get_file_sam(ws, "notes.txt");
        CHECK(sam1 && sam1->contains("v1"));

        phollama::JsonObject wr;
        wr["path"] = "notes.txt";
        wr["content"] = "v2\n";
        CHECK(rt.execute_tool("write_file", phollama::JsonValue(std::move(wr))).ok);
        auto after = rt.execute_tool("read_file", phollama::JsonValue(rf));
        CHECK(after.ok && after.content == "1: v2\n");
        auto sam2 = phollama::EntityGroundingCache::instance().get_file_sam(ws, "notes.txt");
        CHECK(sam2 && sam2->contains("v2") && !sam2->contains("v1"));

        // Same property for edit_file (alias keys)
        rt.speculate_readonly_tool("read_file", phollama::JsonValue(rf));
        CHECK(rt.wait_for_speculated_result("read_file", phollama::JsonValue(rf), 3000, pre));
        CHECK(pre.content == "1: v2\n");
        phollama::JsonObject ed;
        ed["file_path"] = "notes.txt";
        ed["old_string"] = "v2";
        ed["new_string"] = "v3";
        CHECK(rt.execute_tool("edit_file", phollama::JsonValue(std::move(ed))).ok);
        auto after2 = rt.execute_tool("read_file", phollama::JsonValue(rf));
        CHECK(after2.ok && after2.content == "1: v3\n");
    }

    // --- Part B: HttpServer end to end (streaming tap, PASTE/SWAN hits, next-turn KV pre-prefill) ---
    {
        auto eng = std::make_shared<MockSpecEngine>();
        phollama::ModelRegistry reg;
        reg.register_external_engine(eng, "mock-spec");
        phollama::ServerConfig scfg;
        scfg.enable_local_tools = true;
        scfg.enable_mcp_stdio = true;
        scfg.tools_workdir = ws;
        scfg.tool_timeout_ms = 5000;
        phollama::HttpServer srv(reg, scfg);

        phollama::JsonObject add;
        add["name"] = "spec";
        add["transport"] = "stdio";
        add["command"] = "python3";
        phollama::JsonArray aargs;
        aargs.emplace_back(mcp_py);
        aargs.emplace_back(mcp_log_http);
        add["args"] = std::move(aargs);
        std::string r_add = http_request_socketpair(srv, f238_post("/v1/mcp/servers", phollama::JsonValue(std::move(add)).dump()));
        CHECK(r_add.find("200 OK") != std::string::npos);
        const std::string sid = phollama::JsonValue::parse(extract_http_body(r_add)).at_or_null("server").at_or_null("id").as_string();
        CHECK(!sid.empty());
        const std::string slow_name = "mcp__" + sid + "__slow_readonly_lookup";
        const std::string mut_name = "mcp__" + sid + "__mutating_op";

        auto stats_json = [&]() {
            return phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, f238_get("/v1/tools"))));
        };
        auto stat = [&](const char* key) { return stats_json().at_or_null("speculative_stats").at_or_null(key).as_int(0); };
        {
            auto jt = stats_json();
            bool saw_slow = false;
            bool saw_mut = false;
            for (const auto& t : jt.at_or_null("tools").as_array()) {
                const std::string n = t.at_or_null("name").as_string();
                if (n == slow_name) {
                    saw_slow = true;
                    CHECK(!t.at_or_null("requires_approval").as_bool(true));
                    CHECK(t.at_or_null("read_only").as_bool(false));
                }
                if (n == mut_name) {
                    saw_mut = true;
                    CHECK(t.at_or_null("requires_approval").as_bool(false));
                    CHECK(!t.at_or_null("read_only").as_bool(true));
                }
            }
            CHECK(saw_slow && saw_mut);
        }

        auto tool_def = [](const std::string& name, const std::string& props) {
            return R"({"type":"function","function":{"name":")" + name + R"(","parameters":{"type":"object","properties":)" + props + "}}}";
        };
        const std::string tools_json = "[" + tool_def("read_file", R"({"path":{"type":"string"},"start_line":{"type":"integer"},"end_line":{"type":"integer"}})") + "," +
                                       tool_def(slow_name, R"({"q":{"type":"string"}})") + "]";

        // Turn 1 (non-streaming): think mentions a path (SWAN), two read-only tool calls close during generation (PASTE)
        eng->set_script("<think>I should read src/target.txt first, then look up alpha.</think>Checking."
                        "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/target.txt\",\"start_line\":2,\"end_line\":3}}</tool_call>"
                        "<tool_call>{\"name\":\"" + slow_name + "\",\"arguments\":{\"q\":\"alpha\"}}</tool_call>",
                        "Done.", 600);
        const std::string t1_body = R"({"model":"mock-spec","messages":[{"role":"user","content":"Investigate the target"}],"tools":)" + tools_json + R"(,"max_tokens":512})";
        auto j1 = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, f238_post("/v1/chat/completions", t1_body))));
        const auto& msg1 = j1.at_or_null("choices").as_array().at(0).at_or_null("message");
        const auto& tcs1 = msg1.at_or_null("tool_calls").as_array();
        CHECK(tcs1.size() == 2);
        CHECK(j1.at_or_null("choices").as_array().at(0).at_or_null("finish_reason").as_string() == "tool_calls");

        // The slow MCP tool started while the model was still generating (overlap), exactly once
        {
            auto lines = read_log_lines(mcp_log_http);
            size_t n_slow = 0;
            double t_slow = 0.0;
            for (const auto& l : lines) {
                CHECK(l.at_or_null("tool").as_string() != "mutating_op");
                if (l.at_or_null("tool").as_string() == "slow_readonly_lookup") {
                    ++n_slow;
                    t_slow = l.at_or_null("t").as_double();
                }
            }
            CHECK(n_slow == 1);
            CHECK(t_slow > 0.0 && t_slow < eng->last_gen_end_epoch_s() - 0.2);
        }
        CHECK(stat("swan_prefetches") >= 1);
        CHECK(stat("paste_enqueued") >= 2);

        // Background next-turn KV pre-prefill ran (max_tokens == 0) after the response was sent
        for (int i = 0; i < 400 && stat("kv_pre_prefills") < 1; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        CHECK(stat("kv_pre_prefills") >= 1);
        CHECK(eng->preprefill_calls() >= 1);

        // The client now runs the tools through the server: PASTE hits, then a SWAN hit for a narrower read
        auto exec = [&](const std::string& name, const std::string& args_json) {
            const std::string b = "{\"name\":\"" + name + "\",\"arguments\":" + args_json + "}";
            auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, f238_post("/v1/tools/execute", b))));
            CHECK(j.at_or_null("ok").as_bool(false));
            return j.at_or_null("content").as_string();
        };
        const int64_t hits_before = stat("paste_hits");
        const std::string out_read = exec("read_file", R"({"path":"src/target.txt","start_line":2,"end_line":3})");
        CHECK(out_read == "2: line2\n3: line3\n");
        const std::string out_slow = exec(slow_name, R"({"q":"alpha"})");
        CHECK(out_slow == "result-for-slow_readonly_lookup");
        CHECK(stat("paste_hits") >= hits_before + 2);
        const int64_t swan_before = stat("swan_hits");
        CHECK(exec("read_file", R"({"path":"src/target.txt","start_line":1,"end_line":2})") == "1: line1\n2: line2\n");
        CHECK(stat("swan_hits") > swan_before);
        {
            size_t n_slow = 0;
            for (const auto& l : read_log_lines(mcp_log_http)) {
                if (l.at_or_null("tool").as_string() == "slow_readonly_lookup") ++n_slow;
            }
            CHECK(n_slow == 1);  // the client call was served from the speculative result
        }

        // Turn 2: the exact next-turn prompt was pre-filled, so (almost) the whole prompt is cached
        {
            phollama::JsonArray msgs;
            phollama::JsonObject u;
            u["role"] = "user";
            u["content"] = "Investigate the target";
            msgs.emplace_back(std::move(u));
            phollama::JsonObject a;
            a["role"] = "assistant";
            a["content"] = msg1.at_or_null("content").as_string();
            a["tool_calls"] = msg1.at_or_null("tool_calls");
            msgs.emplace_back(std::move(a));
            const std::string contents[2] = {out_read, out_slow};
            for (size_t i = 0; i < 2; ++i) {
                phollama::JsonObject t;
                t["role"] = "tool";
                t["tool_call_id"] = tcs1[i].at_or_null("id").as_string();
                t["content"] = contents[i];
                msgs.emplace_back(std::move(t));
            }
            phollama::JsonObject req;
            req["model"] = "mock-spec";
            req["messages"] = std::move(msgs);
            req["tools"] = phollama::JsonValue::parse(tools_json);
            req["max_tokens"] = 512;
            auto j2 = phollama::JsonValue::parse(extract_http_body(
                http_request_socketpair(srv, f238_post("/v1/chat/completions", phollama::JsonValue(std::move(req)).dump()))));
            const int64_t prompt_toks = j2.at_or_null("usage").at_or_null("prompt_tokens").as_int(0);
            const int64_t cached_toks = j2.at_or_null("usage").at_or_null("prompt_tokens_details").at_or_null("cached_tokens").as_int(0);
            CHECK(prompt_toks > 100);
            CHECK(cached_toks >= prompt_toks - 1);
        }

        // Streaming path uses the same tap: new arguments => new PASTE entries
        {
            const int64_t enq_before = stat("paste_enqueued");
            eng->set_script("Plan.<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/target.txt\",\"start_line\":1,\"end_line\":1}}</tool_call>"
                            "<tool_call>{\"name\":\"" + slow_name + "\",\"arguments\":{\"q\":\"beta\"}}</tool_call>",
                            "Done.", 200);
            const std::string sbody = R"({"model":"mock-spec","stream":true,"messages":[{"role":"user","content":"Again"}],"tools":)" + tools_json + R"(,"max_tokens":512})";
            std::string raw = http_request_socketpair(srv, f238_post("/v1/chat/completions", sbody));
            CHECK(raw.find("data: [DONE]") != std::string::npos);
            CHECK(raw.find("<tool_call>") == std::string::npos);
            CHECK(stat("paste_enqueued") >= enq_before + 2);
        }
    }
}

// ---------------------------------------------------------------------------
// F8 helpers: synthetic llama_state_seq blobs
// ---------------------------------------------------------------------------

template <typename T>
void f8_put(std::vector<uint8_t>& out, T v) {
    const size_t off = out.size();
    out.resize(off + sizeof(T));
    std::memcpy(out.data() + off, &v, sizeof(T));
}

// Value stored for (layer, token position, element j): deterministic and position dependent.
float f8_val(uint32_t layer, int32_t pos, uint32_t j, int32_t spike_pos) {
    float v = static_cast<float>(pos) * 10.0f + static_cast<float>(j) + static_cast<float>(layer) * 1000.0f;
    if (pos == spike_pos) v *= 100.0f;
    return v;
}

std::vector<uint8_t> f8_build_fake_seq_blob(const std::vector<int32_t>& cell_pos,
                                            bool with_ext,
                                            bool v_trans,
                                            uint32_t n_layer,
                                            uint32_t dim,
                                            int32_t spike_pos = -1) {
    std::vector<uint8_t> out;
    const uint32_t cells = static_cast<uint32_t>(cell_pos.size());
    f8_put<uint32_t>(out, 0xaf143cd8u);
    f8_put<int32_t>(out, 0);
    f8_put<uint32_t>(out, 1u);
    f8_put<uint32_t>(out, cells);
    for (uint32_t c = 0; c < cells; ++c) {
        f8_put<int32_t>(out, cell_pos[c]);
        f8_put<uint32_t>(out, 1u);
        if (with_ext) {
            for (int k = 0; k < 12; ++k) out.push_back(0);
        }
        f8_put<int32_t>(out, 0);
    }
    f8_put<uint32_t>(out, v_trans ? 1u : 0u);
    f8_put<uint32_t>(out, n_layer);
    f8_put<uint32_t>(out, 0u);
    f8_put<uint32_t>(out, 0u);
    for (uint32_t l = 0; l < n_layer; ++l) {
        f8_put<int32_t>(out, 0);
        f8_put<uint64_t>(out, static_cast<uint64_t>(dim) * 4u);
        for (uint32_t c = 0; c < cells; ++c) {
            for (uint32_t j = 0; j < dim; ++j) f8_put<float>(out, f8_val(l, cell_pos[c], j, spike_pos));
        }
    }
    for (uint32_t l = 0; l < n_layer; ++l) {
        f8_put<int32_t>(out, 0);
        if (!v_trans) {
            f8_put<uint64_t>(out, static_cast<uint64_t>(dim) * 4u);
            for (uint32_t c = 0; c < cells; ++c) {
                for (uint32_t j = 0; j < dim; ++j) f8_put<float>(out, -f8_val(l, cell_pos[c], j, spike_pos));
            }
        } else {
            f8_put<uint32_t>(out, 4u);
            f8_put<uint32_t>(out, dim);
            for (uint32_t j = 0; j < dim; ++j) {
                for (uint32_t c = 0; c < cells; ++c) f8_put<float>(out, -f8_val(l, cell_pos[c], j, spike_pos));
            }
        }
    }
    return out;
}

// Reads the sliced blob back and verifies every K/V value against f8_val (the spike position is skipped).
void f8_verify_sliced_blob(const std::vector<uint8_t>& blob,
                           bool with_ext,
                           bool v_trans,
                           uint32_t n_layer,
                           uint32_t dim,
                           int32_t p_start,
                           int32_t p_end,
                           int32_t spike_pos) {
    size_t cur = 0;
    auto rd = [&](auto& v) {
        CHECK(cur + sizeof(v) <= blob.size());
        std::memcpy(&v, blob.data() + cur, sizeof(v));
        cur += sizeof(v);
    };
    uint32_t magic = 0, n_stream = 0, cells = 0;
    int32_t seq = 0;
    rd(magic);
    rd(seq);
    rd(n_stream);
    rd(cells);
    CHECK(magic == 0xaf143cd8u && n_stream == 1u);
    CHECK(cells == static_cast<uint32_t>(p_end - p_start));
    for (uint32_t c = 0; c < cells; ++c) {
        int32_t pos = 0;
        uint32_t nseq = 0;
        int32_t sid = 0;
        rd(pos);
        rd(nseq);
        if (with_ext) cur += 12;
        rd(sid);
        CHECK(pos == p_start + static_cast<int32_t>(c));
        CHECK(nseq == 1u);
    }
    uint32_t vt = 0, nl = 0, rk = 0, rv = 0;
    rd(vt);
    rd(nl);
    rd(rk);
    rd(rv);
    CHECK(vt == (v_trans ? 1u : 0u) && nl == n_layer);
    auto pos_of = [&](uint32_t c) { return p_start + static_cast<int32_t>(c); };
    for (uint32_t l = 0; l < n_layer; ++l) {
        int32_t ty = 0;
        uint64_t row = 0;
        rd(ty);
        rd(row);
        CHECK(ty == 0 && row == static_cast<uint64_t>(dim) * 4u);
        for (uint32_t c = 0; c < cells; ++c) {
            for (uint32_t j = 0; j < dim; ++j) {
                float v = 0.0f;
                rd(v);
                CHECK(v == f8_val(l, pos_of(c), j, spike_pos));
            }
        }
    }
    for (uint32_t l = 0; l < n_layer; ++l) {
        int32_t ty = 0;
        rd(ty);
        if (!v_trans) {
            uint64_t row = 0;
            rd(row);
            CHECK(row == static_cast<uint64_t>(dim) * 4u);
            for (uint32_t c = 0; c < cells; ++c) {
                for (uint32_t j = 0; j < dim; ++j) {
                    float v = 0.0f;
                    rd(v);
                    CHECK(v == -f8_val(l, pos_of(c), j, spike_pos));
                }
            }
        } else {
            uint32_t el = 0, nv = 0;
            rd(el);
            rd(nv);
            CHECK(el == 4u && nv == dim);
            for (uint32_t j = 0; j < dim; ++j) {
                for (uint32_t c = 0; c < cells; ++c) {
                    float v = 0.0f;
                    rd(v);
                    CHECK(v == -f8_val(l, pos_of(c), j, spike_pos));
                }
            }
        }
    }
    CHECK(cur == blob.size());  // exact end of buffer
}

void test_f8_cacheblend_modular_kv_composition(const std::string& tmp_dir) {
    std::cout << "[F8] Testing non-prefix modular KV (Winnowing invariants, state slicing, store/disk persistence, CacheBlend composition on a real LlamaEngine)...\n";
    namespace fs = std::filesystem;

    // 1. Winnowing chunking invariants
    {
        auto make_doc = [](uint32_t seed, size_t n) {
            std::mt19937 r(seed);
            std::vector<uint32_t> d(n);
            for (auto& t : d) t = 100 + (r() % 4000);
            return d;
        };
        const std::vector<uint32_t> structural = {7};
        const std::vector<uint32_t> A = make_doc(11, 600), B = make_doc(22, 600), C = make_doc(33, 600);
        std::vector<uint32_t> A2 = make_doc(44, 37);  // prefix edit of A with a different length
        A2.insert(A2.end(), A.begin() + 40, A.end());
        A2.insert(A2.end(), {5001, 5002, 5003});

        auto cat = [](std::initializer_list<const std::vector<uint32_t>*> docs) {
            std::vector<uint32_t> out;
            for (const auto* d : docs) {
                out.insert(out.end(), d->begin(), d->end());
                out.push_back(7);
            }
            return out;
        };
        const auto t_abc = cat({&A, &B, &C});
        const auto t_a2bc = cat({&A2, &B, &C});
        const auto t_cba = cat({&C, &B, &A});

        for (const auto* t : {&t_abc, &t_a2bc, &t_cba}) {
            // coverage (no gaps, no overlaps) + determinism
            const auto spans = phollama::segment_tokens_modular(*t, structural);
            CHECK(!spans.empty());
            size_t pos = 0;
            for (const auto& s : spans) {
                CHECK(s.start == pos && s.length > 0);
                CHECK(s.hash == phollama::KvDiskCache::compute_tokens_hash(t->data() + s.start, s.length));
                pos += s.length;
            }
            CHECK(pos == t->size());
            const auto again = phollama::segment_tokens_modular(*t, structural);
            CHECK(again.size() == spans.size());
            for (size_t i = 0; i < spans.size(); ++i) CHECK(again[i].start == spans[i].start && again[i].hash == spans[i].hash);
            // minimum anchor spacing horizon + 1 (the artificial cut at 0 is not an anchor)
            const auto raw = phollama::segment_tokens_modular(*t, structural, 48, 1u << 20);
            for (size_t i = 2; i < raw.size(); ++i) CHECK(raw[i].start - raw[i - 1].start >= 49);
        }

        // shift invariance: document B is cut identically wherever it sits, whatever precedes it
        auto interior_cuts = [&](const std::vector<uint32_t>& t, size_t b_start) {
            std::vector<std::pair<size_t, uint64_t>> out;  // (cut relative to B start, hash of the span starting there)
            const auto spans = phollama::segment_tokens_modular(t, structural, 48, 1u << 20);
            for (const auto& s : spans) {
                if (s.start >= b_start + 52 && s.start + s.length + 52 <= b_start + B.size()) {
                    out.emplace_back(s.start - b_start, s.hash);
                }
            }
            return out;
        };
        const auto i_abc = interior_cuts(t_abc, A.size() + 1);
        const auto i_a2bc = interior_cuts(t_a2bc, A2.size() + 1);
        const auto i_cba = interior_cuts(t_cba, C.size() + 1);
        CHECK(i_abc.size() >= 2);  // the comparison is not vacuous
        CHECK(i_abc == i_a2bc);
        CHECK(i_abc == i_cba);
    }

    // 2. State slicing on synthetic llama_state_seq blobs (ring-buffer wraparound, ext cells, V transposed)
    {
        const uint32_t dim = 8, n_layer = 2;
        std::vector<int32_t> cell_pos;
        for (int32_t p = 10; p < 20; ++p) cell_pos.push_back(p);  // physical wraparound: 10..19 stored before 0..9
        for (int32_t p = 0; p < 10; ++p) cell_pos.push_back(p);
        for (bool with_ext : {false, true}) {
            for (bool v_trans : {false, true}) {
                const auto blob = f8_build_fake_seq_blob(cell_pos, with_ext, v_trans, n_layer, dim, /*spike_pos=*/9);
                std::vector<uint8_t> chunk;
                uint16_t hk_off = 0, hk_len = 0;
                CHECK(phollama::slice_llama_seq_state_chunk(blob, 5, 15, chunk, &hk_off, &hk_len));
                f8_verify_sliced_blob(chunk, with_ext, v_trans, n_layer, dim, 5, 15, 9);
                CHECK(hk_len > 0 && static_cast<size_t>(hk_off) + hk_len <= 10);
                CHECK(hk_off <= 4 && 4 < static_cast<size_t>(hk_off) + hk_len);  // window covers the energy spike (offset 4)

                // negative cases leave the outputs untouched
                std::vector<uint8_t> sentinel = {9};
                auto bad = blob;
                bad.pop_back();
                CHECK(!phollama::slice_llama_seq_state_chunk(bad, 5, 15, sentinel));
                CHECK(!phollama::slice_llama_seq_state_chunk(blob, 15, 15, sentinel));
                CHECK(!phollama::slice_llama_seq_state_chunk(blob, 15, 25, sentinel));  // beyond the cached range
                CHECK(sentinel.size() == 1 && sentinel[0] == 9);
            }
        }
        // a hole in the position range is rejected
        std::vector<int32_t> holey = cell_pos;
        holey.erase(std::find(holey.begin(), holey.end(), 7));
        std::vector<uint8_t> out_h;
        CHECK(!phollama::slice_llama_seq_state_chunk(f8_build_fake_seq_blob(holey, false, false, n_layer, dim), 5, 12, out_h));

        // PHCB footer round trip
        const auto blob = f8_build_fake_seq_blob(cell_pos, false, false, n_layer, dim);
        auto wrapped = phollama::encode_modular_kv_chunk_blob(blob, 123, 4, 5);
        std::vector<uint8_t> back;
        uint32_t orig = 0;
        uint16_t ho = 0, hl = 0;
        CHECK(phollama::decode_modular_kv_chunk_blob(wrapped, back, orig, ho, hl));
        CHECK(back == blob && orig == 123 && ho == 4 && hl == 5);
        wrapped.back() ^= 0xFF;
        CHECK(!phollama::decode_modular_kv_chunk_blob(wrapped, back, orig, ho, hl));
        CHECK(!phollama::decode_modular_kv_chunk_blob(std::vector<uint8_t>(5, 0), back, orig, ho, hl));
    }

    // 3. Modular disk persistence and the RAM LRU store
    {
        const std::string dir = tmp_dir + "/f8_disk";
        std::vector<uint32_t> toks(60);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<uint32_t>(300 + i);
        std::vector<uint8_t> blob(1000, 0x5A);
        {
            phollama::KvDiskCache dc(dir, 0xABCDEF, 64ULL << 20);
            CHECK(dc.save_modular_chunk(toks, 50, 3, 4, blob));
            CHECK(dc.has_modular_chunk(toks.data(), toks.size()));
            uint32_t o = 0;
            uint16_t a = 0, b = 0;
            std::vector<uint8_t> got;
            CHECK(dc.load_modular_chunk(toks.data(), toks.size(), o, a, b, got));
            CHECK(got == blob && o == 50 && a == 3 && b == 4);
            // modular chunks never act as prefix entries
            phollama::DiskKvEntryMeta m;
            size_t lcp = 0;
            CHECK(!dc.find_best_match(toks, true, 1, m, lcp));
            CHECK(!dc.has_exact_entry(toks));
        }
        {
            phollama::KvDiskCache dc2(dir, 0xABCDEF, 64ULL << 20);  // rescan from disk
            CHECK(dc2.has_modular_chunk(toks.data(), toks.size()));
            std::vector<uint32_t> other(toks);
            other[3] ^= 1;
            CHECK(!dc2.has_modular_chunk(other.data(), other.size()));

            phollama::ModularKvStore from_disk(1u << 20, &dc2);
            phollama::ModularKvStore::Entry e;
            CHECK(from_disk.contains(toks.data(), toks.size()));
            CHECK(from_disk.get(toks.data(), toks.size(), e));
            CHECK(e.orig_start_pos == 50 && e.hkvd_offset == 3 && e.hkvd_len == 4 && *e.blob == blob);
            CHECK(from_disk.ram_entry_count() == 1);
        }
        phollama::ModularKvStore lru(2500, nullptr);
        auto mk = [&](uint32_t seed) {
            std::vector<uint32_t> t(4);
            for (size_t i = 0; i < 4; ++i) t[i] = seed * 10 + static_cast<uint32_t>(i);
            return t;
        };
        const auto t1 = mk(1), t2 = mk(2), t3 = mk(3);
        lru.put(t1, 0, 0, 0, blob);
        lru.put(t2, 0, 0, 0, blob);
        phollama::ModularKvStore::Entry en;
        CHECK(lru.get(t1.data(), t1.size(), en));  // touch t1 so t2 becomes the LRU victim
        lru.put(t3, 0, 0, 0, blob);
        CHECK(lru.contains(t1.data(), t1.size()));
        CHECK(!lru.contains(t2.data(), t2.size()));
        CHECK(lru.contains(t3.data(), t3.size()));
        CHECK(lru.ram_bytes() <= 2500);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 4. Real LlamaEngine: reordered documents and a disk-restored modular KV reuse
    {
        const std::string gguf_path = tmp_dir + "/toy-f8.gguf";
        create_toy_gguf_llama_model(gguf_path, 1618);
        const std::string kv_dir = tmp_dir + "/f8_kv";

        phollama::EngineLoadOptions o;
        o.context_size = 1024;
        o.n_parallel = 1;
        o.enable_prefix_cache = true;
        o.enable_modular_kv = true;
        o.persist_kv_cache = true;
        o.kv_cache_dir = kv_dir;
        auto eng = phollama::load_engine(gguf_path, o);

        auto make_doc = [](uint32_t seed, uint32_t first, size_t n) {
            std::mt19937 r(seed);
            std::vector<uint32_t> d(n);
            for (auto& t : d) t = 100 + (r() % 161);  // byte tokens >= 100, never structural
            d[0] = first;                              // documents never share their first token
            return d;
        };
        const auto S = make_doc(1, 110, 48), A = make_doc(2, 120, 96), B = make_doc(3, 130, 96), C = make_doc(4, 140, 96),
                   Q = make_doc(5, 150, 16);
        auto build = [&](const std::vector<const std::vector<uint32_t>*>& docs) {
            std::vector<uint32_t> p = {1};
            p.insert(p.end(), S.begin(), S.end());
            p.push_back(3);
            for (const auto* d : docs) {
                p.insert(p.end(), d->begin(), d->end());
                p.push_back(3);
            }
            p.insert(p.end(), Q.begin(), Q.end());
            return p;
        };
        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 1;

        const auto p1 = build({&A, &B, &C});
        auto r1 = eng->generate(p1, sp);
        CHECK(!r1.stats.modular_kv_cache_hit);
        CHECK(r1.token_ids.size() == 1);

        // chunks are persisted asynchronously: [BOS S sep] [A sep] [B sep] [C sep]
        auto count_mod_files = [&]() {
            size_t n = 0;
            std::error_code ec;
            for (const auto& de : fs::directory_iterator(kv_dir, ec)) {
                if (de.path().filename().string().find("_mod_") != std::string::npos) ++n;
            }
            return n;
        };
        for (int i = 0; i < 250 && count_mod_files() < 4; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(count_mod_files() >= 4);

        // (a) reordered documents: the shared prefix covers only [BOS S sep]; the rest is non-prefix reuse
        const auto p2 = build({&C, &B, &A});
        auto r2 = eng->generate(p2, sp);
        CHECK(r2.stats.modular_kv_cache_hit);
        CHECK(r2.stats.modular_kv_chunks_matched == 3);
        CHECK(r2.stats.modular_kv_reused_tokens >= 240);
        CHECK(r2.stats.modular_kv_recomputed_tokens > 0);
        CHECK(r2.stats.modular_kv_recomputed_tokens * 4 < r2.stats.modular_kv_reused_tokens);  // ~12.5% recompute
        CHECK(r2.stats.cached_prompt_tokens == 50 + r2.stats.modular_kv_reused_tokens);

        // numerical fidelity of the composed KV against a cold full prefill (modular KV disabled)
        std::vector<float> lg_mod, lg_ref;
        CHECK(eng->eval_next_logits(p2, lg_mod));
        phollama::EngineLoadOptions ro = o;
        ro.enable_modular_kv = false;
        ro.persist_kv_cache = false;
        auto ref = phollama::load_engine(gguf_path, ro);
        CHECK(ref->eval_next_logits(p2, lg_ref));
        CHECK(lg_mod.size() == lg_ref.size() && !lg_ref.empty());
        double dot = 0.0, n1 = 0.0, n2 = 0.0, err = 0.0;
        size_t am_mod = 0, am_ref = 0;
        for (size_t i = 0; i < lg_ref.size(); ++i) {
            CHECK(std::isfinite(lg_mod[i]) && std::isfinite(lg_ref[i]));
            dot += static_cast<double>(lg_mod[i]) * lg_ref[i];
            n1 += static_cast<double>(lg_mod[i]) * lg_mod[i];
            n2 += static_cast<double>(lg_ref[i]) * lg_ref[i];
            err += (static_cast<double>(lg_mod[i]) - lg_ref[i]) * (static_cast<double>(lg_mod[i]) - lg_ref[i]);
            if (lg_mod[i] > lg_mod[am_mod]) am_mod = i;
            if (lg_ref[i] > lg_ref[am_ref]) am_ref = i;
        }
        const double cosine = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
        std::cout << "  [F8] fidelity vs cold prefill: cosine=" << cosine << " rel_l2=" << std::sqrt(err / (n2 + 1e-30))
                  << " top1_match=" << (am_mod == am_ref ? "yes" : "no") << " reused=" << r2.stats.modular_kv_reused_tokens
                  << " recomputed=" << r2.stats.modular_kv_recomputed_tokens << "\n";
        CHECK(cosine >= 0.90);

        // (b) a modified first document, after the RAM state is dropped: chunks come back from disk
        eng->clear_prefix_cache();
        auto A2 = A;
        for (size_t i = 0; i < 10; ++i) A2[i] = 100 + ((A2[i] - 100 + 7) % 161);
        A2[0] = 125;
        const auto p3 = build({&A2, &B, &C});
        auto r3 = eng->generate(p3, sp);
        CHECK(r3.stats.modular_kv_cache_hit);
        CHECK(r3.stats.modular_kv_chunks_matched >= 3);
        CHECK(r3.stats.modular_kv_reused_tokens >= 200);
    }
#endif
}
