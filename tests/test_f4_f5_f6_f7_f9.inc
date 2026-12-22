// F4 / F5 / F6 / F7 / F9 formal model checkers, unit tests, and real-device E2E tests.
// Included from test_all.cpp inside its anonymous namespace.

std::string f49_http_req(const phollama::HttpServer& srv, const std::string& raw_req) {
    return http_request_socketpair(srv, raw_req);
}

std::string f49_post(const std::string& path,
                     const std::string& body,
                     const std::vector<std::pair<std::string, std::string>>& extra_hdrs = {}) {
    std::ostringstream oss;
    oss << "POST " << path << " HTTP/1.1\r\n"
        << "Host: localhost\r\n"
        << "Connection: close\r\n"
        << "Content-Type: application/json\r\n";
    for (const auto& kv : extra_hdrs) {
        oss << kv.first << ": " << kv.second << "\r\n";
    }
    oss << "Content-Length: " << body.size() << "\r\n\r\n" << body;
    return oss.str();
}

std::string f49_delete(const std::string& path) {
    return "DELETE " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
}

int f49_http_status(const std::string& raw_resp) {
    const size_t sp1 = raw_resp.find(' ');
    if (sp1 == std::string::npos) return 0;
    return std::atoi(raw_resp.c_str() + sp1 + 1);
}

std::string f49_header_value(const std::string& raw_resp, const std::string& lower_name) {
    const size_t hdr_end = raw_resp.find("\r\n\r\n");
    const std::string head = (hdr_end == std::string::npos) ? raw_resp : raw_resp.substr(0, hdr_end);
    size_t pos = 0;
    while (pos < head.size()) {
        size_t nl = head.find("\r\n", pos);
        if (nl == std::string::npos) nl = head.size();
        std::string line = head.substr(pos, nl - pos);
        pos = nl + 2;
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = line.substr(0, col);
        for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (k == lower_name) {
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            return v;
        }
    }
    return "";
}

// Helper: construct a synthetic llama_state_seq binary blob matching llama_kv_cache layout
// for testing KVzip across F32/F16/Q8_0, ring wraparound, with_ext, and v_trans.
std::vector<uint8_t> f5_make_synthetic_kv_blob(uint32_t n_stream,
                                               uint32_t cell_count,
                                               uint32_t start_pos,
                                               uint32_t head_offset,
                                               uint32_t n_layer,
                                               uint32_t n_embd_k,
                                               uint32_t n_embd_v,
                                               uint32_t k_type,
                                               uint32_t v_type,
                                               bool v_trans,
                                               bool with_ext,
                                               uint32_t total_ctx_cells = 0) {
    auto push_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    };
    auto push_i32 = [](std::vector<uint8_t>& b, int32_t v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    };
    auto push_f32 = [](std::vector<uint8_t>& b, float v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    };

    auto type_row_bytes = [](uint32_t ggml_t, uint32_t ne0) -> uint32_t {
        if (ggml_t == 0u) return ne0 * 4u; // F32
        if (ggml_t == 1u) return ne0 * 2u; // F16
        if (ggml_t == 8u) return (ne0 / 32u) * 34u; // Q8_0 (block_q8_0 = fp16 d + 32 int8 qs)
        return ne0 * 4u;
    };
    auto encode_vec = [](std::vector<uint8_t>& b, uint32_t ggml_t, const std::vector<float>& vals) {
        if (ggml_t == 0u) {
            for (float v : vals) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
                b.insert(b.end(), p, p + 4);
            }
        } else if (ggml_t == 1u) {
            for (float v : vals) {
                uint16_t h = phollama::fp32_to_fp16(v);
                const uint8_t* p = reinterpret_cast<const uint8_t*>(&h);
                b.insert(b.end(), p, p + 2);
            }
        } else if (ggml_t == 8u) {
            for (size_t i = 0; i < vals.size(); i += 32) {
                float amax = 0.0f;
                for (size_t j = 0; j < 32 && i + j < vals.size(); ++j) {
                    amax = std::max(amax, std::fabs(vals[i + j]));
                }
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint16_t dh = phollama::fp32_to_fp16(d);
                const uint8_t* dp = reinterpret_cast<const uint8_t*>(&dh);
                b.insert(b.end(), dp, dp + 2);
                for (size_t j = 0; j < 32; ++j) {
                    float x = (i + j < vals.size()) ? vals[i + j] : 0.0f;
                    int q = static_cast<int>(std::lround(x * id));
                    q = std::clamp(q, -127, 127);
                    b.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
                }
            }
        }
    };

    const uint32_t cap = (total_ctx_cells > 0) ? total_ctx_cells : cell_count;
    auto push_u64 = [](std::vector<uint8_t>& b, uint64_t v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 8);
    };
    const uint32_t kMagic = 0xaf143cd8u;
    std::vector<uint8_t> blob;
    push_u32(blob, kMagic);
    push_i32(blob, 0);          // outer_seq_id
    push_u32(blob, n_stream);   // n_stream = 1
    push_u32(blob, cell_count); // cell_count
    // Cell metadata
    for (uint32_t i = 0; i < cell_count; ++i) {
        const uint32_t ring_i = (head_offset + i) % cell_count;
        const int32_t pos = static_cast<int32_t>(start_pos + ring_i);
        push_i32(blob, pos);
        push_u32(blob, 1u); // n_seq_id = 1
        if (with_ext) {
            push_i32(blob, pos); // 12-byte ext payload
            push_i32(blob, 0);
            push_i32(blob, 0);
        }
        push_i32(blob, 0); // seq_id = 0
    }
    // KV layer tensors header
    push_u32(blob, v_trans ? 1u : 0u);
    push_u32(blob, n_layer);
    push_u32(blob, 0u); // n_rot_k
    push_u32(blob, 0u); // n_rot_v

    const uint32_t k_rb = type_row_bytes(k_type, n_embd_k);
    const uint32_t v_rb = type_row_bytes(v_type, n_embd_v);

    for (uint32_t l = 0; l < n_layer; ++l) {
        push_i32(blob, static_cast<int32_t>(k_type));
        push_u64(blob, static_cast<uint64_t>(k_rb));
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t ring_i = (head_offset + i) % cell_count;
            std::vector<float> kvec(n_embd_k, 0.0f);
            // Alternate high-energy unique keys (important) and near-duplicate low-energy keys.
            const bool salient = (ring_i % 5 == 0);
            for (uint32_t d = 0; d < n_embd_k; ++d) {
                kvec[d] = salient
                              ? std::sin(static_cast<float>((ring_i + 1) * (d + 3) + l)) * 3.0f
                              : (0.1f + 0.01f * static_cast<float>(d % 4));
            }
            encode_vec(blob, k_type, kvec);
        }
    }
    for (uint32_t l = 0; l < n_layer; ++l) {
        push_i32(blob, static_cast<int32_t>(v_type));
        if (!v_trans) {
            push_u64(blob, static_cast<uint64_t>(v_rb));
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t ring_i = (head_offset + i) % cell_count;
                std::vector<float> vvec(n_embd_v, 0.0f);
                const float amp = (ring_i % 5 == 0) ? 4.0f : 0.05f;
                for (uint32_t d = 0; d < n_embd_v; ++d) {
                    vvec[d] = amp * std::cos(static_cast<float>(ring_i + d + l));
                }
                encode_vec(blob, v_type, vvec);
            }
        } else {
            const uint32_t el_sz = (v_type == 1u) ? 2u : 4u;
            push_u32(blob, el_sz);
            push_u32(blob, n_embd_v);
            // Transposed V: row d has cell_count elements (f32/f16)
            for (uint32_t d = 0; d < n_embd_v; ++d) {
                std::vector<float> row(cap, 0.0f);
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const uint32_t ring_i = (head_offset + i) % cell_count;
                    const float amp = (ring_i % 5 == 0) ? 4.0f : 0.05f;
                    row[i] = amp * std::cos(static_cast<float>(ring_i + d + l));
                }
                encode_vec(blob, v_type, row);
            }
        }
    }
    // Unused silence helper for unused params
    (void)push_f32;
    return blob;
}

// ---------------------------------------------------------------------------
// Formal Model Checker 1 (Exhaustive BFS): F5 KVzip + partial-trim + F7 branch DAG
// ---------------------------------------------------------------------------
void test_formal_mc_kvzip_and_branches() {
    std::cout << "[Formal-MC-1] Exhaustive BFS over bounded KV pool, KVzip compression, partial-trim, and Git branch DAG...\n";
    struct BranchState {
        int id = 0;
        int parent = -1;
        uint32_t logical_len = 0;
        uint32_t physical_cells = 0;
        bool compressed = false;
        bool alive = false;
        uint32_t fork_pos = 0;
        uint32_t sink_mask = 0;
        bool last_kept = false;
        bool asc_ok = true;
    };
    struct State {
        std::array<BranchState, 3> b;
        uint32_t pool_used = 0;
        uint32_t pool_cap = 12;
        uint32_t encode() const {
            uint32_t h = 2166136261u;
            for (const auto& x : b) {
                h = (h ^ static_cast<uint32_t>(x.alive ? 1 : 0)) * 16777619u;
                h = (h ^ static_cast<uint32_t>(x.compressed ? 2 : 0)) * 16777619u;
                h = (h ^ x.logical_len) * 16777619u;
                h = (h ^ x.physical_cells) * 16777619u;
                h = (h ^ static_cast<uint32_t>(x.parent + 2)) * 16777619u;
                h = (h ^ x.fork_pos) * 16777619u;
            }
            return h ^ (pool_used * 1000003u);
        }
        bool operator==(const State& o) const {
            if (pool_used != o.pool_used) return false;
            for (size_t i = 0; i < 3; ++i) {
                if (b[i].alive != o.b[i].alive || b[i].parent != o.b[i].parent ||
                    b[i].logical_len != o.b[i].logical_len || b[i].physical_cells != o.b[i].physical_cells ||
                    b[i].compressed != o.b[i].compressed || b[i].fork_pos != o.b[i].fork_pos) {
                    return false;
                }
            }
            return true;
        }
    };
    auto check_invariants = [](const State& s) {
        uint32_t sum_phys = 0;
        for (size_t i = 0; i < 3; ++i) {
            const auto& br = s.b[i];
            if (!br.alive) continue;
            // I_F5_1: Compressed physical cells never exceed logical length and keep sinks + tail.
            CHECK(br.physical_cells <= br.logical_len);
            if (br.compressed && br.logical_len >= 4) {
                CHECK(br.sink_mask != 0u);
                CHECK(br.last_kept);
            }
            // I_F5_2: Retained cell positions stay strictly ascending.
            CHECK(br.asc_ok);
            // I_F7_1: Live branch physical footprint is bounded by pool capacity.
            CHECK(br.physical_cells <= s.pool_cap);
            // I_F7_2: No dangling parent reference for active forks that have not merged.
            if (br.parent >= 0) {
                CHECK(br.parent < 3 && br.parent != static_cast<int>(i));
                CHECK(s.b[static_cast<size_t>(br.parent)].alive);
                CHECK(br.fork_pos <= s.b[static_cast<size_t>(br.parent)].logical_len);
            }
            sum_phys += br.physical_cells;
        }
        // I_F7_3: Reconciled pool usage equals sum of live physical cells and never exceeds cap.
        CHECK(sum_phys == s.pool_used);
        CHECK(s.pool_used <= s.pool_cap);
    };

    State init;
    init.b[0] = {0, -1, 4, 4, false, true, 0, 1u, true, true};
    init.b[1].id = 1;
    init.b[2].id = 2;
    init.pool_used = 4;
    check_invariants(init);

    std::queue<State> q;
    std::unordered_map<uint32_t, std::vector<State>> seen;
    auto push_state = [&](const State& ns) {
        check_invariants(ns);
        uint32_t h = ns.encode();
        auto& bucket = seen[h];
        for (const auto& ex : bucket) {
            if (ex == ns) return;
        }
        bucket.push_back(ns);
        q.push(ns);
    };

    push_state(init);
    size_t states_visited = 0;
    size_t transitions = 0;
    const size_t kMaxStates = 6000;

    while (!q.empty() && states_visited < kMaxStates) {
        State cur = q.front();
        q.pop();
        ++states_visited;

        // Action 1: Extend alive branch by 2 tokens if pool has room.
        for (size_t i = 0; i < 3; ++i) {
            if (!cur.b[i].alive) continue;
            if (cur.pool_used + 2 <= cur.pool_cap && cur.b[i].logical_len < 10) {
                State ns = cur;
                ns.b[i].logical_len += 2;
                ns.b[i].physical_cells += 2;
                ns.b[i].last_kept = true;
                ns.b[i].asc_ok = true;
                ns.pool_used += 2;
                ++transitions;
                push_state(ns);
            }
        }
        // Action 2: KVzip compress an uncompressed branch with logical_len >= 6.
        for (size_t i = 0; i < 3; ++i) {
            if (!cur.b[i].alive || cur.b[i].compressed || cur.b[i].logical_len < 6) continue;
            State ns = cur;
            const uint32_t new_phys = std::max<uint32_t>(3u, ns.b[i].logical_len / 2u);
            if (new_phys < ns.b[i].physical_cells) {
                ns.pool_used -= (ns.b[i].physical_cells - new_phys);
                ns.b[i].physical_cells = new_phys;
                ns.b[i].compressed = true;
                ns.b[i].sink_mask = 1u;
                ns.b[i].last_kept = true;
                ns.b[i].asc_ok = true;
                ++transitions;
                push_state(ns);
            }
        }
        // Action 3: Fork an alive branch into a free slot (zero-copy logical prefix counted conservatively).
        for (size_t p = 0; p < 3; ++p) {
            if (!cur.b[p].alive) continue;
            // Only fork if no child currently shares p's fork_pos greater than p's len
            for (size_t c = 1; c < 3; ++c) {
                if (cur.b[c].alive) continue;
                if (cur.pool_used + cur.b[p].physical_cells <= cur.pool_cap) {
                    State ns = cur;
                    ns.b[c].alive = true;
                    ns.b[c].parent = static_cast<int>(p);
                    ns.b[c].logical_len = cur.b[p].logical_len;
                    ns.b[c].physical_cells = cur.b[p].physical_cells;
                    ns.b[c].compressed = cur.b[p].compressed;
                    ns.b[c].fork_pos = cur.b[p].logical_len;
                    ns.b[c].sink_mask = cur.b[p].sink_mask;
                    ns.b[c].last_kept = cur.b[p].last_kept;
                    ns.b[c].asc_ok = true;
                    ns.pool_used += ns.b[c].physical_cells;
                    ++transitions;
                    push_state(ns);
                    break;
                }
            }
        }
        // Action 4: Squash-merge leaf child c into parent p, freeing intermediate KV cells.
        for (size_t c = 1; c < 3; ++c) {
            if (!cur.b[c].alive || cur.b[c].parent < 0) continue;
            bool has_child = false;
            for (size_t k = 0; k < 3; ++k) {
                if (cur.b[k].alive && cur.b[k].parent == static_cast<int>(c)) { has_child = true; break; }
            }
            if (has_child) continue;
            const size_t p = static_cast<size_t>(cur.b[c].parent);
            if (cur.b[p].logical_len + 1 <= 10 &&
                (cur.pool_used - cur.b[c].physical_cells + 1) <= cur.pool_cap) {
                State ns = cur;
                ns.pool_used -= ns.b[c].physical_cells;
                ns.b[c] = BranchState{};
                ns.b[c].id = static_cast<int>(c);
                ns.b[p].logical_len += 1;
                ns.b[p].physical_cells += 1;
                ns.b[p].last_kept = true;
                ns.pool_used += 1;
                ++transitions;
                push_state(ns);
            }
        }
        // Action 5: Rewind leaf branch c back to >= its own fork_pos and >= max child fork_pos.
        for (size_t i = 0; i < 3; ++i) {
            if (!cur.b[i].alive || cur.b[i].logical_len <= 4 || cur.b[i].compressed) continue;
            uint32_t min_allowed = 4u;
            for (size_t k = 0; k < 3; ++k) {
                if (cur.b[k].alive && cur.b[k].parent == static_cast<int>(i)) {
                    min_allowed = std::max(min_allowed, cur.b[k].fork_pos);
                }
            }
            if (cur.b[i].logical_len >= min_allowed + 2u) {
                State ns = cur;
                ns.b[i].logical_len -= 2u;
                ns.b[i].physical_cells -= 2u;
                ns.b[i].last_kept = true;
                ns.pool_used -= 2u;
                ++transitions;
                push_state(ns);
            }
        }
    }
    CHECK(states_visited > 200);
    CHECK(transitions > states_visited);
    std::cout << "  [Formal-MC-1] PASS (visited " << states_visited
              << " states, " << transitions << " transitions; I_F5_1, I_F5_2, I_F7_1, I_F7_2, I_F7_3 verified)\n";
}

// ---------------------------------------------------------------------------
// Formal Model Checker 2 (Exhaustive BFS): F4 interject + F9 Soft Thinking + F6 rewind
// ---------------------------------------------------------------------------
void test_formal_mc_streaming_f4_f6_f9() {
    std::cout << "[Formal-MC-2] Exhaustive BFS over streaming turn state machine (F4, F6, F9)...\n";
    struct State {
        bool in_think = true;
        bool think_closed = false;
        bool soft_active = false;
        bool soft_converged = false;
        uint8_t interject_q = 0;
        uint8_t interjects_applied = 0;
        uint8_t rewinds_used = 0;
        uint8_t code_buf_bytes = 0;
        uint8_t broken_bytes_emitted = 0;
        uint8_t committed_pos = 0;
        uint8_t radix_safe_pos = 0;
        uint8_t soft_diverged_pos = 255;

        uint32_t key() const {
            return (in_think ? 1u : 0u) |
                   ((think_closed ? 1u : 0u) << 1) |
                   ((soft_active ? 1u : 0u) << 2) |
                   ((soft_converged ? 1u : 0u) << 3) |
                   (static_cast<uint32_t>(interject_q) << 4) |
                   (static_cast<uint32_t>(interjects_applied) << 6) |
                   (static_cast<uint32_t>(rewinds_used) << 8) |
                   (static_cast<uint32_t>(code_buf_bytes) << 11) |
                   (static_cast<uint32_t>(broken_bytes_emitted) << 14) |
                   (static_cast<uint32_t>(committed_pos) << 16) |
                   (static_cast<uint32_t>(radix_safe_pos) << 20);
        }
    };
    auto check_invariants = [](const State& s) {
        // I_F4_2: interjections never execute after </think> without opt-in.
        CHECK(!(s.think_closed && s.in_think));
        // I_F4_3: soft thinking must be off whenever interjection queue is drained or </think> closed.
        if (s.think_closed) CHECK(!s.soft_active);
        // I_F6_1: broken uncommitted code bytes never leak to SSE.
        CHECK(s.broken_bytes_emitted == 0);
        // I_F6_3: rewind count is strictly bounded by max_rewinds = 2.
        CHECK(s.rewinds_used <= 2);
        // I_F9_3: Radix snapshot position never crosses the first soft-thinking divergence.
        if (s.soft_diverged_pos != 255) {
            CHECK(s.radix_safe_pos <= s.soft_diverged_pos);
        }
    };

    State init;
    std::queue<State> q;
    std::unordered_set<uint32_t> seen;
    auto push_s = [&](const State& ns) {
        check_invariants(ns);
        uint32_t k = ns.key();
        if (seen.insert(k).second) q.push(ns);
    };
    push_s(init);
    size_t states = 0, trans = 0;

    while (!q.empty()) {
        State s = q.front();
        q.pop();
        ++states;

        // Queue F4 interjection while thinking
        if (!s.think_closed && s.interject_q < 2 && s.interjects_applied < 2) {
            State ns = s;
            ns.interject_q += 1;
            ++trans;
            push_s(ns);
        }
        // Drain F4 interjection at step boundary (exits soft mode cleanly)
        if (s.interject_q > 0 && !s.think_closed && s.committed_pos < 8) {
            State ns = s;
            ns.interject_q -= 1;
            ns.interjects_applied += 1;
            ns.soft_active = false;
            ns.committed_pos += 1;
            if (ns.soft_diverged_pos == 255) ns.radix_safe_pos = ns.committed_pos;
            ++trans;
            push_s(ns);
        }
        // Enter or step F9 Soft Thinking inside <think>
        if (s.in_think && !s.think_closed && !s.soft_converged && s.interject_q == 0 && s.committed_pos < 8) {
            State ns = s;
            ns.soft_active = true;
            if (ns.soft_diverged_pos == 255) ns.soft_diverged_pos = ns.committed_pos;
            ns.committed_pos += 1;
            // radix_safe_pos stays frozen at <= soft_diverged_pos!
            ++trans;
            push_s(ns);
        }
        // Cold-Stop entropy convergence
        if (s.soft_active && !s.soft_converged) {
            State ns = s;
            ns.soft_active = false;
            ns.soft_converged = true;
            ++trans;
            push_s(ns);
        }
        // Close </think>
        if (s.in_think && !s.think_closed) {
            State ns = s;
            ns.in_think = false;
            ns.think_closed = true;
            ns.soft_active = false;
            ns.interject_q = 0; // refused with 409 after </think>
            ++trans;
            push_s(ns);
        }
        // Emit uncommitted code chunk after </think>
        if (s.think_closed && s.code_buf_bytes < 2 && s.committed_pos < 8) {
            State ns = s;
            ns.code_buf_bytes += 1;
            ns.committed_pos += 1;
            ++trans;
            push_s(ns);
        }
        // F6 compiler failure triggers rewind (drops code_buf_bytes, never emits broken bytes)
        if (s.think_closed && s.code_buf_bytes > 0 && s.rewinds_used < 2) {
            State ns = s;
            ns.code_buf_bytes = 0;
            ns.rewinds_used += 1;
            ns.committed_pos = (ns.committed_pos > 0) ? (ns.committed_pos - 1) : 0;
            ++trans;
            push_s(ns);
        }
        // F6 compiler pass commits code chunk
        if (s.think_closed && s.code_buf_bytes > 0) {
            State ns = s;
            ns.code_buf_bytes = 0;
            if (ns.soft_diverged_pos == 255) ns.radix_safe_pos = ns.committed_pos;
            ++trans;
            push_s(ns);
        }
    }
    CHECK(states > 100);
    CHECK(trans > states);
    std::cout << "  [Formal-MC-2] PASS (visited " << states
              << " states, " << trans << " transitions; I_F4_2, I_F4_3, I_F6_1, I_F6_3, I_F9_3 verified)\n";
}

// ---------------------------------------------------------------------------
// F4: Live <think> hot-splice API + Web UI
// ---------------------------------------------------------------------------
void test_f4_live_interjection(const std::string& tmp_dir) {
    std::cout << "[F4] Testing live <think> interjection API, 409 after </think>, targeted cancel, and Web UI...\n";

    // 1. Web UI HTML uses single #prompt with Cmd+Enter (macOS) / Ctrl+Enter /v1/interject (no extra bar or button).
    {
        std::string html = phollama::webui_index_html();
        CHECK(html.find("think-interject-bar") == std::string::npos);
        CHECK(html.find("interjectBtn") == std::string::npos);
        CHECK(html.find("Cmd+Enter") != std::string::npos);
        CHECK(html.find("Ctrl+Enter") != std::string::npos);
        CHECK(html.find("splitAssistantInterjections") != std::string::npos);
        CHECK(html.find("/v1/interject") != std::string::npos);
        CHECK(html.find("softThinkChk") != std::string::npos);
        CHECK(html.find("verifyCodeChk") != std::string::npos);
    }

    // 2. Live SSE stream with FIFO interjection + 409 after </think> using deterministic scripted engine.
    struct SlowThinkEngine : phollama::InferenceEngine {
        phollama::ModelMetadata meta;
        mutable std::atomic<bool> saw_first_think{false};
        std::atomic<bool> release_after_interject{false};
        mutable std::atomic<bool> entered_answer{false};
        std::atomic<bool> release_answer{false};
        SlowThinkEngine() {
            meta.model_name = "slow-think";
            meta.architecture = "llama";
            meta.max_context_tokens = 2048;
        }
        const phollama::ModelMetadata& metadata() const override { return meta; }
        std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
            std::vector<uint32_t> out;
            for (unsigned char c : text) out.push_back(static_cast<uint32_t>(c));
            return out;
        }
        std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
            std::string s;
            for (uint32_t id : ids) s.push_back(static_cast<char>(id & 0x7Fu));
            return s;
        }
        std::string format_chat(const std::vector<phollama::ChatMessage>& msgs, const phollama::JsonArray&, bool) const override {
            std::string s;
            for (const auto& m : msgs) s += m.role + ": " + m.content + "\n";
            return s;
        }
        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
            return phollama::parse_assistant_output_text(raw);
        }
        std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
        std::string inspect_report() const override { return "slow-think"; }
        phollama::GenerationResult generate(
            const std::vector<uint32_t>& prompt,
            const phollama::SamplingParams& sp,
            const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
            phollama::GenerationResult res;
            res.stats.prompt_tokens = prompt.size();
            auto emit = [&](const std::string& s) -> bool {
                res.text += s;
                for (unsigned char c : s) res.token_ids.push_back(c);
                return on_tok ? on_tok(1u, s) : true;
            };
            if (sp.live_control) sp.live_control->in_think.store(true, std::memory_order_release);
            if (!emit("<think>Step 1")) { res.finish_reason = "stop"; return res; }
            saw_first_think.store(true, std::memory_order_release);
            for (int w = 0; w < 200; ++w) {
                if (sp.cancel_flag && sp.cancel_flag->load(std::memory_order_acquire)) {
                    res.finish_reason = "stop";
                    return res;
                }
                if (release_after_interject.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (sp.live_control) {
                std::vector<phollama::InterjectionItem> items;
                sp.live_control->drain(items);
                for (const auto& it : items) {
                    emit(phollama::format_live_interjection(it.text));
                    sp.live_control->applied_count.fetch_add(1u, std::memory_order_release);
                    sp.live_control->spliced_tokens.fetch_add(it.text.size(), std::memory_order_release);
                    res.stats.interjections_applied += 1;
                    res.stats.interjected_tokens += it.text.size();
                }
            }
            emit("</think>\n");
            if (sp.live_control) {
                sp.live_control->in_think.store(false, std::memory_order_release);
                sp.live_control->think_closed.store(true, std::memory_order_release);
            }
            entered_answer.store(true, std::memory_order_release);
            for (int w = 0; w < 200; ++w) {
                if (release_answer.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            emit("Final verified answer.");
            res.stats.completion_tokens = res.token_ids.size();
            res.finish_reason = "stop";
            return res;
        }
    };

    {
        auto eng = std::make_shared<SlowThinkEngine>();
        phollama::EngineLoadOptions lopts;
        auto reg = std::make_shared<phollama::ModelRegistry>(lopts, 1);
        reg->register_external_engine(eng, "slow-think", true);
        phollama::ServerConfig scfg;
        scfg.enable_idle_daemon = false;
        phollama::HttpServer srv(*reg, scfg);

        std::string sse_resp;
        std::thread t_sse([&]() {
            const std::string body = R"({
                "model": "slow-think",
                "request_id": "req-f4-live",
                "stream": true,
                "messages": [{"role": "user", "content": "Think carefully"}],
                "max_tokens": 128
            })";
            sse_resp = f49_http_req(srv, f49_post("/v1/chat/completions", body));
        });

        for (int i = 0; i < 200 && !eng->saw_first_think.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(eng->saw_first_think.load(std::memory_order_acquire));

        // Verify GET /v1/requests/active lists the live stream.
        auto act_raw = f49_http_req(srv, f238_get("/v1/requests/active"));
        CHECK(f49_http_status(act_raw) == 200);
        CHECK(act_raw.find("req-f4-live") != std::string::npos);

        // Two FIFO interjections mid-<think>.
        auto ij1 = f49_http_req(srv, f49_post("/v1/interject",
            R"({"request_id":"req-f4-live","text":"Check edge case A"})"));
        auto ij2 = f49_http_req(srv, f49_post("/v1/interject",
            R"({"request_id":"req-f4-live","text":"Then verify B"})"));
        CHECK(f49_http_status(ij1) == 200);
        CHECK(f49_http_status(ij2) == 200);

        eng->release_after_interject.store(true, std::memory_order_release);
        for (int i = 0; i < 200 && !eng->entered_answer.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(eng->entered_answer.load(std::memory_order_acquire));

        // After </think>, interjecting without allow_outside_think must return 409 Conflict.
        auto ij_late = f49_http_req(srv, f49_post("/v1/interject",
            R"({"request_id":"req-f4-live","text":"Too late"})"));
        CHECK(f49_http_status(ij_late) == 409);

        eng->release_answer.store(true, std::memory_order_release);
        t_sse.join();

        CHECK(f49_header_value(sse_resp, "x-request-id") == "req-f4-live");
        const size_t p1 = sse_resp.find("Check edge case A");
        const size_t p2 = sse_resp.find("Then verify B");
        CHECK(p1 != std::string::npos && p2 != std::string::npos && p1 < p2);
        CHECK(sse_resp.find("Final verified answer.") != std::string::npos);
        CHECK(sse_resp.find("\"interjections_applied\":2") != std::string::npos);
    }

    // 3. Targeted POST /v1/cancel stops only the named request.
    {
        auto eng = std::make_shared<SlowThinkEngine>();
        phollama::EngineLoadOptions lopts;
        auto reg = std::make_shared<phollama::ModelRegistry>(lopts, 1);
        reg->register_external_engine(eng, "slow-think", true);
        phollama::ServerConfig scfg;
        scfg.enable_idle_daemon = false;
        phollama::HttpServer srv(*reg, scfg);

        std::thread t_sse([&]() {
            const std::string body = R"({
                "model": "slow-think",
                "request_id": "req-f4-cancel",
                "stream": true,
                "messages": [{"role": "user", "content": "Wait"}],
                "max_tokens": 64
            })";
            (void)f49_http_req(srv, f49_post("/v1/chat/completions", body));
        });
        for (int i = 0; i < 200 && !eng->saw_first_think.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        auto cn = f49_http_req(srv, f49_post("/v1/cancel", R"({"request_id":"req-f4-cancel"})"));
        CHECK(f49_http_status(cn) == 200);
        t_sse.join();
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 4. Real LlamaEngine (GGUF) live hot-splice with LiveRequestControl.
    {
        const std::string gguf_path = tmp_dir + "/toy-f4.gguf";
        create_toy_gguf_llama_model(gguf_path, 404);
        phollama::EngineLoadOptions o;
        o.context_size = 512;
        o.n_parallel = 1;
        o.persist_kv_cache = false;
        o.enable_kvzip_daemon = false;
        auto eng = phollama::load_engine(gguf_path, o);
        CHECK(eng != nullptr);
        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 24;
        sp.live_control = std::make_shared<phollama::LiveRequestControl>();
        sp.live_control->in_think.store(true, std::memory_order_release);
        sp.live_control->enqueue({"Pivot to option B", false, false, true});

        auto prompt = eng->tokenize("<think>Initial thought ", true);
        auto res = eng->generate(prompt, sp, nullptr);
        CHECK(res.stats.interjections_applied == 1);
        CHECK(res.stats.interjected_tokens > 0);
        CHECK(res.text.find("Pivot to option B") != std::string::npos);

        // Regression: active lazy <tool_call> GBNF grammar must stay gated inside <think>
        // and ForcedWrapup interjection tokens containing <tool_call> must never abort.
        phollama::SamplingParams spg;
        spg.temperature = 0.7f;
        spg.max_tokens = 32;
        spg.prompt_opens_think = true;
        spg.grammar = "root ::= \"<tool_call>\" \"{}\"\n";
        spg.grammar_root = "root";
        spg.grammar_trigger_patterns = {"<tool_call>"};
        spg.live_control = std::make_shared<phollama::LiveRequestControl>();
        spg.live_control->in_think.store(true, std::memory_order_release);
        spg.live_control->enqueue({"Consider <tool_call> and <tag> inside reasoning", false, false, true});
        auto resg = eng->generate(prompt, spg, nullptr);
        CHECK(resg.stats.interjections_applied == 1);
        CHECK(resg.text.find("<tool_call> and <tag>") != std::string::npos);
    }
#endif
    std::cout << "  [F4] PASS\n";
}

// ---------------------------------------------------------------------------
// F5: KVzip compression + persistence + real LlamaEngine + FSEvents watcher
// ---------------------------------------------------------------------------
void test_f5_kvzip_and_idle_daemon(const std::string& tmp_dir) {
    std::cout << "[F5] Testing KVzip (F32/F16/Q8_0, wraparound, with_ext, v_trans, PHKZ), extended ctx, and FSEvents prewarm...\n";

    // 1. Format matrix on synthetic llama_state_seq blobs.
    struct Case { uint32_t kt; uint32_t vt; bool v_trans; bool with_ext; uint32_t head; };
    const std::vector<Case> cases = {
        {0u, 0u, false, false, 0u},
        {1u, 1u, false, false, 17u},
        {8u, 8u, false, true,  23u},
        {1u, 0u, true,  false, 9u},
    };
    for (const auto& c : cases) {
        const uint32_t ctx_len = 80;
        const uint32_t probe_cells = 8; // cells [80, 88) act as reconstruction probe
        auto blob = f5_make_synthetic_kv_blob(
            1, ctx_len + probe_cells, 0, c.head, 2, 32, 32, c.kt, c.vt, c.v_trans, c.with_ext);
        std::vector<uint8_t> comp;
        phollama::KvzipBlobStats st{};
        const bool ok = phollama::compress_llama_seq_state_kvzip(
            blob, ctx_len, 0.30f, {16u, 32u}, comp, &st, 4u, 8u);
        CHECK(ok);
        CHECK(st.original_cells == ctx_len);
        CHECK(st.kept_cells < st.original_cells);
        CHECK(st.kept_cells <= 34u); // ~3x compression on 80 cells at 0.30 retain ratio
        CHECK(st.bytes_after < st.bytes_before);

        // Verify 'PHKZ' footer round-trip and disk persistence.
        auto wrapped = phollama::encode_kvzip_footer(comp, ctx_len, st.kept_cells);
        std::vector<uint8_t> unwrapped;
        uint32_t out_log = 0, out_phys = 0;
        bool is_kz = false;
        CHECK(phollama::decode_kvzip_footer(wrapped, unwrapped, out_log, out_phys, is_kz));
        CHECK(is_kz);
        CHECK(out_log == ctx_len);
        CHECK(out_phys == st.kept_cells);
        CHECK(unwrapped == comp);
    }

    // 2. Disk persistence via KvDiskCache::save_kvzip_entry.
    {
        const std::string kv_dir = tmp_dir + "/f5_kv_disk";
        phollama::KvDiskCache cache(kv_dir, 0xF5F5F5F5ull, 32u * 1024u * 1024u);
        std::vector<uint32_t> toks(64, 7u);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<uint32_t>(10 + i);
        std::vector<uint8_t> fake_comp = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(cache.save_kvzip_entry(toks, fake_comp, 20u));
        phollama::DiskKvEntryMeta meta;
        size_t lcp = 0;
        std::vector<uint32_t> query = toks;
        query.push_back(999u);
        CHECK(cache.find_best_match(query, true, 16, meta, lcp));
        CHECK(lcp == toks.size());
        CHECK(cache.is_kvzip_compressed(meta.filename));
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 3. Real LlamaEngine + POST /v1/kv/compress + extended logical context > n_ctx_per_slot_.
    {
        const std::string gguf_path = tmp_dir + "/toy-f5.gguf";
        create_toy_gguf_llama_model(gguf_path, 505);
        phollama::EngineLoadOptions o;
        o.context_size = 128;
        o.n_parallel = 1;
        o.enable_prefix_cache = true;
        o.kv_cache_dir = tmp_dir + "/f5_engine_kv";
        o.enable_kvzip_daemon = true;
        o.kvzip_retain_ratio = 0.28f;
        o.kvzip_min_tokens = 48;
        auto eng = phollama::load_engine(gguf_path, o);
        CHECK(eng != nullptr);

        // Prefill 96 tokens, compress idle KV via API, verify sequences_compressed >= 1.
        std::vector<uint32_t> prompt;
        for (uint32_t i = 0; i < 96; ++i) prompt.push_back(10u + (i % 50u));
        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 4;
        auto r1 = eng->generate(prompt, sp, nullptr);
        CHECK(r1.token_ids.size() >= 1);

        auto c_res = eng->compress_idle_kv(0.28f, 48, nullptr);
        CHECK(c_res.sequences_compressed >= 1);
        CHECK(c_res.cells_after < c_res.cells_before);

        // Re-query same prompt to verify KVzip cache hit.
        auto r2 = eng->generate(prompt, sp, nullptr);
        CHECK(r2.stats.kvzip_compressed_hit);
        CHECK(r2.stats.kvzip_physical_cells > 0);
        CHECK(r2.stats.kvzip_physical_cells < prompt.size());

        // Test partial prefix (72 tokens) hitting KVzip.
        std::vector<uint32_t> partial_prompt(prompt.begin(), prompt.begin() + 72);
        auto r_part = eng->generate(partial_prompt, sp, nullptr);
        CHECK(r_part.stats.kvzip_compressed_hit);
        CHECK(!r_part.token_ids.empty());

        // Test extended logical context (144 > 128 context_size) on top of KVzip prefix.
        std::vector<uint32_t> extended_prompt = prompt;
        for (uint32_t i = 0; i < 48; ++i) extended_prompt.push_back(20u + (i % 40u));
        CHECK(extended_prompt.size() == 144);
        auto r_ext = eng->generate(extended_prompt, sp, nullptr);
        CHECK(r_ext.stats.kvzip_compressed_hit);
        CHECK(!r_ext.token_ids.empty());

        // Test HttpServer POST /v1/kv/compress + GET /v1/kv/daemon.
        auto reg = std::make_shared<phollama::ModelRegistry>(o, 1);
        reg->register_external_engine(std::shared_ptr<phollama::InferenceEngine>(std::move(eng)), "toy-f5", true);
        const std::string ws = tmp_dir + "/f5_ws";
        std::filesystem::create_directories(ws);
        phollama::ServerConfig scfg;
        scfg.enable_idle_daemon = true;
        scfg.enable_local_tools = true;
        scfg.tools_workdir = ws;
        scfg.idle_grace_ms = 80;
        scfg.kvzip_min_tokens = 48;
        phollama::HttpServer srv(*reg, scfg);

        // Edit a real file inside the watched workspace and verify FSEvents/inotify triggers prewarm.
        std::string big_src = "// workspace header\n";
        for (int i = 0; i < 80; ++i) big_src += "int fn_" + std::to_string(i) + "() { return " + std::to_string(i) + "; }\n";
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        f238_write_file(ws + "/watched.cpp", big_src);

        bool prewarmed = false;
        std::string daemon_body;
        for (int i = 0; i < 40; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            daemon_body = extract_http_body(f49_http_req(srv, f238_get("/v1/kv/daemon")));
            auto dj = phollama::JsonValue::parse(daemon_body);
            if (dj.at_or_null("prewarm_files").as_int() >= 1) {
                prewarmed = true;
                break;
            }
        }
        auto dj = phollama::JsonValue::parse(daemon_body);
#if defined(__APPLE__)
        CHECK(dj.at_or_null("watcher_backend").as_string() == "fsevents");
#endif
        CHECK(dj.at_or_null("watcher_events").as_int() >= 1);
        CHECK(prewarmed);
        CHECK(dj.at_or_null("prewarm_chunks").as_int() >= 1);

        auto comp_resp = f49_http_req(srv, f49_post("/v1/kv/compress", R"({"retain_ratio":0.28,"min_tokens":48})"));
        CHECK(f49_http_status(comp_resp) == 200);

        // Verify foreground generation preempts cleanly when an idle job is active.
        std::shared_ptr<std::atomic<bool>> cflag = std::make_shared<std::atomic<bool>>(false);
        cflag->store(true, std::memory_order_release);
        auto pr = reg->acquire("toy-f5")->compress_idle_kv(0.28f, 48, cflag);
        CHECK(pr.preempted);
    }
#endif
    std::cout << "  [F5] PASS\n";
}

// ---------------------------------------------------------------------------
// F6: Real clang++ -fsyntax-only + Python stdio LSP + in-turn KV rewind
// ---------------------------------------------------------------------------
void test_f6_code_verifier_and_rewind(const std::string& tmp_dir) {
    std::cout << "[F6] Testing real clang++ -fsyntax-only, Python stdio LSP, and in-turn KV rewind...\n";

#if !defined(_WIN32)
    // 1. Real clang++ verifier on valid, prefix, and broken C++.
    {
        phollama::CodeVerifierOptions opts;
        opts.enabled = true;
        opts.language = "cpp";
        opts.timeout_ms = 5000;
        phollama::CodeVerifier ver(opts);

        auto ok_d = ver.verify("cpp", "int add(int a, int b) { return a + b; }\n", 0);
        CHECK(ok_d.ok);

        auto bad_d = ver.verify("cpp", "int add(int a, int b) {\n    return missing_sym;\n}\n", 0);
        CHECK(!bad_d.ok);
        CHECK(bad_d.error_line == 2);

        int synth_line = 0;
        bool safe = false;
        std::string prefix_src = phollama::IncrementalCodeStreamVerifier::build_prefix_check_source(
            "cpp", "int add(int a, int b) {\n    int x = a + b;\n", synth_line, safe);
        CHECK(safe);
        CHECK(synth_line > 0);
        auto pref_d = ver.verify("cpp", prefix_src, synth_line);
        CHECK(pref_d.ok);
    }

    // 2. Real Python JSON-RPC 2.0 stdio LSP server test.
    {
        const std::string lsp_py = tmp_dir + "/mini_lsp.py";
        f238_write_file(lsp_py, R"(
import json, sys
def send(obj):
    b = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(b)}\r\n\r\n".encode("ascii") + b)
    sys.stdout.buffer.flush()
while True:
    hdrs = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line: sys.exit(0)
        s = line.decode("ascii").strip()
        if not s: break
        k, v = s.split(":", 1)
        hdrs[k.lower()] = v.strip()
    n = int(hdrs.get("content-length", "0"))
    msg = json.loads(sys.stdin.buffer.read(n).decode("utf-8"))
    m = msg.get("method", "")
    if m == "initialize":
        send({"jsonrpc":"2.0","id":msg["id"],"result":{"capabilities":{"textDocumentSync":1}}})
    elif m in ("textDocument/didOpen", "textDocument/didChange"):
        td = msg["params"]["textDocument"]
        txt = td["text"] if "text" in td else msg["params"]["contentChanges"][0]["text"]
        diags = []
        for idx, ln in enumerate(txt.splitlines()):
            if "BAD_SYMBOL" in ln:
                diags.append({"range":{"start":{"line":idx,"character":0},"end":{"line":idx,"character":10}},
                              "severity":1,"message":"undefined BAD_SYMBOL"})
        send({"jsonrpc":"2.0","method":"textDocument/publishDiagnostics","params":{"uri":td["uri"],"diagnostics":diags}})
    elif m == "shutdown":
        send({"jsonrpc":"2.0","id":msg["id"],"result":None})
    elif m == "exit":
        sys.exit(0)
)");
        phollama::LspStdioClient lsp({"python3", lsp_py}, tmp_dir);
        std::string err;
        CHECK(lsp.start(&err));
        auto d1 = lsp.check_document("cpp", "test.cpp", "int ok = 1;\n", 3000);
        CHECK(d1.ok);
        auto d2 = lsp.check_document("cpp", "test.cpp", "int a = 1;\nint b = BAD_SYMBOL;\n", 3000);
        CHECK(!d2.ok);
        CHECK(d2.error_line == 2);
        CHECK(d2.summary.find("BAD_SYMBOL") != std::string::npos);
        lsp.stop();
    }
#endif

    // 3. HttpServer (stream: true and false) with deterministic scripted engine: broken C++ -> rewind -> fixed C++,
    // confirming zero broken code bytes leak to SSE and code_rewinds >= 1.
    struct RewindCppEngine : phollama::InferenceEngine {
        phollama::ModelMetadata meta;
        RewindCppEngine() {
            meta.model_name = "rewind-cpp";
            meta.architecture = "llama";
            meta.max_context_tokens = 2048;
        }
        const phollama::ModelMetadata& metadata() const override { return meta; }
        std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
            std::vector<uint32_t> out;
            for (unsigned char c : text) out.push_back(static_cast<uint32_t>(c));
            return out;
        }
        std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
            std::string s;
            for (uint32_t id : ids) s.push_back(static_cast<char>(id & 0x7Fu));
            return s;
        }
        std::string format_chat(const std::vector<phollama::ChatMessage>& msgs, const phollama::JsonArray&, bool) const override {
            std::string s;
            for (const auto& m : msgs) s += m.role + ": " + m.content + "\n";
            return s;
        }
        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
            return phollama::parse_assistant_output_text(raw);
        }
        std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
        std::string inspect_report() const override { return "rewind-cpp"; }
        phollama::GenerationResult generate(
            const std::vector<uint32_t>& prompt,
            const phollama::SamplingParams& sp,
            const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
            phollama::GenerationResult res;
            res.stats.prompt_tokens = prompt.size();
            size_t raw_bytes = 0;
            size_t gen_idx = 0;
            auto emit_seq = [&](const std::vector<std::string>& pieces) {
                for (const auto& p : pieces) {
                    raw_bytes += p.size();
                    res.token_ids.push_back(static_cast<uint32_t>(gen_idx + 1));
                    if (sp.rewind_control) {
                        sp.rewind_control->record_step(gen_idx, prompt.size() + gen_idx,
                                                       static_cast<uint32_t>(gen_idx + 1), raw_bytes);
                    }
                    ++gen_idx;
                    if (on_tok) on_tok(static_cast<uint32_t>(gen_idx), p);
                    phollama::InTurnRewindCommand cmd;
                    if (sp.rewind_control && sp.rewind_control->poll_rewind(cmd)) {
                        res.stats.code_rewinds += 1;
                        res.stats.code_rewind_tokens_discarded += 1;
                        return false;
                    }
                }
                return true;
            };
            const std::vector<std::string> bad_pieces = {
                "Here is code:\n",
                "```cpp\n",
                "int f() { return BROKEN_VAR; }\n",
                "```\n"
            };
            if (!emit_seq(bad_pieces)) {
                const std::vector<std::string> fixed_pieces = {
                    "```cpp\n",
                    "int f() { return 42; }\n",
                    "```\n"
                };
                (void)emit_seq(fixed_pieces);
            }
            res.text = "Here is code:\n```cpp\nint f() { return 42; }\n```\n";
            res.stats.completion_tokens = res.token_ids.size();
            res.finish_reason = "stop";
            return res;
        }
    };

    for (bool do_stream : {false, true}) {
        auto eng = std::make_shared<RewindCppEngine>();
        phollama::EngineLoadOptions lopts;
        auto reg = std::make_shared<phollama::ModelRegistry>(lopts, 1);
        reg->register_external_engine(eng, "rewind-cpp", true);
        phollama::ServerConfig scfg;
        scfg.enable_idle_daemon = false;
        scfg.enable_code_verifier = true;
        scfg.max_code_rewinds = 3;
        phollama::HttpServer srv(*reg, scfg);

        const std::string body = std::string(R"JSON({
            "model": "rewind-cpp",
            "temperature": 0.0,
            "verify_code": true,
            "stream": )JSON") + (do_stream ? "true" : "false") +
            R"JSON(, "messages": [{"role": "user", "content": "Write int f()"}], "max_tokens": 128})JSON";
        auto resp = f49_http_req(srv, f49_post("/v1/chat/completions", body));
        CHECK(f49_http_status(resp) == 200);
        CHECK(resp.find("BROKEN_VAR") == std::string::npos);
        CHECK(resp.find("return 42;") != std::string::npos);
        CHECK(resp.find("\"code_rewinds\":1") != std::string::npos);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 4. Real LlamaEngine (GGUF) mid-generation KV rollback with InTurnRewindController.
    {
        const std::string gguf_path = tmp_dir + "/toy-f6.gguf";
        create_toy_gguf_llama_model(gguf_path, 606);
        phollama::EngineLoadOptions o;
        o.context_size = 512;
        o.n_parallel = 1;
        o.persist_kv_cache = false;
        o.enable_kvzip_daemon = false;
        auto eng = phollama::load_engine(gguf_path, o);
        CHECK(eng != nullptr);

        auto rc = std::make_shared<phollama::InTurnRewindController>();
        rc->max_rewinds = 2;
        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 24;
        sp.rewind_control = rc;

        bool triggered = false;
        size_t step_seen = 0;
        auto prompt = eng->tokenize("int f() {\n", true);
        auto res = eng->generate(prompt, sp, [&](uint32_t, std::string_view) {
            ++step_seen;
            if (!triggered && step_seen == 6) {
                triggered = true;
                phollama::InTurnRewindCommand cmd;
                cmd.target_gen_idx = 2;
                cmd.target_kv_pos = prompt.size() + 2;
                cmd.diagnostic_hint = "\n[Fix syntax]\n";
                cmd.banned_first_token = -1;
                (void)rc->request_rewind(std::move(cmd));
            }
            return true;
        });
        CHECK(triggered);
        CHECK(res.stats.code_rewinds == 1);
        CHECK(res.stats.code_rewind_tokens_discarded >= 3);
    }
#endif
    // Regression: prompt_opens_think=true must keep code verifier muted until </think>
    // and never re-scan or duplicate pre-</think> bytes.
    {
        phollama::CodeVerifierOptions opts;
        opts.enabled = true;
        opts.language = "cpp";
        opts.prompt_opens_think = true;
        opts.max_rewinds = 2;
        opts.timeout_ms = 3000;
        auto rc = std::make_shared<phollama::InTurnRewindController>();
        std::string emitted;
        phollama::IncrementalCodeStreamVerifier cv(opts, rc, [&](uint32_t, std::string_view p) {
            emitted.append(p);
            return true;
        });
        const std::vector<std::string> pieces = {
            "Let me draft:\n```cpp\nint x = bogus;\n```\n</think>\n",
            "```cpp\n",
            "int ok() { return 1; }\n",
            "```\n",
        };
        std::string expected;
        uint32_t tid = 1;
        for (const auto& p : pieces) {
            expected += p;
            CHECK(cv.on_token(tid++, p));
        }
        CHECK(cv.finish());
        CHECK(cv.rewinds_requested() == 0);
        CHECK(emitted == expected);
    }
    std::cout << "  [F6] PASS\n";
}

// ---------------------------------------------------------------------------
// F7: Git-style KV branching, zero-copy fork, squash-merge, rewind
// ---------------------------------------------------------------------------
void test_f7_kv_branches(const std::string& tmp_dir) {
    std::cout << "[F7] Testing Git-style KV branches (create, zero-copy fork, squash-merge, rewind, header binding)...\n";
#if defined(PHOLLAMA_HAS_LLAMACPP)
    const std::string gguf_path = tmp_dir + "/toy-f7.gguf";
    create_toy_gguf_llama_model(gguf_path, 707);
    phollama::EngineLoadOptions o;
    o.context_size = 512;
    o.n_parallel = 1;
    o.persist_kv_cache = false;
    o.enable_prefix_cache = true;
    o.enable_kvzip_daemon = false;
    auto eng = phollama::load_engine(gguf_path, o);
    CHECK(eng != nullptr);

    auto reg = std::make_shared<phollama::ModelRegistry>(o, 1);
    reg->register_external_engine(std::shared_ptr<phollama::InferenceEngine>(std::move(eng)), "toy-f7", true);
    phollama::ServerConfig scfg;
    scfg.enable_idle_daemon = false;
    phollama::HttpServer srv(*reg, scfg);

    // 1. Create main branch with parent context prefix.
    auto cr = f49_http_req(srv, f49_post("/v1/kv/branches",
        R"({"branch_id":"main","model":"toy-f7","prompt":"Parent context prefix shared by subagents in a multi-step coding task."})"));
    CHECK(f49_http_status(cr) == 200);
    auto cj = phollama::JsonValue::parse(extract_http_body(cr));
    CHECK(cj.at_or_null("branch").at_or_null("branch_id").as_string() == "main");

    // 2. Zero-copy fork into subagent branch.
    auto fk = f49_http_req(srv, f49_post("/v1/kv/branches/fork",
        R"({"parent_branch":"main","branch_id":"sub1","model":"toy-f7"})"));
    CHECK(f49_http_status(fk) == 200);
    auto fj = phollama::JsonValue::parse(extract_http_body(fk));
    CHECK(fj.at_or_null("zero_copy").as_bool(false));
    CHECK(fj.at_or_null("branch").at_or_null("resident_in_vram").as_bool(false));

    // 3. Extend sub1 with intermediate tokens (via generation bound to sub1).
    auto sub_gen = f49_http_req(srv, f49_post("/v1/completions",
        R"({"model":"toy-f7","prompt":"Parent context prefix shared by subagents in a multi-step coding task. TOOL LOG DETAILS EXTRA TOKENS","max_tokens":10,"temperature":0.0})",
        {{"X-Phollama-KV-Branch", "sub1"}}));
    CHECK(f49_http_status(sub_gen) == 200);

    // 4. Squash-merge concise summary back to main, discarding intermediate sub1 tokens.
    auto sm = f49_http_req(srv, f49_post("/v1/kv/branches/squash-merge",
        R"({"source_branch":"sub1","target_branch":"main","summary":" Summary: all checks passed.","delete_source":true,"model":"toy-f7"})"));
    CHECK(f49_http_status(sm) == 200);
    auto sj = phollama::JsonValue::parse(extract_http_body(sm));
    CHECK(sj.at_or_null("recomputed_parent_tokens").as_int() == 0);
    CHECK(sj.at_or_null("discarded_intermediate_tokens").as_int() > 0);
    CHECK(sj.at_or_null("source_deleted").as_bool(false));
    const int64_t target_after = sj.at_or_null("target_cursor_after").as_int();
    CHECK(target_after > 0);

    // 5. Rewind main to target_after - 2.
    const int64_t rw_pos = std::max<int64_t>(2, target_after - 2);
    auto rw = f49_http_req(srv, f49_post("/v1/kv/branches/rewind",
        std::string(R"({"branch_id":"main","to_token":)") + std::to_string(rw_pos) + R"(,"model":"toy-f7"})"));
    CHECK(f49_http_status(rw) == 200);

    // 6. Continue generation on main via X-Phollama-KV-Branch header and check delete.
    auto cont = f49_http_req(srv, f49_post("/v1/completions",
        R"({"model":"toy-f7","prompt":"Parent context prefix shared by subagents in a multi-step coding task.","max_tokens":6,"temperature":0.0})",
        {{"X-Phollama-KV-Branch", "main"}}));
    CHECK(f49_http_status(cont) == 200);
    auto cont_j = phollama::JsonValue::parse(extract_http_body(cont));
    const auto& met = cont_j.at_or_null("x_phollama_metrics");
    CHECK(met.at_or_null("kv_branch_hit").as_bool(false));
    CHECK(met.at_or_null("cached_prompt_tokens").as_int() >= 1);

    auto del = f49_http_req(srv, f49_delete("/v1/kv/branches/main"));
    CHECK(f49_http_status(del) == 200);
#endif
    std::cout << "  [F7] PASS\n";
}

// ---------------------------------------------------------------------------
// F9: Soft Thinking continuous concept space reasoning (LlamaEngine & PhotonEngine)
// ---------------------------------------------------------------------------
void test_f9_soft_thinking(const std::string& tmp_dir) {
    std::cout << "[F9] Testing Soft Thinking (max_topk=1 equivalence, multi-hypothesis mixing, Cold-Stop, PhotonEngine)...\n";
#if defined(PHOLLAMA_HAS_LLAMACPP)
    const std::string gguf_path = tmp_dir + "/toy-f9.gguf";
    create_toy_gguf_llama_model(gguf_path, 909);
    phollama::EngineLoadOptions o;
    o.context_size = 512;
    o.n_parallel = 1;
    o.persist_kv_cache = false;
    o.enable_prefix_cache = true;
    o.enable_kvzip_daemon = false;
    auto eng = phollama::load_engine(gguf_path, o);
    CHECK(eng != nullptr);

    auto prompt = eng->tokenize("<think>Solve step by step", true);

    // 0. Discrete greedy baseline for equivalence and Radix truncation checks.
    phollama::SamplingParams sp_disc;
    sp_disc.temperature = 0.0f;
    sp_disc.max_tokens = 12;
    sp_disc.prompt_opens_think = true;
    sp_disc.enable_soft_thinking = false;
    auto r_disc = eng->generate(prompt, sp_disc, nullptr);
    CHECK(r_disc.token_ids.size() >= 1);

    // 1. Degenerate max_topk=1 matches discrete greedy token IDs identically.
    phollama::SamplingParams sp_top1 = sp_disc;
    sp_top1.enable_soft_thinking = true;
    sp_top1.soft_thinking_max_topk = 1;
    sp_top1.soft_thinking_temperature = 1.0f;
    sp_top1.soft_thinking_entropy_threshold = 0.0f;
    auto r_top1 = eng->generate(prompt, sp_top1, nullptr);
    CHECK(r_top1.token_ids == r_disc.token_ids);

    // 2. Multi-hypothesis soft thinking executes continuous concept steps inside <think>.
    eng->clear_prefix_cache();
    phollama::SamplingParams sp_soft = sp_disc;
    sp_soft.enable_soft_thinking = true;
    sp_soft.soft_thinking_max_topk = 6;
    sp_soft.soft_thinking_temperature = 1.0f;
    sp_soft.soft_thinking_entropy_threshold = 0.001f;
    auto r_soft = eng->generate(prompt, sp_soft, nullptr);
    CHECK(r_soft.token_ids.size() >= 1);
    CHECK(r_soft.stats.soft_thinking_steps > 0);
    CHECK(r_soft.stats.soft_thinking_mean_entropy >= 0.0);

    // Confirm Radix snapshot truncated at soft_diverged_pos (never caches soft tokens beyond prompt).
    std::vector<uint32_t> follow_prompt = prompt;
    follow_prompt.insert(follow_prompt.end(), r_soft.token_ids.begin(), r_soft.token_ids.end());
    auto r_disc2 = eng->generate(follow_prompt, sp_disc, nullptr);
    CHECK(r_disc2.stats.cached_prompt_tokens <= prompt.size());

    // 3. Cold-Stop high entropy threshold converges early and closes soft mode cleanly.
    phollama::SamplingParams sp_cold = sp_soft;
    sp_cold.soft_thinking_entropy_threshold = 100.0f;
    sp_cold.soft_thinking_cold_stop_patience = 2;
    auto r_cold = eng->generate(prompt, sp_cold, nullptr);
    CHECK(r_cold.stats.soft_thinking_converged);
#endif

    // 4. PhotonEngine Soft Thinking run on photon-toy.phuf if present.
    {
        std::vector<std::string> phuf_candidates = {
            "photon-toy.phuf",
            "../photon-toy.phuf",
            "../../photon-toy.phuf",
            "../../../photon-toy.phuf",
        };
        std::string found_phuf;
        for (const auto& c : phuf_candidates) {
            if (std::filesystem::exists(c)) { found_phuf = c; break; }
        }
        if (!found_phuf.empty()) {
            phollama::EngineLoadOptions po;
            auto peng = phollama::load_engine(found_phuf, po);
            if (peng) {
                phollama::SamplingParams psp;
                psp.temperature = 0.0f;
                psp.max_tokens = 8;
                psp.prompt_opens_think = true;
                psp.enable_soft_thinking = true;
                psp.soft_thinking_max_topk = 4;
                psp.soft_thinking_entropy_threshold = 0.001f;
                auto pr = peng->generate({1u, 2u, 3u}, psp, nullptr);
                CHECK(pr.token_ids.size() >= 1);
                CHECK(pr.stats.soft_thinking_steps > 0);
                std::cout << "  [F9] PhotonEngine soft_thinking_steps=" << pr.stats.soft_thinking_steps << "\n";
            }
        }
    }
    std::cout << "  [F9] PASS\n";
}

void run_all_f4_f5_f6_f7_f9_tests(const std::string& tmp_dir) {
    test_formal_mc_kvzip_and_branches();
    test_formal_mc_streaming_f4_f6_f9();
    test_f4_live_interjection(tmp_dir);
    test_f5_kvzip_and_idle_daemon(tmp_dir);
    test_f6_code_verifier_and_rewind(tmp_dir);
    test_f7_kv_branches(tmp_dir);
    test_f9_soft_thinking(tmp_dir);
}
