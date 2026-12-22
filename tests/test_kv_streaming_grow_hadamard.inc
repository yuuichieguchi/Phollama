// Bounded exhaustive formal verification, Hadamard Q4 quantization checks,
// and real-GGUF E2E tests for live KV streaming, dynamic KV growth, and Hadamard Q4 KV.

#include <cmath>
#include <queue>
#include <set>

static void run_all_kv_streaming_grow_hadamard_tests(const std::string& tmp_dir, const std::string& phollama_bin) {
    std::cout << "[KvStreamGrowHadamard] Running formal checks, Hadamard math, and E2E tests...\n";

    // 1. Formal bounded exhaustive BFS model check: 2-slot ping-pong KV streaming ring (L = 6 layers)
    //    Invariants:
    //      I_KV1: No slot s is overwritten by H2D prefetch while computing or awaiting D2H writeback.
    //      I_KV2: Compute for layer l only begins after layer l is prefetched into slot l % 2.
    //      I_KV3: Layer l + 2 cannot overwrite slot l % 2 until D2H writeback of layer l completed.
    {
        constexpr int L = 6;
        enum class KSlot : uint8_t { Idle = 0, Prefetching = 1, Ready = 2, Computing = 3, Writeback = 4 };
        struct KState {
            KSlot s[2] = { KSlot::Idle, KSlot::Idle };
            int8_t owner[2] = { -1, -1 };
            uint8_t wb_done = 0; // bitmask over layers 0..L-1
            int8_t next_h2d = 0;
            int8_t next_cmp = 0;
            bool overlap_seen = false;

            bool operator<(const KState& o) const {
                for (int i = 0; i < 2; ++i) {
                    if (s[i] != o.s[i]) return s[i] < o.s[i];
                    if (owner[i] != o.owner[i]) return owner[i] < o.owner[i];
                }
                if (wb_done != o.wb_done) return wb_done < o.wb_done;
                if (next_h2d != o.next_h2d) return next_h2d < o.next_h2d;
                if (next_cmp != o.next_cmp) return next_cmp < o.next_cmp;
                return overlap_seen < o.overlap_seen;
            }
        };

        std::queue<KState> q;
        std::set<KState> vis;
        KState init;
        q.push(init);
        vis.insert(init);
        bool saw_overlap = false;
        bool saw_done = false;

        auto push_st = [&](KState st) {
            for (int i = 0; i < 2; ++i) {
                if (st.s[i] == KSlot::Computing) {
                    CHECK(st.owner[i] >= 0 && st.owner[i] < L);
                    CHECK((st.owner[i] & 1) == i);
                }
            }
            if (vis.insert(st).second) q.push(st);
        };

        while (!q.empty()) {
            KState cur = q.front();
            q.pop();
            if (cur.next_cmp == L && cur.wb_done == ((1u << L) - 1u)) {
                saw_done = true;
            }
            if ((cur.s[0] == KSlot::Computing && (cur.s[1] == KSlot::Prefetching || cur.s[1] == KSlot::Writeback)) ||
                (cur.s[1] == KSlot::Computing && (cur.s[0] == KSlot::Prefetching || cur.s[0] == KSlot::Writeback))) {
                saw_overlap = true;
                cur.overlap_seen = true;
            }

            // Transition A: start H2D prefetch for next_h2d into slot = next_h2d & 1
            if (cur.next_h2d < L) {
                const int slot = cur.next_h2d & 1;
                if (cur.s[slot] == KSlot::Idle) {
                    // I_KV3: previous occupant on this slot (if any) must have completed writeback
                    if (cur.next_h2d >= 2) {
                        CHECK((cur.wb_done & (1u << (cur.next_h2d - 2))) != 0);
                    }
                    KState nxt = cur;
                    nxt.s[slot] = KSlot::Prefetching;
                    nxt.owner[slot] = cur.next_h2d;
                    nxt.next_h2d++;
                    push_st(nxt);
                }
            }
            // Transition B: complete H2D prefetch
            for (int slot = 0; slot < 2; ++slot) {
                if (cur.s[slot] == KSlot::Prefetching) {
                    KState nxt = cur;
                    nxt.s[slot] = KSlot::Ready;
                    push_st(nxt);
                }
            }
            // Transition C: start compute for next_cmp
            if (cur.next_cmp < L) {
                const int slot = cur.next_cmp & 1;
                if (cur.s[slot] == KSlot::Ready && cur.owner[slot] == cur.next_cmp) {
                    KState nxt = cur;
                    nxt.s[slot] = KSlot::Computing;
                    push_st(nxt);
                }
            }
            // Transition D: complete compute -> enqueue D2H writeback
            for (int slot = 0; slot < 2; ++slot) {
                if (cur.s[slot] == KSlot::Computing) {
                    KState nxt = cur;
                    nxt.s[slot] = KSlot::Writeback;
                    nxt.next_cmp++;
                    push_st(nxt);
                }
            }
            // Transition E: complete D2H writeback -> slot returns to Idle
            for (int slot = 0; slot < 2; ++slot) {
                if (cur.s[slot] == KSlot::Writeback) {
                    KState nxt = cur;
                    nxt.wb_done |= static_cast<uint8_t>(1u << cur.owner[slot]);
                    nxt.s[slot] = KSlot::Idle;
                    push_st(nxt);
                }
            }
        }
        CHECK(saw_done);
        CHECK(saw_overlap);
        std::cout << "  [Formal-KV-StreamRing] PASS (explored " << vis.size() << " states, overlap & I_KV1..3 verified)\n";
    }

    // 2. Formal state-space check for dynamic KV growth helpers
    {
        for (uint32_t max_ctx : {512u, 1024u, 4096u, 32768u, 131072u}) {
            uint32_t cur = phollama::compute_kv_grow_initial_ctx(max_ctx, 256u, 0u);
            CHECK(cur >= 256u && cur <= max_ctx);
            CHECK((cur % 256u) == 0u);
            int steps = 0;
            while (cur < max_ctx) {
                const uint32_t nxt = phollama::compute_kv_grow_next_ctx(cur, cur + 1u, max_ctx);
                CHECK(nxt > cur);
                CHECK(nxt <= max_ctx);
                CHECK((nxt % 256u) == 0u);
                cur = nxt;
                ++steps;
                CHECK(steps <= 32);
            }
            CHECK(phollama::compute_kv_grow_next_ctx(max_ctx, max_ctx + 512u, max_ctx) == max_ctx);
        }
        const auto sp0 = phollama::compute_kv_streaming_plan(false, 2, 16, 16000);
        CHECK(!sp0.enabled && sp0.resident_layers == 16 && sp0.streamed_layers == 0 && sp0.stage_kv_bytes == 0);
        const auto sp1 = phollama::compute_kv_streaming_plan(true, 4, 16, 16000);
        CHECK(sp1.enabled && sp1.resident_layers == 4 && sp1.streamed_layers == 12 &&
              sp1.vram_kv_bytes == 4000 && sp1.host_kv_bytes == 12000 && sp1.stage_kv_bytes == 2000);
        std::cout << "  [Formal-KV-Grow] PASS (monotonic, 256-aligned, bounded steps, plan math verified)\n";
    }

    // 3. Hadamard-rotated Q4_0 accuracy & orthogonality check (n = 32, 64, 128, 256)
    {
        auto build_walsh_hadamard = [](size_t n) {
            std::vector<float> H(n * n, 0.0f);
            H[0] = 1.0f / std::sqrt(static_cast<float>(n));
            for (size_t s = 1; s < n; s *= 2) {
                for (size_t i = 0; i < s; ++i) {
                    for (size_t j = 0; j < s; ++j) {
                        const float v = H[i * n + j];
                        H[(i + s) * n + j]       =  v;
                        H[i * n + (j + s)]       =  v;
                        H[(i + s) * n + (j + s)] = -v;
                    }
                }
            }
            return H;
        };
        auto matvec = [](const std::vector<float>& H, const std::vector<float>& x, size_t n) {
            std::vector<float> y(n, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (size_t j = 0; j < n; ++j) acc += static_cast<double>(H[i * n + j]) * x[j];
                y[i] = static_cast<float>(acc);
            }
            return y;
        };
        for (size_t n : {size_t(32), size_t(64), size_t(128), size_t(256)}) {
            const auto H = build_walsh_hadamard(n);
            float max_err = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    double acc = 0.0;
                    for (size_t k = 0; k < n; ++k) acc += static_cast<double>(H[i * n + k]) * H[k * n + j];
                    const float expected = (i == j) ? 1.0f : 0.0f;
                    max_err = std::max(max_err, std::fabs(static_cast<float>(acc) - expected));
                }
            }
            CHECK(max_err < 1e-5f);
        }
        // Outlier-heavy KV vector: Hadamard rotation must substantially cut Q4_0 MSE vs unrotated Q4_0.
        const size_t n = 128;
        const auto H = build_walsh_hadamard(n);
        std::vector<float> x(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            x[i] = 0.25f * std::sin(static_cast<float>(i) * 0.37f);
        }
        x[3] = 24.0f;
        x[35] = -18.0f;
        const auto x_rot = matvec(H, x, n);
        const auto* q4_traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
        CHECK(q4_traits != nullptr && q4_traits->from_float_ref != nullptr && q4_traits->to_float != nullptr);
        const size_t row_sz = ggml_row_size(GGML_TYPE_Q4_0, static_cast<int64_t>(n));
        std::vector<uint8_t> qb_raw(row_sz), qb_rot(row_sz);
        std::vector<float> dq_raw(n), dq_rot(n);
        q4_traits->from_float_ref(x.data(), qb_raw.data(), static_cast<int64_t>(n));
        q4_traits->to_float(qb_raw.data(), dq_raw.data(), static_cast<int64_t>(n));
        q4_traits->from_float_ref(x_rot.data(), qb_rot.data(), static_cast<int64_t>(n));
        q4_traits->to_float(qb_rot.data(), dq_rot.data(), static_cast<int64_t>(n));
        const auto rec_rot = matvec(H, dq_rot, n);
        double mse_raw = 0.0, mse_rot = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double er = static_cast<double>(dq_raw[i]) - x[i];
            const double eh = static_cast<double>(rec_rot[i]) - x[i];
            mse_raw += er * er;
            mse_rot += eh * eh;
        }
        mse_raw /= static_cast<double>(n);
        mse_rot /= static_cast<double>(n);
        CHECK(mse_rot < mse_raw);
        std::cout << "  [Hadamard-Q4-KV] PASS (orthogonality < 1e-5, outlier Q4_0 MSE raw="
                  << mse_raw << " vs hadamard=" << mse_rot << ")\n";
    }

    // 4. Real GGUF E2E tests (head_dim=64, 2 layers, n_ctx=1024)
    {
        const std::string gpath = tmp_dir + "/toy-kv-stream-hd64.gguf";
        create_toy_gguf_custom_model(gpath, 4242, 128, 2, 2, 0, 0);

        auto build_prompt = [](size_t len, uint32_t seed) {
            std::vector<uint32_t> p;
            p.reserve(len);
            p.push_back(1u); // BOS
            for (size_t i = 1; i < len; ++i) {
                p.push_back(static_cast<uint32_t>(3u + ((i * 17u + seed) % 240u)));
            }
            return p;
        };
        const auto p_long = build_prompt(320, 11);
        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 12;

        // 4A. Static baseline (F16, ctx=1024)
        phollama::EngineLoadOptions base_opts;
        base_opts.context_size = 1024;
        base_opts.n_parallel = 1;
        base_opts.n_batch = 256;
        base_opts.flash_attn = true;
        base_opts.enable_prefix_cache = false;
        base_opts.persist_kv_cache = false;
        base_opts.enable_modular_kv = false;
        base_opts.enable_kvzip_daemon = false;
        base_opts.spec_ngram = false;
        base_opts.enable_mtp = false;
        base_opts.cache_type_k = "f16";
        base_opts.cache_type_v = "f16";
        auto base_eng = phollama::load_engine(gpath, base_opts);
        const auto base_res = base_eng->generate(p_long, sp);
        CHECK(!base_res.token_ids.empty());

        // 4B. Dynamic KV growth (256 -> 512 -> 1024) bit-exact vs static baseline
        phollama::EngineLoadOptions grow_opts = base_opts;
        grow_opts.kv_grow = true;
        grow_opts.kv_grow_init = 256;
        auto grow_eng = phollama::load_engine(gpath, grow_opts);
        auto* grow_le = dynamic_cast<phollama::LlamaEngine*>(grow_eng.get());
        CHECK(grow_le != nullptr);
        const auto init_stats = grow_le->kv_runtime_stats_json();
        CHECK(init_stats.at("kv_cur_capacity").as_int() == 256);
        const auto grow_res = grow_eng->generate(p_long, sp);
        CHECK(grow_res.token_ids == base_res.token_ids);
        const auto post_grow_1 = grow_le->kv_runtime_stats_json();
        CHECK(post_grow_1.at("kv_grow_events").as_int() >= 1);
        CHECK(post_grow_1.at("kv_cur_capacity").as_int() >= 512);
        const auto p_longer = build_prompt(560, 19);
        const auto grow_res2 = grow_eng->generate(p_longer, sp);
        CHECK(!grow_res2.token_ids.empty());
        const auto post_grow_2 = grow_le->kv_runtime_stats_json();
        CHECK(post_grow_2.at("kv_grow_events").as_int() >= 2);
        CHECK(post_grow_2.at("kv_cur_capacity").as_int() == 1024);

        // 4C. Live KV streaming (--kv-streaming --kv-resident 1) bit-exact vs static baseline
        phollama::EngineLoadOptions stream_opts = base_opts;
        stream_opts.kv_streaming = true;
        stream_opts.kv_resident_layers = 1;
        auto stream_eng = phollama::load_engine(gpath, stream_opts);
        auto* stream_le = dynamic_cast<phollama::LlamaEngine*>(stream_eng.get());
        CHECK(stream_le != nullptr);
        const auto stream_res = stream_eng->generate(p_long, sp);
        CHECK(stream_res.token_ids == base_res.token_ids);
        const auto s_stats = stream_le->kv_runtime_stats_json();
        if (phollama::has_llamacpp_backend() && s_stats.at("kv_streamed_layers").as_int() > 0) {
            CHECK(s_stats.at("kv_streaming").as_bool());
            CHECK(s_stats.at("kv_stream_h2d_bytes").as_int() > 0);
            CHECK(s_stats.at("kv_stream_d2h_bytes").as_int() > 0);
        }

        // 4D. Combined 3-in-1: streaming + dynamic growth + Hadamard Q4_0 KV
        phollama::EngineLoadOptions combo_opts = base_opts;
        combo_opts.kv_streaming = true;
        combo_opts.kv_resident_layers = 1;
        combo_opts.kv_grow = true;
        combo_opts.kv_grow_init = 256;
        combo_opts.cache_type_k = "hq4_0";
        combo_opts.cache_type_v = "hq4_0";
        combo_opts.kv_hadamard = 1;
        auto combo_eng = phollama::load_engine(gpath, combo_opts);
        auto* combo_le = dynamic_cast<phollama::LlamaEngine*>(combo_eng.get());
        CHECK(combo_le != nullptr);
        const auto combo_res = combo_eng->generate(p_long, sp);
        CHECK(!combo_res.token_ids.empty());
        const auto c_stats = combo_le->kv_runtime_stats_json();
        CHECK(c_stats.at("kv_grow_events").as_int() >= 1);
        CHECK(c_stats.at("n_rot_k").as_int() > 0);
        CHECK(c_stats.at("n_rot_v").as_int() > 0);
        if (c_stats.at("kv_streamed_layers").as_int() > 0) {
            CHECK(c_stats.at("kv_stream_h2d_bytes").as_int() > 0);
            CHECK(c_stats.at("kv_stream_d2h_bytes").as_int() > 0);
        }

        // 4E. CLI smoke test (--help and plan --json)
        if (!phollama_bin.empty()) {
            const std::string hfile = tmp_dir + "/kv_cli_help.txt";
            const std::string pfile = tmp_dir + "/kv_cli_plan.json";
            const std::string hcmd = "\"" + phollama_bin + "\" --help > \"" + hfile + "\" 2>&1";
            (void)std::system(hcmd.c_str());
            {
                std::ifstream ifs(hfile);
                std::string htxt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                CHECK(htxt.find("--kv-streaming") != std::string::npos);
                CHECK(htxt.find("--kv-grow") != std::string::npos);
                CHECK(htxt.find("--kv-hadamard") != std::string::npos);
            }
            const std::string pcmd = "\"" + phollama_bin + "\" plan \"" + gpath +
                "\" --kv-streaming --kv-resident 1 --kv-grow --kv-grow-init 256 "
                "--cache-type-k hq4_0 --cache-type-v hq4_0 --json > \"" + pfile + "\" 2>&1";
            (void)std::system(pcmd.c_str());
            {
                std::ifstream ifs(pfile);
                std::string ptxt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                const auto pj = phollama::JsonValue::parse(ptxt);
                CHECK(pj.at_or_null("kv_streaming").as_bool());
                CHECK(pj.at_or_null("kv_grow").as_bool());
                CHECK(pj.at_or_null("kv_hadamard").as_int() == 1);
            }
        }
    }

    std::cout << "  [KvStreamGrowHadamard] PASS\n";
}
