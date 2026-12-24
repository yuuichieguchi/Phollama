// Formal verification (vision scheduler invariants), embedded SafeTensors vision extraction
// (qwen3vl_merger, muse-glimmer, deepseek41v), and continuous-batching scheduler E2E tests.

static std::vector<uint8_t> make_vis_f32(size_t n, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> buf(n);
    for (float& v : buf) v = dist(rng);
    std::vector<uint8_t> out(n * sizeof(float));
    std::memcpy(out.data(), buf.data(), out.size());
    return out;
}

static std::vector<uint8_t> make_vis_f32_const(size_t n, float val) {
    std::vector<float> buf(n, val);
    std::vector<uint8_t> out(n * sizeof(float));
    std::memcpy(out.data(), buf.data(), out.size());
    return out;
}

static void add_qwen3vl_vision_tensors(
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts,
    int64_t n_embd,
    int64_t n_ff,
    int64_t n_layer,
    int64_t patch_size,
    int64_t merge_size,
    int64_t num_pos,
    int64_t proj_dim) {
    const int64_t merged = n_embd * merge_size * merge_size;
    ts.emplace_back("visual.patch_embed.proj.weight", "F32",
                    std::vector<int64_t>{n_embd, 3, 2, patch_size, patch_size},
                    make_vis_f32(static_cast<size_t>(n_embd * 3 * 2 * patch_size * patch_size), 0.05f, 101));
    ts.emplace_back("visual.patch_embed.proj.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
    ts.emplace_back("visual.pos_embed.weight", "F32", std::vector<int64_t>{num_pos, n_embd},
                    make_vis_f32(static_cast<size_t>(num_pos * n_embd), 0.02f, 102));
    for (int64_t l = 0; l < n_layer; ++l) {
        const std::string p = "visual.blocks." + std::to_string(l) + ".";
        ts.emplace_back(p + "norm1.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back(p + "norm1.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "norm2.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back(p + "norm2.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "attn.qkv.weight", "F32", std::vector<int64_t>{3 * n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(3 * n_embd * n_embd), 0.05f, 110 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.qkv.bias", "F32", std::vector<int64_t>{3 * n_embd}, make_vis_f32_const(3 * n_embd, 0.0f));
        ts.emplace_back(p + "attn.proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(n_embd * n_embd), 0.05f, 120 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.proj.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "mlp.linear_fc1.weight", "F32", std::vector<int64_t>{n_ff, n_embd},
                        make_vis_f32(static_cast<size_t>(n_ff * n_embd), 0.05f, 130 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "mlp.linear_fc1.bias", "F32", std::vector<int64_t>{n_ff}, make_vis_f32_const(n_ff, 0.0f));
        ts.emplace_back(p + "mlp.linear_fc2.weight", "F32", std::vector<int64_t>{n_embd, n_ff},
                        make_vis_f32(static_cast<size_t>(n_embd * n_ff), 0.05f, 140 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "mlp.linear_fc2.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
    }
    ts.emplace_back("visual.merger.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
    ts.emplace_back("visual.merger.norm.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
    ts.emplace_back("visual.merger.linear_fc1.weight", "F32", std::vector<int64_t>{merged, merged},
                    make_vis_f32(static_cast<size_t>(merged * merged), 0.05f, 151));
    ts.emplace_back("visual.merger.linear_fc1.bias", "F32", std::vector<int64_t>{merged}, make_vis_f32_const(merged, 0.0f));
    ts.emplace_back("visual.merger.linear_fc2.weight", "F32", std::vector<int64_t>{proj_dim, merged},
                    make_vis_f32(static_cast<size_t>(proj_dim * merged), 0.05f, 152));
    ts.emplace_back("visual.merger.linear_fc2.bias", "F32", std::vector<int64_t>{proj_dim}, make_vis_f32_const(proj_dim, 0.0f));
}

static void add_muse_glimmer_vision_tensors(
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts,
    int64_t n_embd,
    int64_t n_ff,
    int64_t n_layer,
    int64_t patch_size,
    int64_t patch_temporal,
    int64_t merge_size,
    int64_t pos_h,
    int64_t proj_dim) {
    const int64_t merged = n_embd * merge_size * merge_size;
    const int64_t patch_cols = patch_temporal * 3 * patch_size * patch_size;
    ts.emplace_back("model.vision_tower.patch_embedder.patch_embedding.weight", "F32",
                    std::vector<int64_t>{n_embd, patch_cols},
                    make_vis_f32(static_cast<size_t>(n_embd * patch_cols), 0.05f, 201));
    ts.emplace_back("model.vision_tower.patch_embedder.position_embedding_table.weight", "F32",
                    std::vector<int64_t>{pos_h * pos_h, n_embd},
                    make_vis_f32(static_cast<size_t>(pos_h * pos_h * n_embd), 0.02f, 202));
    ts.emplace_back("model.vision_tower.ln_pre.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
    ts.emplace_back("model.vision_tower.ln_pre.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
    ts.emplace_back("model.vision_tower.ln_post.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
    ts.emplace_back("model.vision_tower.ln_post.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
    for (int64_t l = 0; l < n_layer; ++l) {
        const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        ts.emplace_back(p + "norm1.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back(p + "norm1.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "norm2.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back(p + "norm2.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "attn.q_proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(n_embd * n_embd), 0.05f, 210 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.q_proj.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "attn.k_proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(n_embd * n_embd), 0.05f, 220 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.k_proj.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "attn.v_proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(n_embd * n_embd), 0.05f, 230 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.v_proj.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "attn.proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(n_embd * n_embd), 0.05f, 240 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.proj.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "mlp.fc1.weight", "F32", std::vector<int64_t>{n_ff, n_embd},
                        make_vis_f32(static_cast<size_t>(n_ff * n_embd), 0.05f, 250 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "mlp.fc1.bias", "F32", std::vector<int64_t>{n_ff}, make_vis_f32_const(n_ff, 0.0f));
        ts.emplace_back(p + "mlp.fc2.weight", "F32", std::vector<int64_t>{n_embd, n_ff},
                        make_vis_f32(static_cast<size_t>(n_embd * n_ff), 0.05f, 260 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "mlp.fc2.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
    }
    ts.emplace_back("model.vision_adapter.fc1.weight", "F32", std::vector<int64_t>{merged, merged},
                    make_vis_f32(static_cast<size_t>(merged * merged), 0.05f, 271));
    ts.emplace_back("model.vision_adapter.fc2.weight", "F32", std::vector<int64_t>{merged, merged},
                    make_vis_f32(static_cast<size_t>(merged * merged), 0.05f, 272));
    ts.emplace_back("model.vision_projection.weight", "F32", std::vector<int64_t>{proj_dim, merged},
                    make_vis_f32(static_cast<size_t>(proj_dim * merged), 0.05f, 273));
}

static void add_deepseek41v_vision_tensors(
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts,
    int64_t n_embd,
    int64_t n_ff,
    int64_t n_layer,
    int64_t patch_size,
    int64_t ds_ratio,
    int64_t proj_dim) {
    const int64_t patch_cols = 3 * patch_size * patch_size;
    const int64_t merged = n_embd * ds_ratio * ds_ratio;
    ts.emplace_back("vision.patch_embed.proj.weight", "F32",
                    std::vector<int64_t>{n_embd, patch_cols},
                    make_vis_f32(static_cast<size_t>(n_embd * patch_cols), 0.05f, 301));
    ts.emplace_back("vision.patch_embed.proj.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
    ts.emplace_back("vision.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
    for (int64_t l = 0; l < n_layer; ++l) {
        const std::string p = "vision.blocks." + std::to_string(l) + ".";
        ts.emplace_back(p + "norm1.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back(p + "norm2.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back(p + "attn.wqkv.weight", "F32", std::vector<int64_t>{3 * n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(3 * n_embd * n_embd), 0.05f, 310 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.wqkv.bias", "F32", std::vector<int64_t>{3 * n_embd}, make_vis_f32_const(3 * n_embd, 0.0f));
        ts.emplace_back(p + "attn.wo.weight", "F32", std::vector<int64_t>{n_embd, n_embd},
                        make_vis_f32(static_cast<size_t>(n_embd * n_embd), 0.05f, 320 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "attn.wo.bias", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 0.0f));
        ts.emplace_back(p + "mlp.w1.weight", "F32", std::vector<int64_t>{2 * n_ff, n_embd},
                        make_vis_f32(static_cast<size_t>(2 * n_ff * n_embd), 0.05f, 330 + static_cast<uint32_t>(l)));
        ts.emplace_back(p + "mlp.w2.weight", "F32", std::vector<int64_t>{n_embd, n_ff},
                        make_vis_f32(static_cast<size_t>(n_embd * n_ff), 0.05f, 340 + static_cast<uint32_t>(l)));
    }
    ts.emplace_back("aligner.w1.weight", "F32", std::vector<int64_t>{64, merged},
                    make_vis_f32(static_cast<size_t>(64 * merged), 0.05f, 351));
    ts.emplace_back("aligner.w1.bias", "F32", std::vector<int64_t>{64}, make_vis_f32_const(64, 0.0f));
    ts.emplace_back("aligner.w2.weight", "F32", std::vector<int64_t>{proj_dim, 64},
                    make_vis_f32(static_cast<size_t>(proj_dim * 64), 0.05f, 352));
    ts.emplace_back("aligner.w2.bias", "F32", std::vector<int64_t>{proj_dim}, make_vis_f32_const(proj_dim, 0.0f));
    ts.emplace_back("image_start", "F32", std::vector<int64_t>{proj_dim}, make_vis_f32(proj_dim, 0.05f, 361));
    ts.emplace_back("image_end", "F32", std::vector<int64_t>{proj_dim}, make_vis_f32(proj_dim, 0.05f, 362));
    ts.emplace_back("image_newline", "F32", std::vector<int64_t>{proj_dim}, make_vis_f32(proj_dim, 0.05f, 363));
}

static void run_all_vision_scheduler_safetensors_tests(const std::string& tmp_dir, const std::string& phollama_bin) {
    namespace fs = std::filesystem;
    namespace vs = phollama::vision_sched;

    // 1. Formal invariants for scheduler vision safety.
    std::cout << "[Formal-VisionSched] Verifying I1 (boundary snap), I2 (M-RoPE pos), I3 (sentinel uniqueness)...\n";
    {
        // I3: Sentinel bit separation and deterministic collision-free keys.
        const uint64_t h_a = 0x123456789ABCDEF0ULL;
        const uint64_t h_b = 0xFEDCBA9876543210ULL;
        std::unordered_set<uint32_t> seen_a;
        for (size_t i = 0; i < 128; ++i) {
            const uint32_t sa = vs::make_media_sentinel(h_a, i);
            const uint32_t sa_dup = vs::make_media_sentinel(h_a, i);
            const uint32_t sb = vs::make_media_sentinel(h_b, i);
            CHECK(vs::is_media_sentinel(sa));
            CHECK(sa >= vs::kMediaSentinelBit);
            CHECK(sa == sa_dup);
            CHECK(sa != sb);
            CHECK(seen_a.insert(sa).second);
            CHECK(!vs::is_media_sentinel(static_cast<uint32_t>(i)));
            CHECK(!vs::is_media_sentinel(0x7FFFFFFFu));
        }

        // I1: LCP snapping never splits a media sentinel run across single, multi, adjacent, and text-only streams.
        const std::vector<uint32_t> text_only = {1, 2, 3, 4, 5, 6};
        CHECK(!vs::contains_media_sentinel(text_only));
        for (size_t cut = 0; cut <= text_only.size(); ++cut) {
            CHECK(vs::snap_lcp_outside_sentinels(text_only, cut) == cut);
        }

        const uint32_t m0 = vs::make_media_sentinel(h_a, 0);
        const uint32_t m1 = vs::make_media_sentinel(h_a, 1);
        const uint32_t m2 = vs::make_media_sentinel(h_a, 2);
        const uint32_t n0 = vs::make_media_sentinel(h_b, 0);
        const uint32_t n1 = vs::make_media_sentinel(h_b, 1);
        const std::vector<uint32_t> single_img = {10, 11, m0, m1, m2, 12, 13};
        CHECK(vs::contains_media_sentinel(single_img));
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 0) == 0);
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 1) == 1);
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 2) == 2); // exact start
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 3) == 2); // interior snaps down
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 4) == 2); // interior snaps down
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 5) == 5); // exact end
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 6) == 6);
        CHECK(vs::snap_lcp_outside_sentinels(single_img, 7) == 7);

        // Adjacent and separated multi-image streams: cuts inside any sentinel span snap to run start.
        const std::vector<uint32_t> adj_imgs = {5, m0, m1, n0, n1, 6, m0, m1, 7};
        CHECK(vs::snap_lcp_outside_sentinels(adj_imgs, 2) == 1);
        CHECK(vs::snap_lcp_outside_sentinels(adj_imgs, 3) == 1);
        CHECK(vs::snap_lcp_outside_sentinels(adj_imgs, 4) == 1);
        CHECK(vs::snap_lcp_outside_sentinels(adj_imgs, 5) == 5);
        CHECK(vs::snap_lcp_outside_sentinels(adj_imgs, 7) == 6);
        CHECK(vs::snap_lcp_outside_sentinels(adj_imgs, 8) == 8);
        CHECK(vs::snap_lcp_outside_sentinels(adj_imgs, 99) == adj_imgs.size());

        // I2: Position monotonicity and recovery for M-RoPE variable-step cells.
        const std::vector<int32_t> empty_pos;
        CHECK(vs::slot_pos_for_cut(empty_pos, 0) == 0);
        CHECK(vs::slot_pos_for_cut(empty_pos, 7) == 7);

        // Simulated 2 text tokens (pos 0->1, 1->2), 4 image tokens sharing max_t advance of 2 (all end at pos 4), then text (4->5, 5->6).
        const std::vector<int32_t> mrope_next_pos = {1, 2, 4, 4, 4, 4, 5, 6};
        CHECK(vs::slot_pos_for_cut(mrope_next_pos, 0) == 0);
        int32_t prev = 0;
        for (size_t c = 1; c <= mrope_next_pos.size(); ++c) {
            const int32_t p = vs::slot_pos_for_cut(mrope_next_pos, c);
            CHECK(p >= prev);
            CHECK(p == mrope_next_pos[c - 1]);
            prev = p;
        }
        CHECK(vs::slot_pos_for_cut(mrope_next_pos, 10) == 8);
        std::cout << "  [Formal-VisionSched] PASS\n";
    }

#if defined(PHOLLAMA_HAS_LLAMACPP) && defined(PHOLLAMA_HAS_MTMD)
    // Build a shared tiny Qwen3.5 MoE + embedded qwen3vl_merger SafeTensors VLM directory.
    const std::string vlm_root = tmp_dir + "/vision_sched_suite";
    fs::create_directories(vlm_root);
    const std::string qwen_vlm_dir = vlm_root + "/qwen35moe_vl_toy";
    fs::create_directories(qwen_vlm_dir);

    std::string test_img_path = "third_party/llama.cpp/tools/mtmd/test-1.jpeg";
    if (!fs::exists(test_img_path) && !phollama_bin.empty()) {
        const fs::path cand = fs::path(phollama_bin).parent_path().parent_path() / "third_party/llama.cpp/tools/mtmd/test-1.jpeg";
        if (fs::exists(cand)) test_img_path = cand.string();
    }
    const bool have_test_img = fs::exists(test_img_path);
    CHECK(have_test_img);
    std::vector<uint8_t> test_img_bytes;
    {
        std::ifstream ifs(test_img_path, std::ios::binary);
        test_img_bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        CHECK(!test_img_bytes.empty());
    }

    auto write_toy_tok = [](const std::string& dir) {
        phollama::JsonObject vocab_obj;
        vocab_obj["<unk>"] = 0;
        vocab_obj["<s>"] = 1;
        vocab_obj["</s>"] = 2;
        vocab_obj["<|im_end|>"] = 3;
        vocab_obj[" "] = 4;
        for (uint32_t b = 0; b < 256; ++b) {
            std::string tok;
            if (b == 0x20u) {
                tok = "\xC4\xA0"; // GPT-2 BPE space marker
            } else if (b == 0x0Au) {
                tok = "\xC4\x8A"; // GPT-2 BPE newline marker
            } else if (b >= 0x21u && b <= 0x7Eu) {
                tok = std::string(1, static_cast<char>(b));
            } else {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                tok = buf;
            }
            vocab_obj[tok] = static_cast<int64_t>(5 + b);
        }
        phollama::JsonArray added_toks;
        {
            phollama::JsonObject a;
            a["id"] = 3;
            a["content"] = "<|im_end|>";
            a["special"] = true;
            added_toks.emplace_back(std::move(a));
        }
        phollama::JsonArray merges_arr;
        merges_arr.emplace_back(phollama::JsonArray{"H", "i"});
        phollama::JsonObject mod_obj;
        mod_obj["type"] = "BPE";
        mod_obj["vocab"] = std::move(vocab_obj);
        mod_obj["merges"] = std::move(merges_arr);
        phollama::JsonObject tok_root;
        tok_root["version"] = "1.0";
        tok_root["model"] = std::move(mod_obj);
        tok_root["added_tokens"] = std::move(added_toks);
        std::ofstream(dir + "/tokenizer.json") << phollama::JsonValue(std::move(tok_root)).dump();
        std::ofstream(dir + "/tokenizer_config.json") << R"({"bos_token":"<s>","eos_token":"</s>"})";
    };

    const uint32_t n_vocab = 261;
    const uint32_t n_embd = 256;
    const uint32_t n_head = 4;
    const uint32_t n_kv = 2;
    const uint32_t head_dim = 64;
    const uint32_t n_exp = 4;
    const uint32_t n_ff_exp = 256;
    const uint32_t n_ff_sh = 256;

    {
        write_toy_tok(qwen_vlm_dir);
        std::ofstream(qwen_vlm_dir + "/config.json") << R"({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "vocab_size": 261,
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 256,
                "shared_expert_intermediate_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "full_attention_interval": 1,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                    "mrope_section": [8, 12, 12]
                },
                "layer_types": ["full_attention"]
            },
            "vision_config": {
                "model_type": "qwen3_5_moe",
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "out_hidden_size": 256,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": []
            }
        })";

        auto add_nvfp4_2d = [&](std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts,
                                const std::string& name, int64_t rows, int64_t cols) {
            std::vector<uint8_t> pk(static_cast<size_t>(rows * cols / 2), 0x32);
            std::vector<uint8_t> sc(static_cast<size_t>(rows * cols / 16), 0x38);
            std::vector<uint8_t> gs(4);
            float g = 0.02f;
            std::memcpy(gs.data(), &g, 4);
            ts.emplace_back(name, "U32", std::vector<int64_t>{rows, cols / 8}, std::move(pk));
            ts.emplace_back(name + ".scale", "U8", std::vector<int64_t>{rows, cols / 16}, std::move(sc));
            ts.emplace_back(name + ".global_scale", "F32", std::vector<int64_t>{}, std::move(gs));
        };
        auto add_nvfp4_3d = [&](std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts,
                                const std::string& name, int64_t exps, int64_t rows, int64_t cols) {
            std::vector<uint8_t> pk(static_cast<size_t>(exps * rows * cols / 2), 0x41);
            std::vector<uint8_t> sc(static_cast<size_t>(exps * rows * cols / 16), 0x38);
            std::vector<uint8_t> gs(static_cast<size_t>(exps * 4));
            for (int64_t e = 0; e < exps; ++e) {
                float g = 0.01f * static_cast<float>(e + 1);
                std::memcpy(gs.data() + e * 4, &g, 4);
            }
            ts.emplace_back(name, "U32", std::vector<int64_t>{exps, rows, cols / 8}, std::move(pk));
            ts.emplace_back(name + ".scale", "U8", std::vector<int64_t>{exps, rows, cols / 16}, std::move(sc));
            ts.emplace_back(name + ".global_scale", "F32", std::vector<int64_t>{exps}, std::move(gs));
        };

        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        add_nvfp4_2d(ts, "model.embed_tokens.weight", n_vocab, n_embd);
        ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back("lm_head.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_vis_f32_const(n_vocab * n_embd, 0.01f));
        ts.emplace_back("model.layers.0.input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        ts.emplace_back("model.layers.0.post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
        add_nvfp4_2d(ts, "model.layers.0.self_attn.q_proj.weight", n_head * head_dim * 2, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.self_attn.k_proj.weight", n_kv * head_dim, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.self_attn.v_proj.weight", n_kv * head_dim, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.self_attn.o_proj.weight", n_embd, n_head * head_dim);
        ts.emplace_back("model.layers.0.self_attn.q_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_vis_f32_const(head_dim, 1.0f));
        ts.emplace_back("model.layers.0.self_attn.k_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_vis_f32_const(head_dim, 1.0f));
        ts.emplace_back("model.layers.0.mlp.gate.weight", "F32", std::vector<int64_t>{n_exp, n_embd}, make_vis_f32_const(n_exp * n_embd, 0.05f));
        add_nvfp4_3d(ts, "model.layers.0.mlp.experts.gate_up_proj.weight", n_exp, n_ff_exp * 2, n_embd);
        add_nvfp4_3d(ts, "model.layers.0.mlp.experts.down_proj.weight", n_exp, n_embd, n_ff_exp);
        ts.emplace_back("model.layers.0.mlp.shared_expert_gate.weight", "F32", std::vector<int64_t>{1, n_embd}, make_vis_f32_const(n_embd, 0.1f));
        add_nvfp4_2d(ts, "model.layers.0.mlp.shared_expert.gate_proj.weight", n_ff_sh, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.mlp.shared_expert.up_proj.weight", n_ff_sh, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.mlp.shared_expert.down_proj.weight", n_embd, n_ff_sh);
        add_qwen3vl_vision_tensors(ts, 32, 64, 2, 16, 2, 16, n_embd);
        write_safetensors_single(qwen_vlm_dir + "/model.safetensors", "nvfp4", ts);
    }

    // 2. Embedded SafeTensors Vision Extractor tests across all 3 projector families.
    std::cout << "[EmbeddedVisionSafeTensors] Testing probe, cache hit/invalidation, ephemeral cleanup, and mtmd encode...\n";
    {
        const std::string cache_dir = vlm_root + "/mmproj_cache";
        fs::create_directories(cache_dir);

        // Muse-Glimmer synthetic vision-only SafeTensors bundle.
        const std::string muse_dir = vlm_root + "/muse_glimmer_vis_toy";
        fs::create_directories(muse_dir);
        const std::string muse_cfg_a = R"({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": { "hidden_size": 256 },
            "vision_config": {
                "model_type": "muse_glimmer_vision",
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
                "pos_emb_height": 4,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "layer_norm_eps": 1e-5
            }
        })";
        {
            std::ofstream(muse_dir + "/config.json") << muse_cfg_a;
            std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
            add_muse_glimmer_vision_tensors(ts, 32, 64, 2, 14, 2, 2, 4, n_embd);
            write_safetensors_single(muse_dir + "/model.safetensors", "", ts);
        }

        // DeepSeek-V4.1 synthetic vision-only SafeTensors bundle.
        const std::string dsv_dir = vlm_root + "/deepseek41v_vis_toy";
        fs::create_directories(dsv_dir);
        const std::string dsv_cfg = R"({
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "text_config": { "hidden_size": 256 },
            "vision_config": {
                "model_type": "deepseek_v41_vision",
                "patch_size": 14,
                "downsample_ratio": 3,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "min_pixels": 1764
            }
        })";
        {
            std::ofstream(dsv_dir + "/config.json") << dsv_cfg;
            std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
            add_deepseek41v_vision_tensors(ts, 32, 64, 2, 14, 3, n_embd);
            write_safetensors_single(dsv_dir + "/model.safetensors", "", ts);
        }

        // Text-only SafeTensors bundle (must probe false and reject --vision on cleanly).
        const std::string txt_dir = vlm_root + "/text_only_qwen35moe";
        fs::create_directories(txt_dir);
        {
            write_toy_tok(txt_dir);
            std::ofstream(txt_dir + "/config.json") << R"({
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "vocab_size": 261,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "moe_intermediate_size": 256,
                    "shared_expert_intermediate_size": 256,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "full_attention_interval": 1,
                    "linear_conv_kernel_dim": 4,
                    "linear_key_head_dim": 64,
                    "linear_value_head_dim": 64,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 2,
                    "max_position_embeddings": 256,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0,
                        "mrope_section": [8, 12, 12]
                    },
                    "layer_types": ["full_attention"]
                }
            })";
            std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
            auto add_nvfp4_2d_t = [&](const std::string& name, int64_t rows, int64_t cols) {
                std::vector<uint8_t> pk(static_cast<size_t>(rows * cols / 2), 0x32);
                std::vector<uint8_t> sc(static_cast<size_t>(rows * cols / 16), 0x38);
                std::vector<uint8_t> gs(4);
                float g = 0.02f;
                std::memcpy(gs.data(), &g, 4);
                ts.emplace_back(name, "U32", std::vector<int64_t>{rows, cols / 8}, std::move(pk));
                ts.emplace_back(name + ".scale", "U8", std::vector<int64_t>{rows, cols / 16}, std::move(sc));
                ts.emplace_back(name + ".global_scale", "F32", std::vector<int64_t>{}, std::move(gs));
            };
            auto add_nvfp4_3d_t = [&](const std::string& name, int64_t exps, int64_t rows, int64_t cols) {
                std::vector<uint8_t> pk(static_cast<size_t>(exps * rows * cols / 2), 0x41);
                std::vector<uint8_t> sc(static_cast<size_t>(exps * rows * cols / 16), 0x38);
                std::vector<uint8_t> gs(static_cast<size_t>(exps * 4));
                for (int64_t e = 0; e < exps; ++e) {
                    float g = 0.01f * static_cast<float>(e + 1);
                    std::memcpy(gs.data() + e * 4, &g, 4);
                }
                ts.emplace_back(name, "U32", std::vector<int64_t>{exps, rows, cols / 8}, std::move(pk));
                ts.emplace_back(name + ".scale", "U8", std::vector<int64_t>{exps, rows, cols / 16}, std::move(sc));
                ts.emplace_back(name + ".global_scale", "F32", std::vector<int64_t>{exps}, std::move(gs));
            };
            add_nvfp4_2d_t("model.embed_tokens.weight", n_vocab, n_embd);
            ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
            ts.emplace_back("lm_head.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_vis_f32_const(n_vocab * n_embd, 0.01f));
            ts.emplace_back("model.layers.0.input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
            ts.emplace_back("model.layers.0.post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_vis_f32_const(n_embd, 1.0f));
            add_nvfp4_2d_t("model.layers.0.self_attn.q_proj.weight", n_head * head_dim * 2, n_embd);
            add_nvfp4_2d_t("model.layers.0.self_attn.k_proj.weight", n_kv * head_dim, n_embd);
            add_nvfp4_2d_t("model.layers.0.self_attn.v_proj.weight", n_kv * head_dim, n_embd);
            add_nvfp4_2d_t("model.layers.0.self_attn.o_proj.weight", n_embd, n_head * head_dim);
            ts.emplace_back("model.layers.0.self_attn.q_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_vis_f32_const(head_dim, 1.0f));
            ts.emplace_back("model.layers.0.self_attn.k_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_vis_f32_const(head_dim, 1.0f));
            ts.emplace_back("model.layers.0.mlp.gate.weight", "F32", std::vector<int64_t>{n_exp, n_embd}, make_vis_f32_const(n_exp * n_embd, 0.05f));
            add_nvfp4_3d_t("model.layers.0.mlp.experts.gate_up_proj.weight", n_exp, n_ff_exp * 2, n_embd);
            add_nvfp4_3d_t("model.layers.0.mlp.experts.down_proj.weight", n_exp, n_embd, n_ff_exp);
            ts.emplace_back("model.layers.0.mlp.shared_expert_gate.weight", "F32", std::vector<int64_t>{1, n_embd}, make_vis_f32_const(n_embd, 0.1f));
            add_nvfp4_2d_t("model.layers.0.mlp.shared_expert.gate_proj.weight", n_ff_sh, n_embd);
            add_nvfp4_2d_t("model.layers.0.mlp.shared_expert.up_proj.weight", n_ff_sh, n_embd);
            add_nvfp4_2d_t("model.layers.0.mlp.shared_expert.down_proj.weight", n_embd, n_ff_sh);
            write_safetensors_single(txt_dir + "/model.safetensors", "nvfp4", ts);
        }

        const auto p_txt = phollama::probe_embedded_safetensors_vision(txt_dir);
        CHECK(!p_txt.has_vision);

        struct ArchCase {
            std::string dir;
            std::string expected_proj;
            size_t min_tensors;
        };
        const std::vector<ArchCase> cases = {
            {qwen_vlm_dir, "qwen3vl_merger", 20},
            {muse_dir, "muse-glimmer", 20},
            {dsv_dir, "deepseek41v", 15},
        };

        llama_model_params toy_mp = llama_model_default_params();
        toy_mp.n_gpu_layers = 0;
        auto toy_loaded = phollama::load_safetensors_model_native(qwen_vlm_dir, toy_mp, false);
        CHECK(toy_loaded.model != nullptr);
        llama_model* toy_model = toy_loaded.model;

        for (const auto& c : cases) {
            const auto probe = phollama::probe_embedded_safetensors_vision(c.dir);
            CHECK(probe.has_vision);
            CHECK(probe.projector_type == c.expected_proj);
            CHECK(probe.vision_tensor_count >= c.min_tensors);

            // Cache miss then cache hit.
            const auto m1 = phollama::materialize_embedded_safetensors_mmproj(c.dir, cache_dir, true, false);
            CHECK(m1.ok);
            CHECK(!m1.cache_hit);
            CHECK(!m1.is_ephemeral);
            CHECK(m1.projector_type == c.expected_proj);
            CHECK(fs::exists(m1.mmproj_path));

            const auto m2 = phollama::materialize_embedded_safetensors_mmproj(c.dir, cache_dir, true, false);
            CHECK(m2.ok);
            CHECK(m2.cache_hit);
            CHECK(m2.mmproj_path == m1.mmproj_path);

            // Ephemeral mode creates temp path that can be cleaned up cleanly.
            const auto meph = phollama::materialize_embedded_safetensors_mmproj(c.dir, cache_dir, false, false);
            CHECK(meph.ok);
            CHECK(meph.is_ephemeral);
            CHECK(fs::exists(meph.mmproj_path));
            fs::remove(meph.mmproj_path);
            CHECK(!fs::exists(meph.mmproj_path));

            // Load with libmtmd and encode a real image, verifying finite non-zero embeddings.
            mtmd_context_params vp = mtmd_context_params_default();
            vp.use_gpu = false;
            vp.n_threads = 2;
            vp.image_min_tokens = 4;
            vp.image_max_tokens = 16;
            vp.print_timings = false;
            vp.warmup = false;
            mtmd_context* mctx = mtmd_init_from_file(m1.mmproj_path.c_str(), toy_model, vp);
            CHECK(mctx != nullptr);
            CHECK(mtmd_support_vision(mctx));
            if (have_test_img) {
                mtmd_helper_init_opt hopt = mtmd_helper_init_opt_default();
                auto bw = mtmd_helper_bitmap_init_from_buf(mctx, test_img_bytes.data(), test_img_bytes.size(), false, hopt);
                mtmd_bitmap* bmp = bw.bitmap;
                CHECK(bmp != nullptr);
                mtmd_input_chunks* chunks = mtmd_input_chunks_init();
                const mtmd_bitmap* bmps[1] = {bmp};
                std::string prompt = std::string(mtmd_default_marker()) + "\n";
                mtmd_input_text itxt{};
                itxt.text = prompt.c_str();
                itxt.text_len = prompt.size();
                itxt.add_special = false;
                itxt.parse_special = true;
                const int32_t tok_rc = mtmd_tokenize(mctx, chunks, &itxt, bmps, 1);
                CHECK(tok_rc == 0);
                const size_t n_chunks = mtmd_input_chunks_size(chunks);
                bool saw_media = false;
                for (size_t ci = 0; ci < n_chunks; ++ci) {
                    const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, ci);
                    if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
                    saw_media = true;
                    const int32_t enc_rc = mtmd_encode_chunk(mctx, ch);
                    CHECK(enc_rc == 0);
                    const float* embd = mtmd_get_output_embd(mctx);
                    CHECK(embd != nullptr);
                    const size_t n_tok = mtmd_input_chunk_get_n_tokens(ch);
                    CHECK(n_tok > 0);
                    const size_t total = n_tok * static_cast<size_t>(n_embd);
                    bool any_nonzero = false;
                    for (size_t k = 0; k < total; ++k) {
                        CHECK(std::isfinite(embd[k]));
                        if (std::fabs(embd[k]) > 1e-7f) any_nonzero = true;
                    }
                    CHECK(any_nonzero);
                }
                CHECK(saw_media);
                mtmd_input_chunks_free(chunks);
                mtmd_bitmap_free(bmp);
            }
            mtmd_free(mctx);
        }
        llama_model_free(toy_model);
        toy_model = nullptr;

        // Mutating config.json must invalidate the fingerprint and generate a distinct cache file.
        {
            const auto before = phollama::materialize_embedded_safetensors_mmproj(muse_dir, cache_dir, true, false);
            CHECK(before.ok && before.cache_hit);
            std::string muse_cfg_b = muse_cfg_a;
            const size_t pos = muse_cfg_b.find("1e-5");
            CHECK(pos != std::string::npos);
            muse_cfg_b.replace(pos, 4, "1e-6");
            std::ofstream(muse_dir + "/config.json") << muse_cfg_b;
            const auto after = phollama::materialize_embedded_safetensors_mmproj(muse_dir, cache_dir, true, false);
            CHECK(after.ok && !after.cache_hit);
            CHECK(after.mmproj_path != before.mmproj_path);
        }

        // Text-only SafeTensors: --vision off loads cleanly; --vision on throws cleanly without leak.
        {
            phollama::EngineLoadOptions off_opts;
            off_opts.n_parallel = 1;
            off_opts.context_size = 256;
            off_opts.n_gpu_layers = 0;
            off_opts.enable_mtp = false;
            off_opts.spec_ngram = false;
            off_opts.vision_mode = "off";
            phollama::LlamaEngine eng_off(txt_dir, off_opts);
            CHECK(!eng_off.supports_vision());
        }
        {
            phollama::EngineLoadOptions on_opts;
            on_opts.n_parallel = 1;
            on_opts.context_size = 256;
            on_opts.n_gpu_layers = 0;
            on_opts.enable_mtp = false;
            on_opts.spec_ngram = false;
            on_opts.vision_mode = "on";
            bool threw = false;
            try {
                phollama::LlamaEngine eng_bad(txt_dir, on_opts);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw);
        }

        std::cout << "  [EmbeddedVisionSafeTensors] PASS\n";
    }

    // 3. Full LlamaEngine continuous-batching scheduler E2E with embedded Qwen3-VL projector.
    std::cout << "[VisionSchedulerE2E] Testing prefix cache hit, n_parallel=2 concurrency, and thinking budget...\n";
    {
        phollama::EngineLoadOptions opts;
        opts.n_parallel = 2;
        opts.context_size = 512;
        opts.n_batch = 64;
        opts.n_gpu_layers = 0;
        opts.enable_mtp = false;
        opts.spec_ngram = false;
        opts.enable_prefix_cache = true;
        opts.vision_mode = "on";
        opts.mmproj_path = "";
        opts.image_min_tokens = 4;
        opts.image_max_tokens = 16;
        opts.gguf_cache_dir = vlm_root + "/engine_cache";
        fs::create_directories(opts.gguf_cache_dir);

        phollama::LlamaEngine eng(qwen_vlm_dir, opts);
        CHECK(eng.supports_vision());
        const auto& extra = eng.metadata().extra_details;
        CHECK(extra.count("vision_source") && extra.at("vision_source").as_string() == "embedded_safetensors");
        CHECK(extra.count("vision_projector_type") && extra.at("vision_projector_type").as_string() == "qwen3vl_merger");

        if (have_test_img) {
            phollama::MediaAttachment img;
            img.mime_type = "image/jpeg";
            img.bytes = test_img_bytes;

            // Turn 1: image + question.
            phollama::SamplingParams sp1;
            sp1.max_tokens = 6;
            sp1.temperature = 0.0f;
            sp1.enable_speculative = false;
            const std::string p1 = std::string(mtmd_default_marker()) + "\nDescribe this image.";
            const auto r1 = eng.generate_multimodal(p1, {img}, sp1);
            CHECK(!r1.token_ids.empty());
            CHECK(r1.stats.prompt_tokens > 0);

            // Turn 2: same image + extended prompt must hit Prefix KV Cache covering the image chunk.
            phollama::SamplingParams sp2 = sp1;
            const std::string p2 = p1 + " What is the headline?";
            const auto r2 = eng.generate_multimodal(p2, {img}, sp2);
            CHECK(!r2.token_ids.empty());
            CHECK(r2.stats.prompt_tokens > r1.stats.prompt_tokens);
            CHECK(r2.stats.cached_prompt_tokens >= 12);

            // Concurrency: multimodal request + pure-text request simultaneously on n_parallel=2.
            std::atomic<bool> mm_ok{false};
            std::atomic<bool> txt_ok{false};
            std::thread t_mm([&]() {
                phollama::SamplingParams sp;
                sp.max_tokens = 6;
                sp.temperature = 0.0f;
                sp.enable_speculative = false;
                auto r = eng.generate_multimodal(p1 + " Details?", {img}, sp);
                mm_ok.store(!r.token_ids.empty());
            });
            std::thread t_txt([&]() {
                phollama::SamplingParams sp;
                sp.max_tokens = 6;
                sp.temperature = 0.0f;
                sp.enable_speculative = false;
                auto toks = eng.tokenize("Hello concurrent scheduler!", true);
                auto r = eng.generate(toks, sp);
                txt_ok.store(!r.token_ids.empty());
            });
            t_mm.join();
            t_txt.join();
            CHECK(mm_ok.load());
            CHECK(txt_ok.load());

            // Thinking budget on a multimodal request inside the scheduler.
            phollama::SamplingParams sp_tb;
            sp_tb.max_tokens = 12;
            sp_tb.temperature = 0.0f;
            sp_tb.enable_speculative = false;
            sp_tb.reasoning_budget_tokens = 4;
            const auto r_tb = eng.generate_multimodal(p1 + " Think briefly.", {img}, sp_tb);
            CHECK(!r_tb.token_ids.empty());
        }
        std::cout << "  [VisionSchedulerE2E] PASS\n";
    }

    // 4. Lazy vision initialization in default --vision auto mode (zero mmproj allocation on text-only turns).
    {
        phollama::EngineLoadOptions auto_opts;
        auto_opts.n_parallel = 1;
        auto_opts.context_size = 512;
        auto_opts.n_batch = 64;
        auto_opts.n_gpu_layers = 0;
        auto_opts.enable_mtp = false;
        auto_opts.spec_ngram = false;
        auto_opts.enable_prefix_cache = true;
        auto_opts.vision_mode = "auto";
        auto_opts.mmproj_path = "";
        auto_opts.image_min_tokens = 4;
        auto_opts.image_max_tokens = 16;
        auto_opts.gguf_cache_dir = vlm_root + "/lazy_auto_cache";
        fs::create_directories(auto_opts.gguf_cache_dir);

        phollama::LlamaEngine eng_auto(qwen_vlm_dir, auto_opts);
        CHECK(eng_auto.supports_vision());
        CHECK(eng_auto.telemetry_snapshot().vision_enabled);
        CHECK(eng_auto.inspect_report().find("enabled (lazy,") != std::string::npos);
        CHECK(!fs::exists(auto_opts.gguf_cache_dir + "/mmproj"));

        phollama::SamplingParams sp_txt;
        sp_txt.max_tokens = 4;
        sp_txt.temperature = 0.0f;
        sp_txt.enable_speculative = false;
        auto r_txt = eng_auto.generate(eng_auto.tokenize("Text only turn.", true), sp_txt);
        CHECK(!r_txt.token_ids.empty());
        CHECK(!fs::exists(auto_opts.gguf_cache_dir + "/mmproj"));

        if (have_test_img) {
            phollama::MediaAttachment img;
            img.mime_type = "image/jpeg";
            img.bytes = test_img_bytes;
            const std::string p_img = std::string(mtmd_default_marker()) + "\nDescribe this image.";
            const auto r_img = eng_auto.generate_multimodal(p_img, {img}, sp_txt);
            CHECK(!r_img.token_ids.empty());
            CHECK(fs::exists(auto_opts.gguf_cache_dir + "/mmproj"));
        }
        std::cout << "  [LazyVisionAuto] PASS\n";
    }
#else
    (void)tmp_dir;
    (void)phollama_bin;
    std::cout << "[EmbeddedVisionSafeTensors] SKIPPED (built without PHOLLAMA_HAS_LLAMACPP/MTMD)\n";
#endif
}
