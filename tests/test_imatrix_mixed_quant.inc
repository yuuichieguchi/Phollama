// Formal verification (GSQ-RCO rate-distortion invariants), imatrix parser/slicer tests,
// quantitative low-bit activation-MSE comparisons, and multi-layer SafeTensors E2E tests.

#include <random>

static bool write_imatrix_gguf_file(
    const std::string& path,
    const std::vector<std::tuple<std::string, std::vector<float>, std::vector<float>, std::vector<float>>>& entries,
    const std::vector<std::string>& datasets,
    uint32_t chunk_count,
    uint32_t chunk_size) {
#if !defined(PHOLLAMA_HAS_LLAMACPP)
    (void)path;
    (void)entries;
    (void)datasets;
    (void)chunk_count;
    (void)chunk_size;
    return false;
#else
    struct gguf_context* gctx = gguf_init_empty();
    if (!gctx) return false;
    std::vector<const char*> ds_ptrs;
    ds_ptrs.reserve(datasets.size());
    for (const auto& s : datasets) ds_ptrs.push_back(s.c_str());
    if (!ds_ptrs.empty()) {
        gguf_set_arr_str(gctx, "imatrix.datasets", ds_ptrs.data(), ds_ptrs.size());
    }
    gguf_set_val_u32(gctx, "imatrix.chunk_count", chunk_count);
    gguf_set_val_u32(gctx, "imatrix.chunk_size", chunk_size);

    size_t n_tensors = 0;
    for (const auto& e : entries) {
        n_tensors += 2; // .in_sum2, .counts
        if (!std::get<3>(e).empty()) n_tensors += 1; // .in_sum
    }
    const size_t ctx_size = ggml_tensor_overhead() * (n_tensors + 4) + 1024;
    struct ggml_init_params gp = { ctx_size, nullptr, true };
    struct ggml_context* ctx = ggml_init(gp);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }
    std::vector<std::vector<uint8_t>> backing;
    backing.reserve(n_tensors);

    for (const auto& [name, sum2, counts, in_sum] : entries) {
        const int64_t ncnt = static_cast<int64_t>(counts.size());
        const int64_t nval = static_cast<int64_t>(sum2.size());
        const int64_t ne0 = (ncnt > 0) ? (nval / ncnt) : nval;

        struct ggml_tensor* t_s2 = (ncnt > 1)
            ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ncnt)
            : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nval);
        ggml_set_name(t_s2, (name + ".in_sum2").c_str());
        backing.emplace_back(sum2.size() * sizeof(float));
        std::memcpy(backing.back().data(), sum2.data(), backing.back().size());
        t_s2->data = backing.back().data();
        gguf_add_tensor(gctx, t_s2);

        struct ggml_tensor* t_c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncnt);
        ggml_set_name(t_c, (name + ".counts").c_str());
        backing.emplace_back(counts.size() * sizeof(float));
        std::memcpy(backing.back().data(), counts.data(), backing.back().size());
        t_c->data = backing.back().data();
        gguf_add_tensor(gctx, t_c);

        if (!in_sum.empty()) {
            struct ggml_tensor* t_s1 = (ncnt > 1)
                ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ncnt)
                : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nval);
            ggml_set_name(t_s1, (name + ".in_sum").c_str());
            backing.emplace_back(in_sum.size() * sizeof(float));
            std::memcpy(backing.back().data(), in_sum.data(), backing.back().size());
            t_s1->data = backing.back().data();
            gguf_add_tensor(gctx, t_s1);
        }
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gctx);
    return ok;
#endif
}

static bool write_imatrix_legacy_dat_file(
    const std::string& path,
    const std::vector<std::tuple<std::string, int32_t, std::vector<float>>>& entries,
    int32_t chunk_count,
    const std::string& dataset_name) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const int32_t n = static_cast<int32_t>(entries.size());
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    for (const auto& [name, ncall, sums] : entries) {
        const int32_t nlen = static_cast<int32_t>(name.size());
        const int32_t nval = static_cast<int32_t>(sums.size());
        out.write(reinterpret_cast<const char*>(&nlen), sizeof(nlen));
        out.write(name.data(), nlen);
        out.write(reinterpret_cast<const char*>(&ncall), sizeof(ncall));
        out.write(reinterpret_cast<const char*>(&nval), sizeof(nval));
        out.write(reinterpret_cast<const char*>(sums.data()), static_cast<std::streamsize>(sums.size() * sizeof(float)));
    }
    out.write(reinterpret_cast<const char*>(&chunk_count), sizeof(chunk_count));
    const int32_t dlen = static_cast<int32_t>(dataset_name.size());
    out.write(reinterpret_cast<const char*>(&dlen), sizeof(dlen));
    out.write(dataset_name.data(), dlen);
    return static_cast<bool>(out);
}

static void run_all_imatrix_mixed_quant_tests(const std::string& tmp_dir, const std::string& phollama_bin) {
    std::cout << "[ImatrixMixedQuant] Running formal GSQ-RCO, parser, MSE, and E2E tests...\n";

    auto type_bpw_for_check = [](uint32_t t) -> double {
        switch (t) {
            case 2:  return 4.5000;  // Q4_0
            case 10: return 2.6250;  // Q2_K
            case 11: return 3.4375;  // Q3_K
            case 17: return 2.3125;  // IQ2_XS
            case 18: return 3.0625;  // IQ3_XXS
            case 22: return 2.5625;  // IQ2_S
            default: return 0.0;
        }
    };
    auto type_blck_for_check = [](uint32_t t) -> size_t {
        return (t == 2) ? 32u : 256u;
    };

    // 1. Formal GSQ-RCO Allocator Invariants (I1..I6) across all built-in profiles
    {
        const std::vector<std::string> profiles = phollama::list_builtin_sensitivity_profiles();
        CHECK(profiles.size() >= 5);

        for (const auto& pid : profiles) {
            phollama::ImatrixBundle imat;
            imat.source_kind = phollama::ImatrixSourceKind::BuiltinProfile;
            imat.profile = phollama::get_builtin_sensitivity_profile("", "", pid);
            imat.has_profile = true;
            imat.source_label = "builtin:" + pid;
            imat.fingerprint_u64 = phollama::compute_imatrix_fingerprint(imat);
            CHECK(imat.fingerprint_u64 != 0);

            std::vector<phollama::MoeTensorAllocSpec> specs;
            const int32_t n_layers = 12;
            for (int32_t il = 0; il < n_layers; ++il) {
                const bool is_full = ((il + 1) % 4 == 0);
                // Mix 256-aligned and one 32-only-aligned layer shape to test I1
                const size_t down_cols = (il == 5) ? 288u : 512u;
                specs.push_back({"blk." + std::to_string(il) + ".ffn_down_exps.weight", il, n_layers,
                                 phollama::MoeProjRole::Down, is_full, 8ULL * 256ULL * down_cols, down_cols, 8ULL * 256ULL});
                specs.push_back({"blk." + std::to_string(il) + ".ffn_gate_exps.weight", il, n_layers,
                                 phollama::MoeProjRole::Gate, is_full, 8ULL * 256ULL * 512ULL, 512u, 8ULL * 256ULL});
                specs.push_back({"blk." + std::to_string(il) + ".ffn_up_exps.weight", il, n_layers,
                                 phollama::MoeProjRole::Up, is_full, 8ULL * 256ULL * 512ULL, 512u, 8ULL * 256ULL});
            }

            // I1, I2, I3: sweep 25 budget points
            uint64_t prev_bytes = 0;
            double prev_dist = 1e30;
            for (int step = 0; step < 25; ++step) {
                const double bpw = 2.3125 + (4.5000 - 2.3125) * (static_cast<double>(step) / 24.0);
                const auto r = phollama::allocate_sensitivity_mixed_moe_types(specs, imat, bpw);
                CHECK(r.assigned_ggml_types.size() == specs.size());
                // I1: block alignment
                for (size_t i = 0; i < specs.size(); ++i) {
                    const size_t bs = type_blck_for_check(r.assigned_ggml_types[i]);
                    CHECK(specs[i].n_cols % bs == 0);
                }
                // I2: budget bound
                CHECK(r.total_bytes <= r.budget_bytes);
                // I3: monotonicity (with non-decreasing budget, bytes never decrease and weighted distortion never increases)
                if (step > 0) {
                    CHECK(r.total_bytes >= prev_bytes);
                    CHECK(r.weighted_distortion <= prev_dist + 1e-6);
                }
                prev_bytes = r.total_bytes;
                prev_dist = r.weighted_distortion;

                // I4: sensitivity dominance for all equal-shape pairs
                for (size_t i = 0; i < specs.size(); ++i) {
                    for (size_t j = 0; j < specs.size(); ++j) {
                        if (specs[i].n_cols == specs[j].n_cols &&
                            specs[i].n_elements == specs[j].n_elements &&
                            r.sensitivity_scores[i] > r.sensitivity_scores[j] + 1e-9) {
                            const double bi = type_bpw_for_check(r.assigned_ggml_types[i]);
                            const double bj = type_bpw_for_check(r.assigned_ggml_types[j]);
                            CHECK(bi + 1e-9 >= bj);
                        }
                    }
                }
            }

            // I5: strict distortion improvement over blind role-only mixed (down=Q4_0, gate/up=Q2_K)
            {
                std::vector<phollama::MoeTensorAllocSpec> eq_specs;
                for (int32_t il = 0; il < 16; ++il) {
                    const bool is_full = ((il + 1) % 4 == 0);
                    eq_specs.push_back({"blk." + std::to_string(il) + ".ffn_down_exps.weight", il, 16,
                                        phollama::MoeProjRole::Down, is_full, 8ULL * 512ULL * 512ULL, 512u, 8ULL * 512ULL});
                    eq_specs.push_back({"blk." + std::to_string(il) + ".ffn_gate_up_exps.weight", il, 16,
                                        phollama::MoeProjRole::GateUp, is_full, 8ULL * 1024ULL * 512ULL, 512u, 8ULL * 1024ULL});
                }
                // Compute blind role-only footprint and distortion on the same standard ladder
                uint64_t blind_bytes = 0;
                uint64_t tot_elems = 0;
                double blind_dist = 0.0;
                const auto ref_r = phollama::allocate_sensitivity_mixed_moe_types(eq_specs, imat, 3.25);
                for (size_t i = 0; i < eq_specs.size(); ++i) {
                    const bool is_down = (eq_specs[i].role == phollama::MoeProjRole::Down);
                    const uint64_t row_b = is_down ? (512ULL / 32ULL) * 18ULL : (512ULL / 256ULL) * 84ULL;
                    const double bd = is_down ? 0.14 : 0.85;
                    blind_bytes += static_cast<uint64_t>(eq_specs[i].n_rows_total) * row_b;
                    tot_elems += eq_specs[i].n_elements;
                    blind_dist += ref_r.sensitivity_scores[i] * static_cast<double>(eq_specs[i].n_elements) * bd;
                }
                const double blind_bpw = static_cast<double>(blind_bytes) * 8.0 / static_cast<double>(tot_elems);
                const auto opt_r = phollama::allocate_sensitivity_mixed_moe_types(eq_specs, imat, blind_bpw);
                CHECK(opt_r.total_bytes <= blind_bytes + 4096ULL);
                CHECK(opt_r.weighted_distortion < blind_dist);
            }

            // I6: permutation determinism
            {
                std::vector<phollama::MoeTensorAllocSpec> perm = specs;
                std::mt19937 rng(42);
                std::shuffle(perm.begin(), perm.end(), rng);
                const auto r_orig = phollama::allocate_sensitivity_mixed_moe_types(specs, imat, 3.15);
                const auto r_perm = phollama::allocate_sensitivity_mixed_moe_types(perm, imat, 3.15);
                std::map<std::string, uint32_t> m_orig, m_perm;
                for (size_t i = 0; i < specs.size(); ++i) m_orig[specs[i].gguf_name] = r_orig.assigned_ggml_types[i];
                for (size_t i = 0; i < perm.size(); ++i) m_perm[perm[i].gguf_name] = r_perm.assigned_ggml_types[i];
                CHECK(m_orig == m_perm);
            }
        }
        std::cout << "  [Formal-GSQ-RCO] PASS (I1..I6 across " << profiles.size() << " built-in profiles)\n";
    }

    // 2. Imatrix Parser & Slicer Tests (GGUF, legacy .dat, .phsp.json, fused alias, negative tests)
    {
        const std::string gguf_imat_path = tmp_dir + "/test_imatrix.gguf";
        const std::string dat_imat_path = tmp_dir + "/test_imatrix.dat";
        const std::string prof_json_path = tmp_dir + "/test_profile.phsp.json";

#if defined(PHOLLAMA_HAS_LLAMACPP)
        const size_t ncols = 256;
        const size_t nexps = 4;
        std::vector<float> gate_sum2(nexps * ncols), up_sum2(nexps * ncols), counts_pe(nexps, 10.0f);
        std::vector<float> down_sum2(ncols), counts_sh(1, 5.0f), down_sum1(ncols, 2.0f);
        for (size_t e = 0; e < nexps; ++e) {
            for (size_t c = 0; c < ncols; ++c) {
                gate_sum2[e * ncols + c] = 10.0f * static_cast<float>(e + 1) + static_cast<float>(c) * 0.1f;
                up_sum2[e * ncols + c] = 30.0f * static_cast<float>(e + 1) + static_cast<float>(c) * 0.1f;
            }
        }
        for (size_t c = 0; c < ncols; ++c) down_sum2[c] = 5.0f * (c == 0 ? 50.0f : 1.0f);

        CHECK(write_imatrix_gguf_file(
            gguf_imat_path,
            {
                {"blk.0.ffn_gate_exps.weight", gate_sum2, counts_pe, {}},
                {"blk.0.ffn_up_exps.weight", up_sum2, counts_pe, {}},
                {"blk.0.ffn_down_exps.weight", down_sum2, counts_sh, down_sum1},
            },
            {"wikitext-test"},
            4,
            512));

        phollama::ImatrixBundle gb;
        std::string err;
        CHECK(phollama::load_imatrix_file(gguf_imat_path, gb, &err));
        CHECK(gb.source_kind == phollama::ImatrixSourceKind::ExternalGguf);
        CHECK(gb.chunk_count == 4);
        CHECK(gb.chunk_size == 512);
        CHECK(gb.datasets.size() == 1 && gb.datasets[0] == "wikitext-test");
        CHECK(gb.fingerprint_u64 != 0);

        std::vector<float> scratch;
        bool is_pe = false;
        const float* p_down = phollama::lookup_imatrix_tensor(gb, "blk.0.ffn_down_exps.weight", ncols, nexps, 2, scratch, &is_pe);
        CHECK(p_down != nullptr && !is_pe);
        CHECK(std::abs(p_down[0] - 50.0f) < 1e-4f);
        CHECK(std::abs(p_down[1] - 1.0f) < 1e-4f);

        // Per-expert fused gate_up fallback averages gate and up slices
        const float* p_gu = phollama::lookup_imatrix_tensor(gb, "blk.0.ffn_gate_up_exps.weight", ncols, nexps, 2, scratch, &is_pe);
        CHECK(p_gu != nullptr && is_pe);
        // e=2 => gate=(30)/10=3, up=(90)/10=9 => avg=6
        CHECK(std::abs(p_gu[0] - 6.0f) < 1e-4f);

        // Corrupt GGUF with NaN rejected cleanly
        const std::string bad_nan_path = tmp_dir + "/bad_nan_imatrix.gguf";
        std::vector<float> nan_s2(ncols, std::numeric_limits<float>::quiet_NaN());
        CHECK(write_imatrix_gguf_file(bad_nan_path, {{"blk.0.attn_q.weight", nan_s2, {1.0f}, {}}}, {"bad"}, 1, 64));
        phollama::ImatrixBundle bad_b;
        CHECK(!phollama::load_imatrix_file(bad_nan_path, bad_b, &err));
#endif

        // Legacy .dat format
        std::vector<float> dat_vals(256, 4.0f);
        dat_vals[0] = 40.0f;
        CHECK(write_imatrix_legacy_dat_file(dat_imat_path, {{"blk.0.attn_q.weight", 4, dat_vals}}, 7, "legacy-ds"));
        phollama::ImatrixBundle db;
        std::string derr;
        CHECK(phollama::load_imatrix_file(dat_imat_path, db, &derr));
        CHECK(db.source_kind == phollama::ImatrixSourceKind::ExternalDat);
        CHECK(db.chunk_count == 7);
        CHECK(db.datasets.size() == 1 && db.datasets[0] == "legacy-ds");
        std::vector<float> dscr;
        const float* pd = phollama::lookup_imatrix_tensor(db, "blk.0.attn_q.weight", 256, 1, 0, dscr, nullptr);
        CHECK(pd != nullptr && std::abs(pd[0] - 10.0f) < 1e-4f && std::abs(pd[1] - 1.0f) < 1e-4f);

        // .phsp.json sensitivity profile
        {
            std::ofstream jf(prof_json_path);
            jf << R"({
                "profile_id": "custom-test",
                "arch": "qwen4exp",
                "version": 1,
                "depth_knots": [[0.0, 1.6], [0.5, 0.7], [1.0, 1.5]],
                "full_attn_layer_mult": 1.3,
                "down_proj_mult": 1.6,
                "tensor_scores": { "blk.2.ffn_gate_exps.weight": 2.4 }
            })";
        }
        phollama::ImatrixBundle pb;
        CHECK(phollama::load_imatrix_file(prof_json_path, pb, &derr));
        CHECK(pb.source_kind == phollama::ImatrixSourceKind::ProfileJson);
        CHECK(pb.has_profile && pb.profile.profile_id == "custom-test");
        CHECK(std::abs(pb.profile.tensor_scores.at("blk.2.ffn_gate_exps.weight") - 2.4f) < 1e-5f);
        CHECK(pb.fingerprint_u64 != db.fingerprint_u64);

        // Negative tests: missing, truncated, huge entry count
        phollama::ImatrixBundle neg;
        CHECK(!phollama::load_imatrix_file(tmp_dir + "/does_not_exist.gguf", neg, &derr));
        {
            const std::string trunc_p = tmp_dir + "/trunc.dat";
            std::ofstream tf(trunc_p, std::ios::binary);
            int32_t cnt = 1;
            tf.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
            CHECK(!phollama::load_imatrix_file(trunc_p, neg, &derr));
        }
        {
            const std::string huge_p = tmp_dir + "/huge.dat";
            std::ofstream hf(huge_p, std::ios::binary);
            int32_t cnt = 99999999;
            hf.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
            CHECK(!phollama::load_imatrix_file(huge_p, neg, &derr));
        }
        std::cout << "  [ImatrixParser] PASS\n";
    }

    // 3. Quantitative Low-Bit Accuracy Proof: real imatrix vs uniform 1.0f across 7 quant formats
#if defined(PHOLLAMA_HAS_LLAMACPP)
    {
        const size_t n_rows = 64;
        const size_t n_cols = 256;
        const size_t n_samples = 64;
        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> W(n_rows * n_cols);
        std::vector<float> X(n_cols * n_samples);
        std::vector<float> real_imat(n_cols, 0.0f);
        std::vector<float> unif_imat(n_cols, 1.0f);

        for (size_t r = 0; r < n_rows; ++r) {
            for (size_t c = 0; c < n_cols; ++c) {
                W[r * n_cols + c] = nd(rng) * 0.08f;
            }
        }
        // Sparse skewed activation outlier channels inside each sub-block (matching real LLM activations)
        for (size_t c = 0; c < n_cols; ++c) {
            const float gain = ((c % 16) == 0) ? 18.0f : (((c % 16) == 5) ? 4.0f : 0.35f);
            double s2 = 0.0;
            for (size_t s = 0; s < n_samples; ++s) {
                const float v = nd(rng) * gain;
                X[c * n_samples + s] = v;
                s2 += static_cast<double>(v) * static_cast<double>(v);
            }
            real_imat[c] = static_cast<float>(s2 / static_cast<double>(n_samples));
        }

        const std::vector<enum ggml_type> qtypes = {
            GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K
        };
        for (enum ggml_type qt : qtypes) {
            ggml_quantize_init(qt);
            const auto* traits = ggml_get_type_traits(qt);
            CHECK(traits != nullptr && traits->to_float != nullptr);
            const size_t q_bytes = n_rows * ggml_row_size(qt, static_cast<int64_t>(n_cols));

            auto eval_act_mse = [&](const float* imat) -> double {
                std::vector<uint8_t> qb(q_bytes);
                std::vector<float> Wq(n_rows * n_cols);
                const size_t wr = ggml_quantize_chunk(
                    qt, W.data(), qb.data(), 0,
                    static_cast<int64_t>(n_rows), static_cast<int64_t>(n_cols), imat);
                CHECK(wr == q_bytes);
                traits->to_float(qb.data(), Wq.data(), static_cast<int64_t>(n_rows * n_cols));
                double mse = 0.0;
                for (size_t r = 0; r < n_rows; ++r) {
                    for (size_t s = 0; s < n_samples; ++s) {
                        double diff = 0.0;
                        for (size_t c = 0; c < n_cols; ++c) {
                            diff += (static_cast<double>(W[r * n_cols + c]) -
                                     static_cast<double>(Wq[r * n_cols + c])) *
                                    static_cast<double>(X[c * n_samples + s]);
                        }
                        mse += diff * diff;
                    }
                }
                return mse / static_cast<double>(n_rows * n_samples);
            };

            const double mse_real = eval_act_mse(real_imat.data());
            const double mse_unif = eval_act_mse(unif_imat.data());
            std::cout << "    " << ggml_type_name(qt)
                      << " act-MSE: uniform=" << mse_unif << " -> imatrix=" << mse_real << "\n";
            CHECK(mse_real < mse_unif);
        }
        std::cout << "  [ImatrixMSE] PASS (strictly lower activation MSE across all 7 formats)\n";
    }
#endif

    // 4. Multi-layer (6-layer hybrid) NVFP4 SafeTensors MoE E2E load & inference + DenseDiskCache separation
#if defined(PHOLLAMA_HAS_LLAMACPP)
    {
        const std::string moe6_dir = tmp_dir + "/hf_toy_qwen35moe_6l";
        ::mkdir(moe6_dir.c_str(), 0755);
        const uint32_t n_vocab = 261;
        const uint32_t n_embd = 256;
        const uint32_t n_layers = 6;
        const uint32_t n_head = 4;
        const uint32_t n_kv = 2;
        const uint32_t head_dim = 64;
        const uint32_t n_exp = 4;
        const uint32_t n_ff_exp = 256;
        const uint32_t n_ff_sh = 256;

        phollama::JsonObject vocab_obj;
        vocab_obj["<unk>"] = 0;
        vocab_obj["<s>"] = 1;
        vocab_obj["</s>"] = 2;
        vocab_obj["<|im_end|>"] = 3;
        vocab_obj["<|pad|>"] = 4;
        // Standard GPT-2 byte-to-unicode single-byte alphabet (ids 5..260) so BPE tokenizes ASCII losslessly.
        uint32_t next_cp = 0x100;
        for (uint32_t b = 0; b < 256; ++b) {
            uint32_t cp = 0;
            if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
                cp = b;
            } else {
                cp = next_cp++;
            }
            std::string tok;
            if (cp < 0x80) {
                tok.push_back(static_cast<char>(cp));
            } else {
                tok.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                tok.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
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
        phollama::JsonObject mod_obj;
        mod_obj["type"] = "BPE";
        mod_obj["vocab"] = std::move(vocab_obj);
        mod_obj["merges"] = phollama::JsonArray{phollama::JsonArray{"H", "i"}};
        phollama::JsonObject tok_root;
        tok_root["version"] = "1.0";
        tok_root["model"] = std::move(mod_obj);
        tok_root["added_tokens"] = std::move(added_toks);
        std::ofstream(moe6_dir + "/tokenizer.json") << phollama::JsonValue(std::move(tok_root)).dump();

        std::ofstream(moe6_dir + "/config.json") << R"({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "vocab_size": 261,
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 256,
                "shared_expert_intermediate_size": 256,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "full_attention_interval": 3,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                    "mrope_section": [8, 12, 12]
                },
                "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention", "full_attention", "full_attention"]
            }
        })";
        std::ofstream(moe6_dir + "/tokenizer_config.json") << R"({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        })";

        auto make_f32_bytes = [](size_t n, float val) {
            std::vector<uint8_t> out(n * 4);
            std::vector<float> f(n, val);
            std::memcpy(out.data(), f.data(), out.size());
            return out;
        };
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
        ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        ts.emplace_back("lm_head.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32_bytes(n_vocab * n_embd, 0.01f));
        for (uint32_t il = 0; il < n_layers; ++il) {
            const std::string p = "model.layers." + std::to_string(il) + ".";
            ts.emplace_back(p + "input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
            ts.emplace_back(p + "post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
            add_nvfp4_2d(ts, p + "self_attn.q_proj.weight", n_head * head_dim * 2, n_embd);
            add_nvfp4_2d(ts, p + "self_attn.k_proj.weight", n_kv * head_dim, n_embd);
            add_nvfp4_2d(ts, p + "self_attn.v_proj.weight", n_kv * head_dim, n_embd);
            add_nvfp4_2d(ts, p + "self_attn.o_proj.weight", n_embd, n_head * head_dim);
            ts.emplace_back(p + "self_attn.q_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
            ts.emplace_back(p + "self_attn.k_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
            ts.emplace_back(p + "mlp.gate.weight", "F32", std::vector<int64_t>{n_exp, n_embd}, make_f32_bytes(n_exp * n_embd, 0.05f));
            add_nvfp4_3d(ts, p + "mlp.experts.gate_up_proj.weight", n_exp, n_ff_exp * 2, n_embd);
            add_nvfp4_3d(ts, p + "mlp.experts.down_proj.weight", n_exp, n_embd, n_ff_exp);
            ts.emplace_back(p + "mlp.shared_expert_gate.weight", "F32", std::vector<int64_t>{1, n_embd}, make_f32_bytes(n_embd, 0.1f));
            add_nvfp4_2d(ts, p + "mlp.shared_expert.gate_proj.weight", n_ff_sh, n_embd);
            add_nvfp4_2d(ts, p + "mlp.shared_expert.up_proj.weight", n_ff_sh, n_embd);
            add_nvfp4_2d(ts, p + "mlp.shared_expert.down_proj.weight", n_embd, n_ff_sh);
        }
        write_safetensors_single(moe6_dir + "/model.safetensors", "nvfp4", ts);

        // Synthesize matching GGUF imatrix covering all 6 layers (MoE + dense)
        const std::string moe6_imat = tmp_dir + "/moe6_imatrix.gguf";
        const std::string moe6_dat = tmp_dir + "/moe6_imatrix.dat";
        std::vector<std::tuple<std::string, std::vector<float>, std::vector<float>, std::vector<float>>> g_entries;
        std::vector<std::tuple<std::string, int32_t, std::vector<float>>> d_entries;
        for (uint32_t il = 0; il < n_layers; ++il) {
            std::vector<float> pe_v(n_exp * n_embd, 2.0f);
            for (size_t e = 0; e < n_exp; ++e) pe_v[e * n_embd] = 10.0f * static_cast<float>(e + 1);
            std::vector<float> sh_v(n_embd, 2.0f);
            sh_v[0] = 20.0f;
            const std::string p = "blk." + std::to_string(il) + ".";
            g_entries.emplace_back(p + "ffn_gate_up_exps.weight", pe_v, std::vector<float>(n_exp, 2.0f), std::vector<float>{});
            g_entries.emplace_back(p + "ffn_down_exps.weight", pe_v, std::vector<float>(n_exp, 2.0f), std::vector<float>{});
            g_entries.emplace_back(p + "attn_q.weight", sh_v, std::vector<float>{2.0f}, std::vector<float>{});
            d_entries.emplace_back(p + "ffn_down_exps.weight", 2, pe_v);
            d_entries.emplace_back(p + "attn_q.weight", 2, sh_v);
        }
        CHECK(write_imatrix_gguf_file(moe6_imat, g_entries, {"synth-cal"}, 2, 128));
        CHECK(write_imatrix_legacy_dat_file(moe6_dat, d_entries, 2, "synth-cal-dat"));

        // 4a. Target BPW 2.75 vs 3.50 with built-in profile
        double bpw_275 = 0.0, bpw_350 = 0.0;
        {
            phollama::EngineLoadOptions o1;
            o1.n_parallel = 1;
            o1.context_size = 64;
            o1.moe_quant = "mixed";
            o1.moe_target_bpw = 2.75f;
            o1.sensitivity_profile = "qwen3-moe";
            o1.persist_kv_cache = false;
            auto e1 = phollama::load_engine(moe6_dir, o1);
            CHECK(e1 != nullptr);
            bpw_275 = e1->metadata().extra_details.at("moe_effective_bpw").as_double(0.0);
            CHECK(e1->metadata().extra_details.at("sensitivity_profile").as_string() == "qwen3-moe");
            CHECK(bpw_275 > 0.0 && bpw_275 <= 2.76);
            auto toks = e1->tokenize("Hi", true);
            phollama::SamplingParams sp;
            sp.max_tokens = 4;
            sp.temperature = 0.0f;
            CHECK(!e1->generate(toks, sp).token_ids.empty());
        }
        {
            phollama::EngineLoadOptions o2;
            o2.n_parallel = 1;
            o2.context_size = 64;
            o2.moe_quant = "mixed";
            o2.moe_target_bpw = 3.50f;
            o2.sensitivity_profile = "qwen3-moe";
            o2.persist_kv_cache = false;
            auto e2 = phollama::load_engine(moe6_dir, o2);
            CHECK(e2 != nullptr);
            bpw_350 = e2->metadata().extra_details.at("moe_effective_bpw").as_double(0.0);
            CHECK(bpw_350 > bpw_275);
            auto toks = e2->tokenize("Hi", true);
            phollama::SamplingParams sp;
            sp.max_tokens = 4;
            sp.temperature = 0.0f;
            CHECK(!e2->generate(toks, sp).token_ids.empty());
        }

        // 4b. GGUF imatrix + .dat imatrix with iq2_xs/mixed/q2_k + dense q4_k, and .phdc cache separation
        const std::string phdc_dir = tmp_dir + "/phdc_imat_sep";
        ::mkdir(phdc_dir.c_str(), 0755);
        ::setenv("PHOLLAMA_DENSE_CACHE_DIR", phdc_dir.c_str(), 1);
        ::setenv("PHOLLAMA_DENSE_CACHE", "1", 1);
        auto count_phdc_files = [&]() -> size_t {
            size_t cnt = 0;
            std::error_code ec;
            for (const auto& entry : std::filesystem::directory_iterator(phdc_dir, ec)) {
                if (entry.path().extension() == ".phdc") ++cnt;
            }
            return cnt;
        };
        {
            phollama::EngineLoadOptions oi;
            oi.n_parallel = 1;
            oi.context_size = 64;
            oi.moe_quant = "iq2_xs";
            oi.dense_quant = "q4_k";
            oi.imatrix_path = moe6_imat;
            oi.persist_kv_cache = false;
            auto ei = phollama::load_engine(moe6_dir, oi);
            CHECK(ei != nullptr);
            CHECK(ei->metadata().extra_details.at("imatrix_matched_tensors").as_int(0) >= 12);
            CHECK(ei->metadata().extra_details.at("imatrix_source").as_string() == moe6_imat);
            auto toks = ei->tokenize("Hi", true);
            phollama::SamplingParams sp;
            sp.max_tokens = 4;
            sp.temperature = 0.0f;
            CHECK(!ei->generate(toks, sp).token_ids.empty());
        }
        const size_t phdc_after_gguf = count_phdc_files();
        {
            phollama::EngineLoadOptions on;
            on.n_parallel = 1;
            on.context_size = 64;
            on.moe_quant = "q2_k";
            on.dense_quant = "q4_k";
            on.imatrix_path = "none";
            on.persist_kv_cache = false;
            auto en = phollama::load_engine(moe6_dir, on);
            CHECK(en != nullptr);
            CHECK(en->metadata().extra_details.at("imatrix_matched_tensors").as_int(0) == 0);
            CHECK(en->metadata().extra_details.at("imatrix_source").as_string() == "none");
        }
        const size_t phdc_after_none = count_phdc_files();
        if (phdc_after_gguf >= 1) {
            CHECK(phdc_after_none >= 2);
        }
        {
            phollama::EngineLoadOptions od;
            od.n_parallel = 1;
            od.context_size = 64;
            od.moe_quant = "mixed";
            od.dense_quant = "q4_k";
            od.imatrix_path = moe6_dat;
            od.persist_kv_cache = false;
            auto ed = phollama::load_engine(moe6_dir, od);
            CHECK(ed != nullptr);
            CHECK(ed->metadata().extra_details.at("imatrix_matched_tensors").as_int(0) >= 6);
            auto toks = ed->tokenize("Hi", true);
            phollama::SamplingParams sp;
            sp.max_tokens = 4;
            sp.temperature = 0.0f;
            CHECK(!ed->generate(toks, sp).token_ids.empty());
        }
        ::unsetenv("PHOLLAMA_DENSE_CACHE_DIR");
        ::unsetenv("PHOLLAMA_DENSE_CACHE");

        // 6. Native collect_imatrix_to_gguf + evaluate_perplexity (save-logits / ref-logits KLD) E2E
        {
            const std::string col_imat_path = tmp_dir + "/native_collected_imatrix.gguf";
            const std::string ref_logits_path = tmp_dir + "/native_ref_logits.bin";
            const std::string calib_text =
                "The transformer architecture uses multi-head attention and mixture of experts layers "
                "to route each token through specialized feed-forward networks. Calibrating quantization "
                "scales with real activation statistics protects outlier channels from rounding error. ";
            phollama::EngineLoadOptions oc;
            oc.n_parallel = 1;
            oc.context_size = 64;
            oc.n_batch = 64;
            oc.moe_quant = "none";
            oc.persist_kv_cache = false;
            auto eng_c = std::make_unique<phollama::LlamaEngine>(moe6_dir, oc);
            const auto cres = eng_c->collect_imatrix_to_gguf(calib_text, col_imat_path, "toy-calib", 32, 2);
            CHECK(cres.chunks_processed == 2);
            CHECK(cres.n_tensors > 0);
            CHECK(cres.n_moe_tensors >= 12);
            CHECK(cres.ppl > 0.0 && std::isfinite(cres.ppl));

            phollama::ImatrixBundle reloaded;
            std::string rerr;
            CHECK(phollama::load_imatrix_file(col_imat_path, reloaded, &rerr));
            CHECK(reloaded.source_kind == phollama::ImatrixSourceKind::ExternalGguf);
            CHECK(reloaded.entries.size() == cres.n_tensors);

            const auto pref = eng_c->evaluate_perplexity(calib_text, 32, 2, ref_logits_path, "");
            CHECK(pref.evaluated_tokens == 30);
            CHECK(pref.ppl > 0.0 && std::isfinite(pref.ppl));
            CHECK(pref.mean_kld < 0.0);

            const auto pself = eng_c->evaluate_perplexity(calib_text, 32, 2, "", ref_logits_path);
            CHECK(pself.evaluated_tokens == 30);
            CHECK(std::abs(pself.ppl - pref.ppl) < 1e-4);
            CHECK(pself.mean_kld >= 0.0 && pself.mean_kld < 1e-5);
            CHECK(pself.top1_match_pct > 99.99);
            std::cout << "  [NativeImatrixPPL] PASS (tensors=" << cres.n_tensors
                      << ", moe=" << cres.n_moe_tensors
                      << ", self_kld=" << pself.mean_kld
                      << ", top1=" << pself.top1_match_pct << "%)\n";
        }

        // 5. CLI & planner JSON verification
        if (!phollama_bin.empty() && std::filesystem::exists(phollama_bin)) {
            const std::string plan_out = tmp_dir + "/plan_imat.json";
            const std::string cmd = "\"" + phollama_bin + "\" plan \"" + moe6_dir +
                "\" --moe-quant mixed --moe-bpw 2.75 --sensitivity-profile qwen4-35b-a3b --imatrix \"" +
                moe6_imat + "\" --json > \"" + plan_out + "\"";
            CHECK(std::system(cmd.c_str()) == 0);
            std::ifstream pf(plan_out);
            std::string ptxt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
            phollama::JsonValue pj = phollama::JsonValue::parse(ptxt);
            CHECK(pj.is_object());
            CHECK(std::abs(pj.at_or_null("moe_target_bpw").as_double(0.0) - 2.75) < 1e-4);
            CHECK(pj.at_or_null("sensitivity_profile").as_string() == "qwen4-35b-a3b");
            CHECK(pj.at_or_null("imatrix_path").as_string() == moe6_imat);
        }
        std::cout << "  [ImatrixE2E] PASS (bpw 2.75=" << bpw_275 << ", 3.50=" << bpw_350
                  << ", phdc_sep=" << phdc_after_gguf << "->" << phdc_after_none << ")\n";
    }
#else
    (void)tmp_dir;
    (void)phollama_bin;
#endif
}
