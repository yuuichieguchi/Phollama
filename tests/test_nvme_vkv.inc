// Phase 1 & Phase 3 formal model checks, soundness proofs, and Direct-I/O tests
// for Phollama Tiered Virtual KV (NvmeKvStore + VkvWorkingSetTracker).

static void run_all_nvme_vkv_tests(const std::string& tmp_dir) {
    std::cout << "[NvmeVkv] Running formal model checks, box soundness, and Direct-I/O round-trip tests...\n";
    namespace fs = std::filesystem;

    // 1. Formal bounded exhaustive BFS model check:
    //    3-tier Disjointness (I1) + CoW Refcount safety (I3) across 2 sequences and 3 blocks.
    {
        constexpr int kSeqs = 2;
        constexpr int kBlks = 3;
        // Each logical block slot per seq is either: -1 (absent), 0=Hot, 1=WS, 2=Cold.
        // Invariant I1: each (seq, logical_blk) has a SINGLE tier location (bitmask popcount == 1).
        // Invariant I3: phys_refcount[p] equals exact number of live seqs referencing physical block p.
        struct State {
            int8_t tier[kSeqs][kBlks] = {{-1, -1, -1}, {-1, -1, -1}};
            int8_t phys[kSeqs][kBlks] = {{-1, -1, -1}, {-1, -1, -1}};
            int8_t ref[kSeqs * kBlks] = {0, 0, 0, 0, 0, 0};
            uint8_t next_pid = 0;

            bool operator<(const State& o) const {
                if (next_pid != o.next_pid) return next_pid < o.next_pid;
                for (int s = 0; s < kSeqs; ++s) {
                    for (int b = 0; b < kBlks; ++b) {
                        if (tier[s][b] != o.tier[s][b]) return tier[s][b] < o.tier[s][b];
                        if (phys[s][b] != o.phys[s][b]) return phys[s][b] < o.phys[s][b];
                    }
                }
                for (int p = 0; p < kSeqs * kBlks; ++p) {
                    if (ref[p] != o.ref[p]) return ref[p] < o.ref[p];
                }
                return false;
            }
        };

        auto check_invariants = [](const State& st) {
            int8_t recomputed[kSeqs * kBlks] = {0, 0, 0, 0, 0, 0};
            for (int s = 0; s < kSeqs; ++s) {
                for (int b = 0; b < kBlks; ++b) {
                    const int t = st.tier[s][b];
                    const int p = st.phys[s][b];
                    if (t == -1) {
                        CHECK(p == -1);
                    } else {
                        // I1: exactly one tier in {0, 1, 2}.
                        CHECK(t == 0 || t == 1 || t == 2);
                        CHECK(p >= 0 && p < kSeqs * kBlks);
                        ++recomputed[p];
                    }
                }
            }
            // I3: refcount conservation (no leak, no underflow).
            for (int p = 0; p < kSeqs * kBlks; ++p) {
                CHECK(st.ref[p] >= 0);
                CHECK(st.ref[p] == recomputed[p]);
            }
        };

        std::queue<State> q;
        std::set<State> vis;
        State init;
        q.push(init);
        vis.insert(init);
        bool saw_cow_share = false;
        bool saw_all_tiers = false;

        while (!q.empty()) {
            State cur = q.front();
            q.pop();
            check_invariants(cur);

            bool has_hot = false, has_ws = false, has_cold = false;
            for (int p = 0; p < kSeqs * kBlks; ++p) {
                if (cur.ref[p] >= 2) saw_cow_share = true;
            }
            for (int b = 0; b < kBlks; ++b) {
                if (cur.tier[0][b] == 0) has_hot = true;
                if (cur.tier[0][b] == 1) has_ws = true;
                if (cur.tier[0][b] == 2) has_cold = true;
            }
            if (has_hot && has_ws && has_cold) saw_all_tiers = true;

            auto push = [&](const State& nxt) {
                check_invariants(nxt);
                if (vis.size() < 4000 && vis.insert(nxt).second) {
                    q.push(nxt);
                }
            };

            // Append new block to seq 0 in Hot tier.
            if (cur.next_pid < kBlks) {
                for (int b = 0; b < kBlks; ++b) {
                    if (cur.tier[0][b] == -1) {
                        State nxt = cur;
                        const int8_t pid = static_cast<int8_t>(nxt.next_pid++);
                        nxt.tier[0][b] = 0;
                        nxt.phys[0][b] = pid;
                        nxt.ref[pid] = 1;
                        push(nxt);
                        break;
                    }
                }
            }
            // Demote Hot -> Cold or Promote Cold <-> WS for seq 0.
            for (int b = 0; b < kBlks; ++b) {
                if (cur.tier[0][b] == 0) {
                    State nxt = cur;
                    nxt.tier[0][b] = 2; // demote to cold
                    push(nxt);
                } else if (cur.tier[0][b] == 2) {
                    State nxt = cur;
                    nxt.tier[0][b] = 1; // fetch into WS
                    push(nxt);
                } else if (cur.tier[0][b] == 1) {
                    State nxt = cur;
                    nxt.tier[0][b] = 2; // evict WS -> cold
                    push(nxt);
                }
            }
            // CoW fork seq 0 -> seq 1.
            bool seq1_empty = (cur.tier[1][0] == -1 && cur.tier[1][1] == -1 && cur.tier[1][2] == -1);
            if (seq1_empty && cur.tier[0][0] != -1) {
                State nxt = cur;
                for (int b = 0; b < kBlks; ++b) {
                    if (nxt.phys[0][b] >= 0) {
                        nxt.tier[1][b] = nxt.tier[0][b];
                        nxt.phys[1][b] = nxt.phys[0][b];
                        nxt.ref[nxt.phys[0][b]]++;
                    }
                }
                push(nxt);
            }
            // Drop seq 1 (CoW release).
            if (!seq1_empty) {
                State nxt = cur;
                for (int b = 0; b < kBlks; ++b) {
                    if (nxt.phys[1][b] >= 0) {
                        nxt.ref[nxt.phys[1][b]]--;
                        nxt.phys[1][b] = -1;
                        nxt.tier[1][b] = -1;
                    }
                }
                push(nxt);
            }
        }
        CHECK(saw_cow_share);
        CHECK(saw_all_tiers);
    }

    // 2. Formal soundness check (I2): 2-level hierarchical min-max box upper bounds
    //    UB_L1(q) >= UB_L2(q) >= max_t dot(q, k_t) with ZERO false negatives across 2000 random queries.
    {
        std::mt19937 rng(20261227u);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        constexpr size_t kDim = 64;
        constexpr size_t kLeafVecs = 16;
        constexpr size_t kLeaves = 16;

        std::vector<phollama::VkvMinMaxBox> leaves;
        std::vector<std::vector<float>> all_vecs(kLeaves, std::vector<float>(kLeafVecs * kDim));
        for (size_t l = 0; l < kLeaves; ++l) {
            for (float& v : all_vecs[l]) v = nd(rng);
            leaves.push_back(phollama::VkvMinMaxBox::from_vectors(all_vecs[l].data(), kLeafVecs, kDim));
        }
        auto super = phollama::VkvMinMaxBox::merge(leaves.data(), leaves.size(), kDim);

        std::vector<float> q(kDim);
        for (int trial = 0; trial < 2000; ++trial) {
            for (float& v : q) v = nd(rng);
            const float ub_l1 = super.upper_bound(q.data(), kDim);
            for (size_t l = 0; l < kLeaves; ++l) {
                const float ub_l2 = leaves[l].upper_bound(q.data(), kDim);
                CHECK(ub_l1 + 1e-3f >= ub_l2);
                for (size_t t = 0; t < kLeafVecs; ++t) {
                    float dot = 0.0f;
                    for (size_t d = 0; d < kDim; ++d) dot += q[d] * all_vecs[l][t * kDim + d];
                    CHECK(ub_l2 + 1e-3f >= dot);
                    CHECK(ub_l1 + 1e-3f >= dot);
                }
            }
        }
    }

    // 3. Hadamard transform self-inverse + Q8_0 / Q4_0 round-trip accuracy.
    {
        std::mt19937 rng(42u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr size_t kDim = 128;
        std::vector<float> x(kDim), y(kDim);
        for (size_t i = 0; i < kDim; ++i) x[i] = y[i] = nd(rng);
        // Inject an outlier channel to verify Hadamard improves Q4_0 fidelity.
        x[7] = y[7] = 18.0f;
        phollama::vkv_walsh_hadamard_inplace(y.data(), kDim);
        phollama::vkv_walsh_hadamard_inplace(y.data(), kDim);
        for (size_t i = 0; i < kDim; ++i) {
            CHECK(std::fabs(x[i] - y[i]) < 1e-4f);
        }

        // Q8_0 round-trip
        std::vector<uint8_t> q8(phollama::vkv_q8_0_row_bytes(kDim));
        std::vector<float> rt8(kDim);
        phollama::vkv_quantize_q8_0(x.data(), kDim, q8.data());
        phollama::vkv_dequantize_q8_0(q8.data(), kDim, rt8.data());
        float err8 = 0.0f;
        for (size_t i = 0; i < kDim; ++i) err8 += (x[i] - rt8[i]) * (x[i] - rt8[i]);
        CHECK(std::sqrt(err8 / kDim) < 0.08f);

        // Hq4_0 vs raw Q4_0 on outlier vector
        std::vector<uint8_t> q4_raw(phollama::vkv_q4_0_row_bytes(kDim));
        std::vector<uint8_t> q4_had(phollama::vkv_q4_0_row_bytes(kDim));
        std::vector<float> rt4_raw(kDim), rt4_had(kDim);
        phollama::vkv_quantize_q4_0(x.data(), kDim, q4_raw.data());
        phollama::vkv_dequantize_q4_0(q4_raw.data(), kDim, rt4_raw.data());
        std::vector<float> xh = x;
        phollama::vkv_walsh_hadamard_inplace(xh.data(), kDim);
        phollama::vkv_quantize_q4_0(xh.data(), kDim, q4_had.data());
        phollama::vkv_dequantize_q4_0(q4_had.data(), kDim, rt4_had.data());
        phollama::vkv_walsh_hadamard_inplace(rt4_had.data(), kDim);
        float err_raw = 0.0f, err_had = 0.0f;
        for (size_t i = 0; i < kDim; ++i) {
            err_raw += (x[i] - rt4_raw[i]) * (x[i] - rt4_raw[i]);
            err_had += (x[i] - rt4_had[i]) * (x[i] - rt4_had[i]);
        }
        CHECK(err_had < err_raw);
    }

    // 4. Over-provisioned LRU Working-Set Tracker + subset-coverage refresh +
    //    formal bounded invariant check (I-Cache-1..5 across 500 random refresh steps).
    {
        // Under-capacity growth: evict_ids MUST stay empty while resident <= max_resident_blocks.
        phollama::VkvWorkingSetTracker tr(0.80f, 8, /*priority_top_k=*/2);
        auto d0 = tr.plan_refresh(0, 0, {1, 2, 3, 4, 5}, 10);
        CHECK(d0.action == phollama::VkvRefreshAction::DeltaFetch);
        CHECK(d0.delta_fetch_ids.size() == 5);
        CHECK(d0.evict_ids.empty());
        CHECK(tr.resident_count(0, 0) == 5);

        // Exact subset hit -> ReuseCached (0 NVMe I/O!).
        auto d1 = tr.plan_refresh(0, 0, {1, 2, 3, 4, 5}, 10);
        CHECK(d1.action == phollama::VkvRefreshAction::ReuseCached);
        CHECK(d1.delta_fetch_ids.empty());
        CHECK(d1.evict_ids.empty());
        CHECK(d1.jaccard > 0.99f);

        // Demand changes to {1, 2, 3, 6, 7} (coverage = 3/5 = 0.60 < 0.80):
        // delta fetch ONLY {6, 7}; capacity is 10 so ZERO evictions!
        auto d2 = tr.plan_refresh(0, 0, {1, 2, 3, 6, 7}, 10);
        CHECK(d2.action == phollama::VkvRefreshAction::DeltaFetch);
        CHECK(d2.delta_fetch_ids == (std::vector<uint64_t>{6, 7}));
        CHECK(d2.evict_ids.empty());
        CHECK(tr.resident_count(0, 0) == 7);

        // Returning to {4, 5} is now a 100% cache HIT (retained in over-provisioned LRU)!
        auto d3 = tr.plan_refresh(0, 0, {1, 2, 4, 5, 6}, 10);
        CHECK(d3.action == phollama::VkvRefreshAction::ReuseCached);
        CHECK(tr.hits() == 2 && tr.misses() == 2);

        // Overflow eviction: insert 5 new blocks {10..14} when resident=7, cap=10 ->
        // need_evict = 7 + 5 - 10 = 2 oldest non-wanted blocks ({3, 7})!
        auto d4 = tr.plan_refresh(0, 0, {10, 11, 12, 13, 14}, 10);
        CHECK(d4.action == phollama::VkvRefreshAction::DeltaFetch);
        CHECK(d4.delta_fetch_ids == (std::vector<uint64_t>{10, 11, 12, 13, 14}));
        CHECK(d4.evict_ids.size() == 2);
        CHECK(tr.resident_count(0, 0) == 10);
        CHECK(std::find(d4.evict_ids.begin(), d4.evict_ids.end(), 3ULL) != d4.evict_ids.end());
        CHECK(std::find(d4.evict_ids.begin(), d4.evict_ids.end(), 7ULL) != d4.evict_ids.end());

        // seed_resident bijection check.
        phollama::VkvWorkingSetTracker st_tr(0.85f, 8, /*priority_top_k=*/2);
        st_tr.seed_resident(1, 3, 101, 4);
        st_tr.seed_resident(1, 3, 102, 4);
        st_tr.seed_resident(1, 3, 103, 4);
        CHECK(st_tr.resident_count(1, 3) == 3);
        auto sd = st_tr.plan_refresh(1, 3, {101, 102}, 4);
        CHECK(sd.action == phollama::VkvRefreshAction::ReuseCached);
        CHECK(sd.delta_fetch_ids.empty());

        // Top-priority residence guard: even when coverage >= 0.90,
        // a newly entering block inside priority_top_k=4 MUST trigger DeltaFetch.
        phollama::VkvWorkingSetTracker prio_tr(0.90f, 8, /*priority_top_k=*/4);
        std::vector<uint64_t> base_ids;
        base_ids.reserve(50);
        for (uint64_t id = 1; id <= 50; ++id) base_ids.push_back(id);
        auto pd0 = prio_tr.plan_refresh(0, 0, base_ids, 50);
        CHECK(pd0.action == phollama::VkvRefreshAction::DeltaFetch);
        CHECK(pd0.delta_fetch_ids.size() == 50);

        // Same top-4, only 1 tail block swapped (coverage = 49/50 = 0.98 >= 0.90) -> ReuseCached!
        std::vector<uint64_t> tail_swap = base_ids;
        tail_swap.back() = 999;
        auto pd1 = prio_tr.plan_refresh(0, 0, tail_swap, 50);
        CHECK(pd1.action == phollama::VkvRefreshAction::ReuseCached);
        CHECK(pd1.jaccard >= 0.90f);

        // 1 new block enters index 1 (inside priority_top_k=4), coverage = 49/50 = 0.98 >= 0.90
        // MUST trigger exact DeltaFetch containing block 777 and evicting LRU block 2!
        std::vector<uint64_t> prio_enter = base_ids;
        prio_enter[1] = 777;
        auto pd2 = prio_tr.plan_refresh(0, 0, prio_enter, 50);
        CHECK(pd2.action == phollama::VkvRefreshAction::DeltaFetch);
        CHECK(pd2.delta_fetch_ids == (std::vector<uint64_t>{777}));
        CHECK(pd2.evict_ids.size() == 1);

        // Formal bounded state-machine check of Invariants I-Cache-1..5 across 500 random steps.
        phollama::VkvWorkingSetTracker sm_tr(0.85f, 16, /*priority_top_k=*/4);
        std::mt19937 sm_rng(20261227u);
        std::uniform_int_distribution<uint64_t> pid_dist(0, 95);
        constexpr size_t kCap = 32;
        constexpr size_t kDemand = 12;
        std::unordered_set<uint64_t> model_res;
        for (int step = 0; step < 500; ++step) {
            std::vector<uint64_t> sel;
            std::unordered_set<uint64_t> want_set;
            while (sel.size() < kDemand) {
                uint64_t p = pid_dist(sm_rng);
                if (want_set.insert(p).second) sel.push_back(p);
            }
            const size_t old_sz = model_res.size();
            auto dec = sm_tr.plan_refresh(0, 0, sel, kCap);
            if (dec.action == phollama::VkvRefreshAction::DeltaFetch) {
                std::unordered_set<uint64_t> delta_set(dec.delta_fetch_ids.begin(), dec.delta_fetch_ids.end());
                std::unordered_set<uint64_t> evict_set(dec.evict_ids.begin(), dec.evict_ids.end());
                // I-Cache-2: delta ∩ evict == ∅
                for (uint64_t p : delta_set) CHECK(evict_set.count(p) == 0);
                // I-Cache-3: evict ∩ wanted == ∅
                for (uint64_t p : evict_set) CHECK(want_set.count(p) == 0);
                for (uint64_t p : evict_set) {
                    CHECK(model_res.erase(p) == 1);
                }
                for (uint64_t p : delta_set) {
                    CHECK(model_res.insert(p).second);
                }
                // I-Cache-4: |new_res| == |old_res| - |evict| + |delta|
                CHECK(model_res.size() == old_sz - evict_set.size() + delta_set.size());
                // I-Cache-5: wanted ⊆ new_res
                for (uint64_t p : want_set) CHECK(model_res.count(p) == 1);
            }
            // I-Cache-1: resident.size() <= max_resident_blocks
            CHECK(model_res.size() <= kCap);
            CHECK(sm_tr.resident_count(0, 0) == model_res.size());
        }
    }

    // 5. NvmeKvStore QSA mode: F_NOCACHE write, QD=16 coalesced read, QSA scoring, CoW fork/drop,
    //    and persistent manifest reload + mismatch rejection (I4).
    const std::string vkv_dir = tmp_dir + "/vkv_qsa_test";
    fs::create_directories(vkv_dir);
    for (auto qtype : {phollama::VkvQuantType::Hq4_0, phollama::VkvQuantType::Q8_0, phollama::VkvQuantType::AsymQ8K_Q4V}) {
        phollama::VkvStoreConfig cfg;
        cfg.dir = vkv_dir;
        cfg.model_fingerprint = 0xABCD0000ULL + static_cast<uint64_t>(qtype);
        cfg.n_layers = 2;
        cfg.n_head_kv = 2;
        cfg.head_dim_k = 64;
        cfg.head_dim_v = 64;
        cfg.block_tokens = 4;
        cfg.idx_dim = 64;
        cfg.quant = qtype;
        cfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        cfg.hadamard_enabled = true;
        cfg.persistent = true;
        cfg.check_disk_guard = false;

        std::mt19937 rng(100u + static_cast<uint32_t>(qtype));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<std::vector<float>> ref_k(12), ref_v(12);
        std::vector<float> needle_key(64, 0.0f);
        needle_key[3] = 5.0f;
        needle_key[19] = -4.0f;
        std::vector<uint64_t> pids;

        {
            phollama::NvmeKvStore store(cfg);
            std::string err;
            CHECK(store.open(&err));
            for (int b = 0; b < 12; ++b) {
                ref_k[b].resize(2 * 4 * 64);
                ref_v[b].resize(2 * 4 * 64);
                for (float& x : ref_k[b]) x = nd(rng);
                for (float& x : ref_v[b]) x = nd(rng);
                std::vector<float> ikey(64);
                for (float& x : ikey) x = nd(rng) * 0.2f;
                if (b == 7) ikey = needle_key; // planted needle block!
                uint64_t pid = 0;
                CHECK(store.append_block_f32(0, 0, b * 4, 4, ref_k[b].data(), ref_v[b].data(), ikey.data(), nullptr, &pid));
                pids.push_back(pid);
            }
            CHECK(store.sequence_block_count(0, 0) == 12);

            // QSA pooled-key streaming score must recover planted block 7 as top-1!
            std::vector<uint64_t> top_ids;
            std::vector<float> top_sc;
            CHECK(store.score_qsa_index(0, 0, needle_key.data(), 1, 1, 12, 3, top_ids, top_sc));
            CHECK(top_ids.size() == 3);
            CHECK(top_ids[0] == pids[7]);

            // CoW fork seq 0 -> seq 1 (0 disk writes, shared refcounts).
            CHECK(store.fork_sequence(0, 1));
            CHECK(store.sequence_block_count(1, 0) == 12);
            store.drop_sequence(0);
            // Blocks must still be readable via seq 1!
            std::vector<phollama::VkvDecodedBlock> decoded;
            CHECK(store.read_blocks_f32({pids[0], pids[7], pids[11]}, decoded));
            CHECK(decoded.size() == 3);
            CHECK(decoded[1].physical_id == pids[7]);
            // Verify cosine similarity of round-tripped K and V.
            auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
                double dot = 0, na = 0, nb = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += a[i] * b[i];
                    na += a[i] * a[i];
                    nb += b[i] * b[i];
                }
                return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            };
            const float min_cos = (qtype == phollama::VkvQuantType::Q8_0) ? 0.999f : 0.96f;
            CHECK(cos_sim(decoded[1].k_f32, ref_k[7]) > min_cos);
            CHECK(cos_sim(decoded[1].v_f32, ref_v[7]) > min_cos);

            const auto st = store.stats();
            CHECK(st.cow_forks == 1);
            CHECK(st.cow_freed_blocks == 0);
            CHECK(st.pread_blocks == 3);
            store.close();
        }

        // Reload persistent manifest and verify seq 1 survived restart.
        {
            phollama::NvmeKvStore store2(cfg);
            CHECK(store2.open());
            CHECK(store2.sequence_block_count(1, 0) == 12);
            CHECK(store2.sequence_block_count(0, 0) == 0);
            store2.truncate_sequence(1, 19); // keep blocks ending <= pos 19 (5 blocks: 0..4)
            CHECK(store2.sequence_block_count(1, 0) == 5);
            store2.drop_sequence(1);
            CHECK(store2.stats().cow_freed_blocks == 12);
            store2.close();
        }
    }

    // 6. NvmeKvStore HierarchicalBox mode: 2-level pruning recovers planted needle block
    //    while pruning most cold superboxes.
    {
        const std::string box_dir = tmp_dir + "/vkv_box_test";
        phollama::VkvStoreConfig cfg;
        cfg.dir = box_dir;
        cfg.model_fingerprint = 0xBEEF1234ULL;
        cfg.n_layers = 1;
        cfg.n_head_kv = 2;
        cfg.head_dim_k = 32;
        cfg.head_dim_v = 32;
        cfg.block_tokens = 16;
        cfg.superbox_fanout = 4; // 64 tokens per superbox
        cfg.quant = phollama::VkvQuantType::Hq4_0;
        cfg.index_kind = phollama::VkvIndexKind::HierarchicalBox;
        cfg.check_disk_guard = false;
        cfg.persistent = true;

        std::mt19937 rng(777u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> needle_vec(32, 0.0f);
        needle_vec[5] = 10.0f;
        needle_vec[11] = -9.0f;
        uint64_t target_pid = 0;

        {
            phollama::NvmeKvStore store(cfg);
            CHECK(store.open());
            for (int b = 0; b < 40; ++b) { // 10 superboxes
                std::vector<float> kb(2 * 16 * 32), vb(2 * 16 * 32);
                for (float& x : kb) x = nd(rng);
                for (float& x : vb) x = nd(rng);
                if (b == 27) {
                    // Plant needle in group 1, token 9 of block 27.
                    std::memcpy(kb.data() + (1 * 16 + 9) * 32, needle_vec.data(), 32 * sizeof(float));
                }
                uint64_t pid = 0;
                CHECK(store.append_block_f32(0, 0, b * 16, 16, kb.data(), vb.data(), nullptr, nullptr, &pid));
                if (b == 27) target_pid = pid;
            }
            std::vector<uint64_t> cands;
            CHECK(store.query_hierarchical_box(0, 0, 1, needle_vec.data(), 1, 2, 4, cands));
            CHECK(!cands.empty());
            CHECK(std::find(cands.begin(), cands.end(), target_pid) != cands.end());
            const auto st = store.stats();
            CHECK(st.l1_boxes_scanned == 10);
            CHECK(st.l2_boxes_pruned > 0);
            store.close();
        }
        // Reopen persistent box store and verify L1 superboxes rebuilt cleanly.
        {
            phollama::NvmeKvStore store2(cfg);
            CHECK(store2.open());
            std::vector<uint64_t> cands;
            CHECK(store2.query_hierarchical_box(0, 0, 1, needle_vec.data(), 1, 2, 4, cands));
            CHECK(std::find(cands.begin(), cands.end(), target_pid) != cands.end());
            store2.close();
        }
    }

    // 7. Phase 3: Reversible KVzip (F5 extension) + 2-level hierarchical box recall + 'PHVK' footer.
    {
        auto put_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
            const auto* p = reinterpret_cast<const uint8_t*>(&v);
            b.insert(b.end(), p, p + 4);
        };
        auto put_i32 = [](std::vector<uint8_t>& b, int32_t v) {
            const auto* p = reinterpret_cast<const uint8_t*>(&v);
            b.insert(b.end(), p, p + 4);
        };
        auto put_u64 = [](std::vector<uint8_t>& b, uint64_t v) {
            const auto* p = reinterpret_cast<const uint8_t*>(&v);
            b.insert(b.end(), p, p + 8);
        };

        // Build a synthetic F32 llama_state_seq blob: 4 layers, 2 KV heads, head_dim=16, 96 tokens.
        constexpr uint32_t kLayers = 4;
        constexpr uint32_t kHeadKv = 2;
        constexpr uint32_t kDim = 16;
        constexpr uint32_t kRowElems = kHeadKv * kDim;
        constexpr uint32_t kTokens = 96;
        constexpr uint32_t kNeedlePos = 37;
        std::mt19937 rng(314159u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> needle_q(kDim, 0.0f);
        needle_q[2] = 9.0f;
        needle_q[9] = -8.0f;

        std::vector<uint8_t> full_blob;
        put_u32(full_blob, 0xaf143cd8u); // kSeqStateMagic
        put_i32(full_blob, 0);           // outer_seq_id
        put_u32(full_blob, 1u);          // n_stream
        put_u32(full_blob, kTokens);
        for (uint32_t t = 0; t < kTokens; ++t) {
            put_i32(full_blob, static_cast<int32_t>(t));
            put_u32(full_blob, 1u);
            put_i32(full_blob, 0);
        }
        put_u32(full_blob, 0u); // v_trans = 0
        put_u32(full_blob, kLayers);
        put_u32(full_blob, 0u); // n_rot_k
        put_u32(full_blob, 0u); // n_rot_v
        const uint64_t row_bytes = kRowElems * sizeof(float);
        for (uint32_t il = 0; il < kLayers; ++il) {
            put_i32(full_blob, 0); // GGML_TYPE_F32
            put_u64(full_blob, row_bytes);
            for (uint32_t t = 0; t < kTokens; ++t) {
                std::vector<float> row(kRowElems);
                for (float& x : row) x = nd(rng);
                if (t == kNeedlePos && il == 2) {
                    // Plant strong needle in layer 2, kv_group 1 at pos 37.
                    std::memcpy(row.data() + kDim, needle_q.data(), kDim * sizeof(float));
                }
                const auto* p = reinterpret_cast<const uint8_t*>(row.data());
                full_blob.insert(full_blob.end(), p, p + row_bytes);
            }
        }
        for (uint32_t il = 0; il < kLayers; ++il) {
            put_i32(full_blob, 0); // GGML_TYPE_F32
            put_u64(full_blob, row_bytes);
            for (uint32_t t = 0; t < kTokens; ++t) {
                std::vector<float> row(kRowElems, 0.1f * static_cast<float>(t));
                const auto* p = reinterpret_cast<const uint8_t*>(row.data());
                full_blob.insert(full_blob.end(), p, p + row_bytes);
            }
        }

        // Low score for needle position so destructive KVzip evicts it into the cold NVMe tier!
        std::vector<double> ext_scores(kTokens, 1.0);
        for (uint32_t t = 30; t < 45; ++t) ext_scores[t] = -10.0;

        phollama::VkvStoreConfig cfg;
        cfg.dir = tmp_dir + "/vkv_kvzip_test";
        cfg.model_fingerprint = 0xCAFE5566ULL;
        cfg.n_layers = kLayers;
        cfg.n_head_kv = kHeadKv;
        cfg.head_dim_k = kDim;
        cfg.head_dim_v = kDim;
        cfg.block_tokens = 16;
        cfg.superbox_fanout = 2;
        cfg.quant = phollama::VkvQuantType::Q8_0;
        cfg.index_kind = phollama::VkvIndexKind::HierarchicalBox;
        cfg.check_disk_guard = false;
        cfg.persistent = true;

        phollama::NvmeKvStore store(cfg);
        CHECK(store.open());

        std::vector<uint8_t> comp_blob;
        phollama::KvzipBlobStats kst{};
        CHECK(phollama::compress_llama_seq_state_kvzip_tiered(
            full_blob, kTokens, 0.40f, {}, comp_blob, &store, 7u, &kst, 4u, 8u, &ext_scores));
        CHECK(kst.kept_cells < kst.original_cells);
        CHECK(kst.demoted_cells == (kst.original_cells - kst.kept_cells));
        CHECK(kst.demoted_blocks > 0);

        // 'PHVK' footer round-trip check.
        const auto wrapped = phollama::encode_kvzip_vkv_footer(comp_blob, 7u, kst.demoted_blocks);
        std::vector<uint8_t> unwrapped;
        uint32_t out_seq = 0, out_blks = 0;
        bool has_vkv = false;
        CHECK(phollama::decode_kvzip_vkv_footer(wrapped, unwrapped, out_seq, out_blks, has_vkv));
        CHECK(has_vkv && out_seq == 7u && out_blks == kst.demoted_blocks);
        CHECK(unwrapped == comp_blob);

        // Nested 'PHKZ' + 'PHVK' footer round-trip check (matching KvDiskCache::save_kvzip_entry).
        const auto wrapped_vkv = phollama::encode_kvzip_vkv_footer(comp_blob, 7u, kst.demoted_blocks);
        const auto wrapped_nested = phollama::encode_kvzip_footer(wrapped_vkv, kTokens, kst.kept_cells);
        std::vector<uint8_t> after_phkz, after_phvk;
        uint32_t n_log = 0, n_phys = 0, n_seq = 0, n_blks = 0;
        bool is_kvz = false, n_has_vkv = false;
        CHECK(phollama::decode_kvzip_footer(wrapped_nested, after_phkz, n_log, n_phys, is_kvz));
        CHECK(is_kvz && n_log == kTokens && n_phys == kst.kept_cells);
        CHECK(phollama::decode_kvzip_vkv_footer(after_phkz, after_phvk, n_seq, n_blks, n_has_vkv));
        CHECK(n_has_vkv && n_seq == 7u && n_blks == kst.demoted_blocks);
        CHECK(after_phvk == comp_blob);

        // Recall evicted needle via 2-level hierarchical box index and merge disjointly (Invariant I1).
        phollama::VkvQueryGroup qg;
        qg.layer = 2;
        qg.kv_group = 1;
        qg.n_q = 1;
        qg.q_vecs = needle_q;

        std::vector<uint8_t> merged_blob;
        phollama::KvzipRecallStats rst{};
        CHECK(phollama::recall_cold_kv_blocks_for_query(
            comp_blob, store, 7u, {qg}, 2, 2, 12, merged_blob, &rst));
        CHECK(rst.recalled_cells > 0);
        CHECK(rst.elapsed_us < 200000u); // well under 200 ms

        // Parse merged blob header and verify strictly increasing unique positions containing kNeedlePos!
        uint32_t m_cells = 0;
        std::memcpy(&m_cells, merged_blob.data() + 12, 4);
        CHECK(m_cells > kst.kept_cells);
        bool found_needle = false;
        int32_t prev_pos = -1;
        size_t off = 16;
        for (uint32_t i = 0; i < m_cells; ++i) {
            int32_t p = 0;
            std::memcpy(&p, merged_blob.data() + off, 4);
            off += 12; // pos + n_seq + seq_id
            CHECK(p > prev_pos); // Invariant I1: strictly unique and sorted
            prev_pos = p;
            if (static_cast<uint32_t>(p) == kNeedlePos) found_needle = true;
        }
        CHECK(found_needle);
        store.close();
    }

    // 8. Accelerated score_qsa_index correctness and latency check over 4,096 blocks.
    {
        phollama::VkvStoreConfig cfg;
        cfg.dir = tmp_dir + "/vkv_qsa_accel_test";
        cfg.model_fingerprint = 0x12349988ULL;
        cfg.n_layers = 1;
        cfg.n_head_kv = 1;
        cfg.head_dim_k = 32;
        cfg.head_dim_v = 32;
        cfg.block_tokens = 4;
        cfg.idx_dim = 128;
        cfg.quant = phollama::VkvQuantType::Hq4_0;
        cfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        cfg.check_disk_guard = false;
        cfg.persistent = false;

        phollama::NvmeKvStore store(cfg);
        CHECK(store.open());
        std::mt19937 rng(2026u);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        std::vector<float> zero_k(1 * 4 * 32, 0.0f);
        std::vector<float> zero_v(1 * 4 * 32, 0.0f);
        std::vector<float> q_idx(8 * 4 * 128, 0.0f);
        for (float& x : q_idx) x = nd(rng);
        std::vector<float> needle_key(128, 0.0f);
        for (size_t d = 0; d < 128; ++d) needle_key[d] = q_idx[3 * 4 * 128 + d] * 6.0f;

        std::vector<std::vector<float>> all_keys(4096, std::vector<float>(128));
        uint64_t needle_pid = 0;
        for (uint32_t b = 0; b < 4096; ++b) {
            for (float& x : all_keys[b]) x = nd(rng);
            if (b == 3001u) all_keys[b] = needle_key;
            uint64_t pid = 0;
            CHECK(store.append_block_f32(0, 0, static_cast<int32_t>(b * 4), 4,
                                         zero_k.data(), zero_v.data(),
                                         all_keys[b].data(), nullptr, &pid));
            if (b == 3001u) needle_pid = pid;
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint64_t> top_ids;
        std::vector<float> top_sc;
        CHECK(store.score_qsa_index(0, 0, q_idx.data(), 4, 8, 4096, 8, top_ids, top_sc));
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(top_ids.size() == 8);
        CHECK(top_ids[0] == needle_pid);

        // Verify top-1 score matches scalar reference over quantized key within 1e-3.
        std::vector<float> deq_needle;
        CHECK(store.read_qsa_pooled_keys({needle_pid}, deq_needle));
        float ref_best = -1e30f;
        const float inv_sq = 1.0f / std::sqrt(128.0f);
        for (uint32_t t = 0; t < 8; ++t) {
            float sum_h = 0.0f;
            for (uint32_t h = 0; h < 4; ++h) {
                float dot = 0.0f;
                const float* qv = q_idx.data() + (t * 4 + h) * 128;
                for (size_t d = 0; d < 128; ++d) dot += qv[d] * deq_needle[d];
                if (dot > 0.0f) sum_h += dot;
            }
            ref_best = std::max(ref_best, sum_h * inv_sq);
        }
        CHECK(std::fabs(top_sc[0] - ref_best) < 1e-3f);
        std::cout << "  [NvmeVkv] score_qsa_index(4096 blk, 8x4x128) = " << ms << " ms\n";
        CHECK(ms < 50.0);
        store.close();
    }

    // 9. Multi-token scale-invariant peak-normalized QSA scoring:
    //    10 boilerplate queries with 5x norm matching 16 boilerplate blocks must NOT
    //    drown out 1 needle query with 1x norm matching b_needle when top_k_blocks=16.
    {
        phollama::VkvStoreConfig cfg;
        cfg.dir = tmp_dir + "/vkv_qsa_norm_test";
        cfg.model_fingerprint = 0x55667788ULL;
        cfg.n_layers = 1;
        cfg.n_head_kv = 1;
        cfg.head_dim_k = 32;
        cfg.head_dim_v = 32;
        cfg.block_tokens = 4;
        cfg.idx_dim = 64;
        cfg.quant = phollama::VkvQuantType::Hq4_0;
        cfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        cfg.check_disk_guard = false;
        cfg.persistent = false;

        phollama::NvmeKvStore store(cfg);
        CHECK(store.open());
        std::vector<float> zero_k(1 * 4 * 32, 0.0f);
        std::vector<float> zero_v(1 * 4 * 32, 0.0f);

        // 16 boilerplate blocks aligned with orthogonal dims [0..15] (scaled by 5.0),
        // plus 1 needle block aligned with dim 31 (scaled by 1.0), and 16 distractor blocks.
        uint64_t b_needle = 0;
        for (uint32_t b = 0; b < 33; ++b) {
            std::vector<float> ikey(64, 0.0f);
            if (b < 16) {
                // Strong boilerplate block on dim b with magnitude 5.0.
                ikey[b] = 5.0f;
            } else if (b == 16) {
                // Single needle block on dim 31 with magnitude 1.0.
                ikey[31] = 1.0f;
            } else {
                // Additional strong boilerplate blocks slightly weaker than top 16.
                ikey[b - 17] = 4.5f;
            }
            uint64_t pid = 0;
            CHECK(store.append_block_f32(0, 0, static_cast<int32_t>(b * 4), 4,
                                         zero_k.data(), zero_v.data(),
                                         ikey.data(), nullptr, &pid));
            if (b == 16) b_needle = pid;
        }

        // 11 query tokens (1 head each): 10 boilerplate queries with 5x norm
        // covering dims 0..9 (also matching dims 10..15 slightly via small cross term),
        // and 1 needle query with 1x norm targeting dim 31.
        std::vector<float> q_idx(11 * 64, 0.0f);
        for (uint32_t t = 0; t < 10; ++t) {
            q_idx[t * 64 + t] = 5.0f;
            for (uint32_t d = 0; d < 16; ++d) {
                if (d != t) q_idx[t * 64 + d] = 4.0f;
            }
        }
        q_idx[10 * 64 + 31] = 1.0f;

        std::vector<uint64_t> top_ids;
        std::vector<float> top_sc;
        CHECK(store.score_qsa_index(0, 0, q_idx.data(), 1, 11, 33, 16, top_ids, top_sc));
        CHECK(top_ids.size() == 16);
        CHECK(std::find(top_ids.begin(), top_ids.end(), b_needle) != top_ids.end());
        store.close();
    }

    // 10. Bit-exact zero-float Q4_0 -> Q8_0 repack parity (max_abs_err == 0.0f).
    {
        std::mt19937 rng(98765u);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        constexpr size_t kN = 1024;
        std::vector<float> src(kN), d4(kN), d8(kN);
        for (float& x : src) x = nd(rng);
        std::vector<uint8_t> q4(phollama::vkv_q4_0_row_bytes(kN));
        std::vector<uint8_t> q8(phollama::vkv_q8_0_row_bytes(kN));
        phollama::vkv_quantize_q4_0(src.data(), kN, q4.data());
        phollama::vkv_repack_q4_0_to_q8_0(q4.data(), kN, q8.data());
        phollama::vkv_dequantize_q4_0(q4.data(), kN, d4.data());
        phollama::vkv_dequantize_q8_0(q8.data(), kN, d8.data());
        float max_err = 0.0f;
        for (size_t i = 0; i < kN; ++i) {
            max_err = std::max(max_err, std::fabs(d4[i] - d8[i]));
        }
        CHECK(max_err == 0.0f);
    }

    // 11. Per-layer contiguous 64-block slab allocation across 10 interleaved layers
    //     and coalesced single-pread read of 16 consecutive blocks within a layer.
    {
        phollama::VkvStoreConfig cfg;
        cfg.dir = tmp_dir + "/vkv_slab_test";
        cfg.model_fingerprint = 0x51AB0001ULL;
        cfg.n_layers = 10;
        cfg.n_head_kv = 1;
        cfg.head_dim_k = 32;
        cfg.head_dim_v = 32;
        cfg.block_tokens = 4;
        cfg.idx_dim = 64;
        cfg.quant = phollama::VkvQuantType::Hq4_0;
        cfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        cfg.check_disk_guard = false;
        cfg.persistent = true;

        std::vector<std::vector<uint64_t>> layer_pids(10);
        {
            phollama::NvmeKvStore store(cfg);
            CHECK(store.open());
            std::vector<float> zk(4 * 32, 0.0f), zv(4 * 32, 0.0f), zi(64, 0.0f);
            for (int b = 0; b < 16; ++b) {
                for (uint32_t l = 0; l < 10; ++l) {
                    uint64_t pid = 0;
                    CHECK(store.append_block_f32(0, l, b * 4, 4, zk.data(), zv.data(), zi.data(), nullptr, &pid));
                    layer_pids[l].push_back(pid);
                }
            }
            for (uint32_t l = 0; l < 10; ++l) {
                for (size_t i = 1; i < layer_pids[l].size(); ++i) {
                    CHECK(layer_pids[l][i] == layer_pids[l][i - 1] + 1u);
                }
            }
            const auto st0 = store.stats();
            CHECK(st0.total_physical_blocks - st0.free_physical_blocks == 160u);
            std::vector<phollama::VkvRawBlock> raw;
            CHECK(store.read_blocks_raw(layer_pids[3], raw));
            CHECK(raw.size() == 16u);
            const auto st1 = store.stats();
            CHECK(st1.pread_ops - st0.pread_ops == 1u);
            store.close();
        }
        // Reopen persistent slab manifest and confirm exact alive block count preserved.
        {
            phollama::NvmeKvStore store2(cfg);
            CHECK(store2.open());
            CHECK(store2.sequence_block_count(0, 3) == 16u);
            store2.drop_sequence(0);
            const auto st2 = store2.stats();
            CHECK(st2.total_physical_blocks - st2.free_physical_blocks == 0u);
            store2.close();
        }
    }

    // 12. Single-token NEON direct Q8_0 score_qsa_index parity (< 1e-4) and latency (< 20.0 ms)
    //     across 4,096 blocks.
    {
        phollama::VkvStoreConfig cfg;
        cfg.dir = tmp_dir + "/vkv_qsa_neon_test";
        cfg.model_fingerprint = 0x9E040001ULL;
        cfg.n_layers = 1;
        cfg.n_head_kv = 1;
        cfg.head_dim_k = 32;
        cfg.head_dim_v = 32;
        cfg.block_tokens = 4;
        cfg.idx_dim = 128;
        cfg.quant = phollama::VkvQuantType::Hq4_0;
        cfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        cfg.check_disk_guard = false;
        cfg.persistent = false;

        phollama::NvmeKvStore store(cfg);
        CHECK(store.open());
        std::mt19937 rng(4242u);
        std::normal_distribution<float> nd(0.0f, 0.4f);
        std::vector<float> zk(4 * 32, 0.0f), zv(4 * 32, 0.0f);
        std::vector<float> q_idx(4 * 128, 0.0f);
        for (float& x : q_idx) x = nd(rng);
        std::vector<uint64_t> all_pids;
        all_pids.reserve(4096);
        uint64_t needle_pid = 0;
        for (uint32_t b = 0; b < 4096; ++b) {
            std::vector<float> ik(128);
            for (float& x : ik) x = nd(rng);
            if (b == 2777u) {
                for (size_t d = 0; d < 128; ++d) ik[d] = q_idx[d] * 5.0f;
            }
            uint64_t pid = 0;
            CHECK(store.append_block_f32(0, 0, static_cast<int32_t>(b * 4), 4,
                                         zk.data(), zv.data(), ik.data(), nullptr, &pid));
            all_pids.push_back(pid);
            if (b == 2777u) needle_pid = pid;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint64_t> top_ids;
        std::vector<float> top_sc;
        CHECK(store.score_qsa_index(0, 0, q_idx.data(), 4, 1, 4096, 16, top_ids, top_sc));
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(top_ids.size() == 16);
        CHECK(top_ids[0] == needle_pid);

        std::vector<float> deq;
        CHECK(store.read_qsa_pooled_keys(top_ids, deq));
        const float inv_sq = 1.0f / std::sqrt(128.0f);
        float max_err = 0.0f;
        for (size_t r = 0; r < top_ids.size(); ++r) {
            float sum_h = 0.0f;
            for (uint32_t h = 0; h < 4; ++h) {
                float dot = 0.0f;
                for (size_t d = 0; d < 128; ++d) {
                    dot += q_idx[h * 128 + d] * deq[r * 128 + d];
                }
                if (dot > 0.0f) sum_h += dot;
            }
            max_err = std::max(max_err, std::fabs(top_sc[r] - sum_h * inv_sq));
        }
        std::cout << "  [NvmeVkv] neon score_qsa_index(4096 blk, 1x4x128) = " << ms
                  << " ms, max_err = " << max_err << "\n";
        CHECK(max_err < 1e-4f);
        CHECK(ms < 20.0);
        store.close();
    }

    // 13. Multi-turn CoW snapshot/restore lifecycle for hybrid-radix VKV entries.
    {
        phollama::VkvStoreConfig cfg;
        cfg.dir = tmp_dir + "/vkv_cow_snap_test";
        cfg.model_fingerprint = 0x55AA1122ULL;
        cfg.n_layers = 2;
        cfg.n_head_kv = 1;
        cfg.head_dim_k = 32;
        cfg.head_dim_v = 32;
        cfg.block_tokens = 4;
        cfg.idx_dim = 32;
        cfg.quant = phollama::VkvQuantType::Q8_0;
        cfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        cfg.check_disk_guard = false;
        cfg.persistent = true;

        phollama::NvmeKvStore store(cfg);
        CHECK(store.open());
        phollama::VkvWorkingSetTracker tracker(0.85f, 64u, 4u);

        std::vector<float> zk(4 * 32, 0.1f), zv(4 * 32, 0.2f), zi(32, 0.3f);
        std::vector<uint64_t> prefill_pids;
        for (uint32_t l = 0; l < 2; ++l) {
            for (uint32_t b = 0; b < 8; ++b) {
                uint64_t pid = 0;
                CHECK(store.append_block_f32(0u, l, static_cast<int32_t>(b * 4), 4,
                                             zk.data(), zv.data(), zi.data(), nullptr, &pid));
                tracker.seed_resident(0u, l, pid, 4u);
                if (l == 0) prefill_pids.push_back(pid);
            }
        }
        const auto snap_trk = tracker.snapshot_sequence(0u);
        const uint32_t snap_seq = 0x40000000u;
        CHECK(store.fork_sequence(0u, snap_seq));

        // Simulate Turn 1 decode evicting more blocks on seq 0.
        for (uint32_t l = 0; l < 2; ++l) {
            uint64_t pid = 0;
            CHECK(store.append_block_f32(0u, l, 32, 4, zk.data(), zv.data(), zi.data(), nullptr, &pid));
            tracker.seed_resident(0u, l, pid, 4u);
        }
        CHECK(store.sequence_block_count(0u, 0u) == 9u);

        // Simulate Turn 2 hybrid-radix restore: drop seq 0, fork snapshot back, restore tracker, append Turn 2 blocks.
        store.drop_sequence(0u);
        tracker.reset_sequence(0u);
        CHECK(store.sequence_block_count(0u, 0u) == 0u);
        CHECK(store.sequence_block_count(snap_seq, 0u) == 8u);

        CHECK(store.fork_sequence(snap_seq, 0u));
        tracker.restore_sequence(0u, snap_trk);
        CHECK(store.sequence_block_count(0u, 0u) == 8u);
        CHECK(tracker.resident_count(0u, 0u) == 4u);
        CHECK(tracker.resident_count(0u, 1u) == 4u);

        // Verify exact resident set matches snapshot via plan_refresh (all missing -> DeltaFetch, resident -> ReuseCached).
        const auto dec_hit = tracker.plan_refresh(0u, 0u, {prefill_pids[4], prefill_pids[5], prefill_pids[6], prefill_pids[7]}, 4u);
        CHECK(dec_hit.action == phollama::VkvRefreshAction::ReuseCached);

        // Append Turn 2 block at pos 32: must succeed with zero duplicates and contiguous positions.
        for (uint32_t l = 0; l < 2; ++l) {
            uint64_t pid = 0;
            CHECK(store.append_block_f32(0u, l, 32, 4, zk.data(), zv.data(), zi.data(), nullptr, &pid));
            CHECK(store.sequence_block_count(0u, l) == 9u);
        }

        // Release snapshot cleanly without harming seq 0.
        store.drop_sequence(snap_seq);
        CHECK(store.sequence_block_count(0u, 0u) == 9u);
        CHECK(store.stats().active_bytes > 0u);
        store.drop_sequence(0u);
        CHECK(store.sequence_block_count(0u, 0u) == 0u);
        CHECK(store.stats().active_bytes == 0u);
        store.clear_all();
        CHECK(store.stats().active_bytes == 0u);
        store.close();
    }

    // 10. [VkvDiskLeakAndOrphanCleanup] Ephemeral unlink on close, flock-safe orphan reaping,
    //     and physical file truncation on drop_sequence when all blocks become free.
    {
        const std::string leak_dir = tmp_dir + "/vkv_leak_cleanup_test";
        fs::create_directories(leak_dir);

        // 10a. Ephemeral close removes all vkv_* files.
        phollama::VkvStoreConfig ecfg;
        ecfg.dir = leak_dir;
        ecfg.model_fingerprint = 0xCAFEBABE11223344ULL;
        ecfg.max_bytes = 64ULL << 20;
        ecfg.n_layers = 2;
        ecfg.n_head_kv = 2;
        ecfg.head_dim_k = 64;
        ecfg.head_dim_v = 64;
        ecfg.block_tokens = 4;
        ecfg.idx_dim = 64;
        ecfg.quant = phollama::VkvQuantType::Hq4_0;
        ecfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        ecfg.persistent = false;
        ecfg.check_disk_guard = false;

        std::vector<float> zk(4 * 2 * 64, 0.25f);
        std::vector<float> zv(4 * 2 * 64, -0.25f);
        std::vector<float> zi(64, 0.5f);

        {
            phollama::NvmeKvStore s(ecfg);
            std::string err;
            CHECK(s.open(&err));
            uint64_t pid = 0;
            CHECK(s.append_block_f32(0u, 0u, 0, 4, zk.data(), zv.data(), zi.data(), nullptr, &pid));
            CHECK(fs::exists(s.blk_path()));
            CHECK(fs::file_size(s.blk_path()) > 4096u);
            // 10c. drop_sequence truncates physical files back to 4 KiB when empty.
            s.drop_sequence(0u);
            CHECK(s.stats().active_bytes == 0u);
            CHECK(s.stats().disk_bytes == 8192u);
            CHECK(fs::file_size(s.blk_path()) == 4096u);
            CHECK(fs::file_size(s.idx_path()) == 4096u);
            s.close();
            CHECK(!fs::exists(s.blk_path()));
            CHECK(!fs::exists(s.idx_path()));
            CHECK(!fs::exists(s.man_path()));
        }

        // 10b. Live lock protection + orphaned/stray reaping.
        phollama::NvmeKvStore live(ecfg);
        std::string lerr;
        CHECK(live.open(&lerr));
        uint64_t lpid = 0;
        CHECK(live.append_block_f32(0u, 0u, 0, 4, zk.data(), zv.data(), zi.data(), nullptr, &lpid));

        const std::string stale_blk = leak_dir + "/vkv_deadbeef00000001.kvblk";
        const std::string stale_idx = leak_dir + "/vkv_deadbeef00000001.kvidx";
        const std::string stale_man = leak_dir + "/vkv_deadbeef00000001.kvman";
        const std::string stray_man = leak_dir + "/vkv_stray000000000002.kvman";
        for (const auto& sp : {stale_blk, stale_idx, stale_man, stray_man}) {
            std::ofstream ofs(sp, std::ios::binary | std::ios::trunc);
            ofs << "stale";
        }
        const size_t removed = phollama::NvmeKvStore::cleanup_orphaned_files(leak_dir);
        CHECK(removed == 4u);
        CHECK(!fs::exists(stale_blk) && !fs::exists(stale_idx) &&
              !fs::exists(stale_man) && !fs::exists(stray_man));
        // Live locked store must survive untouched.
        CHECK(fs::exists(live.blk_path()));
        CHECK(fs::exists(live.idx_path()));
        live.close();
        size_t leftover = 0;
        for (const auto& e : fs::directory_iterator(leak_dir)) {
            if (e.path().filename().string().rfind("vkv_", 0) == 0) ++leftover;
        }
        CHECK(leftover == 0u);
    }

    // 11. [VkvDirectIoAndAlignment] 4 KiB-aligned Direct-I/O buffers, file headers,
    //     multi-run coalesced reads, clear_all truncation, and persistent reopen.
    {
        const size_t test_sizes[] = {0u, 1u, 17u, 4095u, 4096u, 4097u, 12288u, 65536u};
        for (size_t sz : test_sizes) {
            phollama::VkvAlignedBuffer buf;
            CHECK(buf.resize_zero(sz));
            CHECK(buf.size() == sz);
            if (sz > 0) {
                CHECK(buf.data() != nullptr);
                CHECK((reinterpret_cast<uintptr_t>(buf.data()) % phollama::kVkvDirectIoAlign) == 0u);
                CHECK((buf.capacity() % phollama::kVkvDirectIoAlign) == 0u);
                CHECK(buf.capacity() >= sz);
                for (size_t j = 0; j < buf.capacity(); ++j) {
                    CHECK(buf.data()[j] == 0u);
                }
                buf.data()[0] = 0x5Au;
                phollama::VkvAlignedBuffer moved(std::move(buf));
                CHECK(buf.data() == nullptr && buf.size() == 0u && buf.capacity() == 0u);
                CHECK(moved.size() == sz && moved.data()[0] == 0x5Au);
                phollama::VkvAlignedBuffer moved2;
                moved2 = std::move(moved);
                CHECK(moved.data() == nullptr && moved.size() == 0u);
                CHECK(moved2.size() == sz && moved2.data()[0] == 0x5Au);
                moved2.clear();
                CHECK(moved2.empty() && moved2.size() == 0u);
            }
        }

        const std::string dio_dir = tmp_dir + "/vkv_dio_align_test";
        fs::create_directories(dio_dir);

        phollama::VkvStoreConfig dcfg;
        dcfg.dir = dio_dir;
        dcfg.model_fingerprint = 0x55AA112233445566ULL;
        dcfg.max_bytes = 64ULL << 20;
        dcfg.n_layers = 2;
        dcfg.n_head_kv = 2;
        dcfg.head_dim_k = 64;
        dcfg.head_dim_v = 64;
        dcfg.block_tokens = 4;
        dcfg.idx_dim = 64;
        dcfg.quant = phollama::VkvQuantType::Hq4_0;
        dcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        dcfg.persistent = true;
        dcfg.check_disk_guard = false;

        constexpr size_t kElems = 4u * 2u * 64u;
        constexpr size_t kBlocksPerLayer = 12u;
        std::vector<uint64_t> all_pids;
        std::vector<std::vector<float>> k_written;
        std::vector<std::vector<float>> v_written;

        {
            phollama::NvmeKvStore store(dcfg);
            std::string err;
            CHECK(store.open(&err));
            CHECK(store.is_direct_io_active() == store.stats().direct_io_active);
#if defined(__APPLE__)
            CHECK(store.is_direct_io_active());
#endif
            // Verify .kvblk and .kvidx headers on disk.
            {
                std::ifstream bifs(store.blk_path(), std::ios::binary);
                char magic[8] = {};
                bifs.read(magic, 8);
                CHECK(std::memcmp(magic, "PHKB0001", 8) == 0);
                std::ifstream iifs(store.idx_path(), std::ios::binary);
                std::memset(magic, 0, sizeof(magic));
                iifs.read(magic, 8);
                CHECK(std::memcmp(magic, "PHKI0001", 8) == 0);
            }

            std::vector<float> idx_vec(64u, 0.25f);
            for (uint32_t layer = 0; layer < 2u; ++layer) {
                for (size_t b = 0; b < kBlocksPerLayer; ++b) {
                    const float base = static_cast<float>(layer * 100u + b) * 0.05f;
                    std::vector<float> kf(kElems, base);
                    std::vector<float> vf(kElems, -base - 0.1f);
                    for (size_t t = 0; t < kElems; ++t) {
                        kf[t] += static_cast<float>(t % 7u) * 0.01f;
                        vf[t] -= static_cast<float>(t % 5u) * 0.01f;
                    }
                    uint64_t pid = 0;
                    CHECK(store.append_block_f32(
                        0u, layer, static_cast<int32_t>(b * 4u), 4u,
                        kf.data(), vf.data(), idx_vec.data(), nullptr, &pid));
                    all_pids.push_back(pid);
                    k_written.push_back(std::move(kf));
                    v_written.push_back(std::move(vf));
                }
            }

            // Pick 12 non-contiguous blocks across both layers.
            std::vector<uint64_t> pick;
            std::vector<size_t> pick_idx;
            for (size_t i = 0; i < all_pids.size(); i += 2u) {
                pick.push_back(all_pids[i]);
                pick_idx.push_back(i);
            }
            CHECK(pick.size() == 12u);

            std::vector<phollama::VkvRawBlock> raw_out;
            CHECK(store.read_blocks_raw(pick, raw_out));
            CHECK(raw_out.size() == 12u);

            std::vector<phollama::VkvDecodedBlock> f32_out;
            CHECK(store.read_blocks_f32(pick, f32_out));
            CHECK(f32_out.size() == 12u);

            std::unordered_map<uint64_t, size_t> pid_to_idx;
            for (size_t i = 0; i < all_pids.size(); ++i) pid_to_idx[all_pids[i]] = i;

            for (const auto& rb : raw_out) {
                CHECK(!rb.k_bytes.empty() && !rb.v_bytes.empty());
                CHECK(pid_to_idx.count(rb.physical_id) == 1u);
            }
            for (const auto& db : f32_out) {
                const size_t oi = pid_to_idx.at(db.physical_id);
                CHECK(db.k_f32.size() == kElems && db.v_f32.size() == kElems);
                float max_err = 0.0f;
                for (size_t j = 0; j < kElems; ++j) {
                    max_err = std::max(max_err, std::fabs(db.k_f32[j] - k_written[oi][j]));
                    max_err = std::max(max_err, std::fabs(db.v_f32[j] - v_written[oi][j]));
                }
                CHECK(max_err < 0.25f);
            }

            // Close and reopen persistent store (had_manifest == true).
            store.close();

            phollama::NvmeKvStore reopened(dcfg);
            CHECK(reopened.open(&err));
            CHECK(reopened.is_direct_io_active() == reopened.stats().direct_io_active);
#if defined(__APPLE__)
            CHECK(reopened.is_direct_io_active());
#endif
            std::vector<phollama::VkvRawBlock> raw_after;
            CHECK(reopened.read_blocks_raw(pick, raw_after));
            CHECK(raw_after.size() == raw_out.size());
            for (size_t i = 0; i < raw_out.size(); ++i) {
                CHECK(raw_after[i].physical_id == raw_out[i].physical_id);
                CHECK(raw_after[i].k_bytes == raw_out[i].k_bytes);
                CHECK(raw_after[i].v_bytes == raw_out[i].v_bytes);
            }

            // Verify clear_all() truncates .kvblk and .kvidx back to 4 KiB.
            reopened.clear_all();
            CHECK(reopened.stats().active_bytes == 0u);
            CHECK(reopened.stats().disk_bytes == 8192u);
            CHECK(fs::file_size(reopened.blk_path()) == 4096u);
            CHECK(fs::file_size(reopened.idx_path()) == 4096u);
            reopened.close();
        }

        // Non-ASCII / Unicode directory path check (UTF-8 "vkv_日本語_dir").
        {
            const std::string uni_dir = tmp_dir + "/vkv_\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e_dir";
            phollama::VkvStoreConfig ucfg = dcfg;
            ucfg.dir = uni_dir;
            ucfg.persistent = false;
            phollama::NvmeKvStore ustore(ucfg);
            std::string uerr;
            CHECK(ustore.open(&uerr));
            std::vector<float> uk(kElems, 0.2f), uv(kElems, -0.2f), ui(64u, 0.1f);
            uint64_t upid = 0;
            CHECK(ustore.append_block_f32(0u, 0u, 0, 4u, uk.data(), uv.data(), ui.data(), nullptr, &upid));
            std::vector<phollama::VkvDecodedBlock> uout;
            CHECK(ustore.read_blocks_f32({upid}, uout));
            CHECK(uout.size() == 1u);
            const std::string ubp = ustore.blk_path();
            ustore.close();
            CHECK(!fs::exists(ubp));
        }
    }

    // 12. [VkvAsyncPrefetchModelCheck] Bounded exhaustive BFS model check of
    //     VkvPrefetchWorker state machine, monotonic epoch, drain/quiescence,
    //     tracker/GPU bijection, deadlock-freedom, and concurrent append safety.
    {
        constexpr uint8_t kStIdle = 0, kStPrefetching = 1, kStStaged = 2, kStCommitted = 3, kStCancelled = 4;
        constexpr uint8_t kMaxEpoch = 4;
        struct AsyncState {
            uint8_t st = kStIdle;
            uint8_t epoch = 0;
            uint8_t job_epoch = 0;
            uint8_t job_seq = 0;
            uint8_t active_seq = 0;
            uint8_t active_readers = 0;
            uint8_t tracker_ver = 0;
            uint8_t gpu_slot_ver = 0;
            uint8_t cold_gen = 0;
            bool staged_valid = false;
            bool job_cancelled = false;

            bool operator<(const AsyncState& o) const {
                if (st != o.st) return st < o.st;
                if (epoch != o.epoch) return epoch < o.epoch;
                if (job_epoch != o.job_epoch) return job_epoch < o.job_epoch;
                if (job_seq != o.job_seq) return job_seq < o.job_seq;
                if (active_seq != o.active_seq) return active_seq < o.active_seq;
                if (active_readers != o.active_readers) return active_readers < o.active_readers;
                if (tracker_ver != o.tracker_ver) return tracker_ver < o.tracker_ver;
                if (gpu_slot_ver != o.gpu_slot_ver) return gpu_slot_ver < o.gpu_slot_ver;
                if (cold_gen != o.cold_gen) return cold_gen < o.cold_gen;
                if (staged_valid != o.staged_valid) return staged_valid < o.staged_valid;
                return job_cancelled < o.job_cancelled;
            }
        };

        auto check_inv = [](const AsyncState& s) {
            CHECK(s.tracker_ver == s.gpu_slot_ver);
            if (s.st != kStPrefetching) CHECK(s.active_readers == 0);
            if (s.staged_valid) CHECK(s.st == kStStaged);
            CHECK(s.epoch <= kMaxEpoch);
        };

        std::queue<AsyncState> q;
        std::set<AsyncState> vis;
        bool saw_commit = false;
        bool saw_stale_epoch_discard = false;
        bool saw_seq_mismatch_discard = false;
        bool saw_concurrent_append = false;
        bool saw_drain_cancel = false;

        AsyncState init;
        q.push(init);
        vis.insert(init);

        while (!q.empty()) {
            AsyncState cur = q.front();
            q.pop();
            check_inv(cur);

            auto push = [&](const AsyncState& nxt) {
                CHECK(nxt.epoch >= cur.epoch);
                check_inv(nxt);
                if (vis.size() < 20000 && vis.insert(nxt).second) {
                    q.push(nxt);
                }
            };

            if (cur.st != kStPrefetching) {
                for (uint8_t seq = 0; seq < 2; ++seq) {
                    AsyncState nxt = cur;
                    nxt.st = kStPrefetching;
                    nxt.job_epoch = cur.epoch;
                    nxt.job_seq = seq;
                    nxt.active_readers = 1;
                    nxt.staged_valid = false;
                    nxt.job_cancelled = false;
                    push(nxt);
                }
            }
            if (cur.st == kStPrefetching) {
                AsyncState ok = cur;
                ok.active_readers = 0;
                if (!cur.job_cancelled && cur.job_epoch == cur.epoch) {
                    ok.st = kStStaged;
                    ok.staged_valid = true;
                } else {
                    ok.st = kStCancelled;
                    ok.staged_valid = false;
                    saw_drain_cancel = true;
                }
                push(ok);

                AsyncState fail = cur;
                fail.active_readers = 0;
                fail.st = kStCancelled;
                fail.staged_valid = false;
                push(fail);
            }
            if (cur.st == kStStaged && cur.staged_valid) {
                AsyncState nxt = cur;
                if (cur.job_epoch == cur.epoch && cur.job_seq == cur.active_seq) {
                    nxt.st = kStCommitted;
                    nxt.staged_valid = false;
                    nxt.tracker_ver = (cur.tracker_ver + 1u) % 2u;
                    nxt.gpu_slot_ver = nxt.tracker_ver;
                    saw_commit = true;
                } else {
                    if (cur.job_epoch != cur.epoch) saw_stale_epoch_discard = true;
                    if (cur.job_seq != cur.active_seq) saw_seq_mismatch_discard = true;
                    nxt.st = kStCancelled;
                    nxt.staged_valid = false;
                }
                push(nxt);
            }
            {
                AsyncState nxt = cur;
                nxt.active_seq = 1u - cur.active_seq;
                push(nxt);
            }
            if (cur.epoch < kMaxEpoch) {
                AsyncState nxt = cur;
                nxt.epoch = cur.epoch + 1u;
                nxt.job_cancelled = true;
                if (cur.st == kStPrefetching) {
                    nxt.active_readers = 0;
                    nxt.st = kStCancelled;
                    saw_drain_cancel = true;
                } else if (cur.st == kStStaged) {
                    AsyncState keep_stale = nxt;
                    keep_stale.tracker_ver = (cur.tracker_ver + 1u) % 2u;
                    keep_stale.gpu_slot_ver = keep_stale.tracker_ver;
                    push(keep_stale);

                    nxt.st = kStCancelled;
                    nxt.staged_valid = false;
                }
                CHECK(nxt.active_readers == 0);
                nxt.tracker_ver = (cur.tracker_ver + 1u) % 2u;
                nxt.gpu_slot_ver = nxt.tracker_ver;
                push(nxt);
            }
            if (cur.cold_gen < 1) {
                AsyncState nxt = cur;
                nxt.cold_gen = cur.cold_gen + 1u;
                if (cur.st == kStPrefetching) saw_concurrent_append = true;
                push(nxt);
            }
        }
        CHECK(saw_commit);
        CHECK(saw_stale_epoch_discard);
        CHECK(saw_seq_mismatch_discard);
        CHECK(saw_concurrent_append);
        CHECK(saw_drain_cancel);
    }

    // 13. [VkvAsyncPrefetchParity] Sync vs async bit-exact parity across all 3 quant types.
    {
        for (auto qt : {phollama::VkvQuantType::Hq4_0, phollama::VkvQuantType::Q8_0, phollama::VkvQuantType::AsymQ8K_Q4V}) {
            const std::string pdir = tmp_dir + "/vkv_async_parity_" + phollama::vkv_quant_name(qt);
            fs::create_directories(pdir);
            constexpr uint32_t kPLayers = 4u, kPHeadKv = 2u, kPDim = 64u, kPIdxDim = 128u, kPIdxHeads = 4u;
            constexpr uint32_t kPBlkToks = 4u, kPBlocks = 64u, kPDemand = 8u, kPWs = 16u;

            phollama::VkvStoreConfig pcfg;
            pcfg.dir = pdir;
            pcfg.model_fingerprint = 0xA51C0000ULL ^ static_cast<uint64_t>(qt);
            pcfg.max_bytes = 128ULL << 20;
            pcfg.n_layers = kPLayers;
            pcfg.n_head_kv = kPHeadKv;
            pcfg.head_dim_k = kPDim;
            pcfg.head_dim_v = kPDim;
            pcfg.block_tokens = kPBlkToks;
            pcfg.idx_dim = kPIdxDim;
            pcfg.quant = qt;
            pcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
            pcfg.hadamard_enabled = false;
            pcfg.persistent = false;
            pcfg.check_disk_guard = false;

            phollama::NvmeKvStore store(pcfg);
            CHECK(store.open());
            const size_t kElemsBlk = static_cast<size_t>(kPBlkToks) * kPHeadKv * kPDim;
            for (uint32_t l = 0; l < kPLayers; ++l) {
                for (uint32_t b = 0; b < kPBlocks; ++b) {
                    std::vector<float> kf(kElemsBlk), vf(kElemsBlk), ik(kPIdxDim);
                    for (size_t j = 0; j < kElemsBlk; ++j) {
                        kf[j] = std::sin(static_cast<float>(l * 1000u + b * 19u + j) * 0.031f);
                        vf[j] = std::cos(static_cast<float>(l * 700u + b * 23u + j) * 0.027f);
                    }
                    for (uint32_t d = 0; d < kPIdxDim; ++d) {
                        ik[d] = std::sin(static_cast<float>(l * 31u + b * 13u + d * 7u) * 0.05f);
                    }
                    CHECK(store.append_block_f32(0u, l, static_cast<int32_t>(b * kPBlkToks), kPBlkToks,
                                                 kf.data(), vf.data(), ik.data(), nullptr, nullptr));
                }
            }

            phollama::VkvWorkingSetTracker tr_sync(0.85f, 64u, 4u);
            phollama::VkvWorkingSetTracker tr_async(0.85f, 64u, 4u);
            std::unordered_map<uint32_t, std::vector<uint64_t>> slots_sync, slots_async;
            for (uint32_t l = 0; l < kPLayers; ++l) {
                slots_sync[l].assign(kPWs, UINT64_MAX);
                slots_async[l].assign(kPWs, UINT64_MAX);
            }
            std::mutex snap_mu;
            phollama::VkvPrefetchWorker worker(
                &store,
                [&](uint32_t seq_id, const std::vector<int32_t>& layers, uint32_t max_ws,
                    std::vector<phollama::VkvPrefetchLayerSnapshot>& out) -> bool {
                    std::lock_guard<std::mutex> lk(snap_mu);
                    out.clear();
                    for (int32_t l : layers) {
                        phollama::VkvPrefetchLayerSnapshot sn;
                        sn.layer = l;
                        sn.tracker_state = tr_async.get_slot_state(seq_id, static_cast<uint32_t>(l));
                        sn.slot_phys = slots_async[static_cast<uint32_t>(l)];
                        if (sn.slot_phys.size() < max_ws) sn.slot_phys.resize(max_ws, UINT64_MAX);
                        out.push_back(std::move(sn));
                    }
                    return true;
                });

            const size_t k_blk_b = static_cast<size_t>(kPBlkToks) * phollama::vkv_q8_0_row_bytes(kPHeadKv * kPDim);
            const size_t v_blk_b = k_blk_b;
            for (int step = 0; step < 2; ++step) {
                std::vector<float> q_all(kPLayers * kPIdxHeads * kPIdxDim);
                for (size_t i = 0; i < q_all.size(); ++i) q_all[i] = std::cos(static_cast<float>(i + 17u) * 0.043f);
                phollama::VkvPrefetchJob job;
                job.seq_id = 0u;
                job.layers = {0, 1, 2, 3};
                job.q_idx_all = q_all;
                job.n_idx_heads = kPIdxHeads;
                job.idx_dim = kPIdxDim;
                job.demand_blocks = kPDemand;
                job.max_ws_blocks = kPWs;
                job.k_block_bytes = k_blk_b;
                job.v_block_bytes = v_blk_b;
                job.gpu_type_k = phollama::VkvGpuKvFormat::Q8_0;
                job.gpu_type_v = phollama::VkvGpuKvFormat::Q8_0;
                job.n_head_kv = kPHeadKv;
                job.head_dim_k = kPDim;
                job.head_dim_v = kPDim;
                job.block_tokens = kPBlkToks;
                job.tracker_cfg = tr_async.config();

                CHECK(worker.submit(std::move(job)));
                phollama::VkvPrefetchStagedBatch batch;
                CHECK(worker.wait_and_take_staged(0u, batch));
                CHECK(batch.valid && batch.ok && batch.layers.size() == kPLayers);
                for (size_t li = 0; li < kPLayers; ++li) {
                    const uint32_t l = static_cast<uint32_t>(li);
                    const auto& ls = batch.layers[li];
                    std::vector<uint64_t> top_pids;
                    std::vector<float> top_sc;
                    CHECK(store.score_qsa_index(0u, l, q_all.data() + li * kPIdxHeads * kPIdxDim,
                                                kPIdxHeads, 1u, 0u, kPDemand, top_pids, top_sc));
                    auto dec = tr_sync.plan_refresh(0u, l, top_pids, kPWs);
                    const bool sync_hit = (dec.action == phollama::VkvRefreshAction::ReuseCached);
                    CHECK(ls.is_hit == sync_hit);
                    if (!sync_hit) {
                        std::unordered_set<uint64_t> ev_set(dec.evict_ids.begin(), dec.evict_ids.end());
                        std::vector<uint32_t> free_sl;
                        for (uint32_t sl = 0; sl < kPWs && free_sl.size() < dec.delta_fetch_ids.size(); ++sl) {
                            if (slots_sync[l][sl] == UINT64_MAX || ev_set.count(slots_sync[l][sl]) != 0u) {
                                free_sl.push_back(sl);
                            }
                        }
                        std::vector<phollama::VkvRawBlock> raw;
                        std::vector<float> pooled;
                        CHECK(store.read_blocks_raw(dec.delta_fetch_ids, raw));
                        CHECK(store.read_qsa_pooled_keys(dec.delta_fetch_ids, pooled));
                        CHECK(ls.n_delta == raw.size() && ls.delta_slot_indices == free_sl);
                        for (size_t d = 0; d < raw.size(); ++d) {
                            slots_sync[l][free_sl[d]] = raw[d].physical_id;
                            std::vector<uint8_t> exp_k(k_blk_b), exp_v(v_blk_b);
                            if (qt == phollama::VkvQuantType::Hq4_0) {
                                phollama::vkv_repack_q4_0_to_q8_0(raw[d].k_bytes.data(), kElemsBlk, exp_k.data());
                            } else {
                                std::memcpy(exp_k.data(), raw[d].k_bytes.data(), k_blk_b);
                            }
                            if (qt != phollama::VkvQuantType::Q8_0) {
                                phollama::vkv_repack_q4_0_to_q8_0(raw[d].v_bytes.data(), kElemsBlk, exp_v.data());
                            } else {
                                std::memcpy(exp_v.data(), raw[d].v_bytes.data(), v_blk_b);
                            }
                            CHECK(std::memcmp(batch.flat_kv_buf.data() + ls.k_buf_offset + d * k_blk_b,
                                              exp_k.data(), k_blk_b) == 0);
                            CHECK(std::memcmp(batch.flat_kv_buf.data() + ls.v_buf_offset + d * v_blk_b,
                                              exp_v.data(), v_blk_b) == 0);
                            CHECK(std::memcmp(ls.pooled_slot_bufs.data() + d * kPIdxDim,
                                              pooled.data() + d * kPIdxDim,
                                              kPIdxDim * sizeof(float)) == 0);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(snap_mu);
                        tr_async.commit_slot_state(0u, l, ls.next_tracker_state, ls.is_hit);
                        slots_async[l] = ls.next_slot_phys;
                    }
                    CHECK(slots_async[l] == slots_sync[l]);
                }
                worker.recycle_buffer(std::move(batch.flat_kv_buf));
            }
            worker.shutdown();
            store.close();
        }
    }

    // 14. [VkvAsyncPrefetchLifecycleRaces] Mid-flight seq_rm / fork / clear / mismatch interruptions.
    {
        const std::string rdir = tmp_dir + "/vkv_async_races";
        fs::create_directories(rdir);
        constexpr uint32_t kRLayers = 4u, kRIdxDim = 128u, kRIdxHeads = 4u;
        phollama::VkvStoreConfig rcfg;
        rcfg.dir = rdir;
        rcfg.model_fingerprint = 0xBADC0DE1ULL;
        rcfg.max_bytes = 128ULL << 20;
        rcfg.n_layers = kRLayers;
        rcfg.n_head_kv = 2u;
        rcfg.head_dim_k = 64u;
        rcfg.head_dim_v = 64u;
        rcfg.block_tokens = 4u;
        rcfg.idx_dim = kRIdxDim;
        rcfg.quant = phollama::VkvQuantType::Hq4_0;
        rcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        rcfg.hadamard_enabled = false;
        rcfg.persistent = false;
        rcfg.check_disk_guard = false;

        phollama::NvmeKvStore store(rcfg);
        CHECK(store.open());
        std::vector<float> zk(4u * 2u * 64u, 0.25f), zv(4u * 2u * 64u, -0.25f), zi(kRIdxDim, 0.1f);
        auto populate = [&]() {
            for (uint32_t l = 0; l < kRLayers; ++l) {
                for (uint32_t b = 0; b < 64u; ++b) {
                    zi[b % kRIdxDim] = 0.5f;
                    CHECK(store.append_block_f32(0u, l, static_cast<int32_t>(b * 4u), 4u,
                                                 zk.data(), zv.data(), zi.data(), nullptr, nullptr));
                    zi[b % kRIdxDim] = 0.1f;
                }
            }
        };
        populate();

        phollama::VkvWorkingSetTracker tracker(0.85f, 64u, 4u);
        std::mutex mu;
        phollama::VkvPrefetchWorker worker(
            &store,
            [&](uint32_t seq_id, const std::vector<int32_t>& layers, uint32_t max_ws,
                std::vector<phollama::VkvPrefetchLayerSnapshot>& out) -> bool {
                std::lock_guard<std::mutex> lk(mu);
                out.clear();
                for (int32_t l : layers) {
                    phollama::VkvPrefetchLayerSnapshot sn;
                    sn.layer = l;
                    sn.tracker_state = tracker.get_slot_state(seq_id, static_cast<uint32_t>(l));
                    sn.slot_phys.assign(max_ws, UINT64_MAX);
                    out.push_back(std::move(sn));
                }
                return true;
            });

        const size_t k_blk_b = 4u * phollama::vkv_q8_0_row_bytes(2u * 64u);
        auto make_job = [&]() {
            phollama::VkvPrefetchJob job;
            job.seq_id = 0u;
            job.layers = {0, 1, 2, 3};
            job.q_idx_all.assign(kRLayers * kRIdxHeads * kRIdxDim, 0.25f);
            job.n_idx_heads = kRIdxHeads;
            job.idx_dim = kRIdxDim;
            job.demand_blocks = 8u;
            job.max_ws_blocks = 16u;
            job.k_block_bytes = k_blk_b;
            job.v_block_bytes = k_blk_b;
            job.gpu_type_k = phollama::VkvGpuKvFormat::Q8_0;
            job.gpu_type_v = phollama::VkvGpuKvFormat::Q8_0;
            job.n_head_kv = 2u;
            job.head_dim_k = 64u;
            job.head_dim_v = 64u;
            job.block_tokens = 4u;
            job.tracker_cfg = tracker.config();
            return job;
        };

        for (int iter = 0; iter < 60; ++iter) {
            CHECK(worker.submit(make_job()));
            const int mode = iter % 5;
            if (mode == 0) {
                worker.cancel_and_drain(true);
                store.truncate_sequence(0u, 127);
                populate();
            } else if (mode == 1) {
                worker.cancel_and_drain(true);
                CHECK(store.fork_sequence(0u, 1u));
                store.drop_sequence(1u);
            } else if (mode == 2) {
                worker.cancel_and_drain(true);
                store.clear_all();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    tracker.reset_all();
                }
                populate();
            } else if (mode == 3) {
                phollama::VkvPrefetchStagedBatch out;
                CHECK(!worker.wait_and_take_staged(99u, out));
                CHECK(!out.valid);
            } else {
                phollama::VkvPrefetchStagedBatch out;
                CHECK(worker.wait_and_take_staged(0u, out));
                CHECK(out.valid && out.ok);
                worker.recycle_buffer(std::move(out.flat_kv_buf));
            }
        }
        const auto pst = worker.stats();
        CHECK(pst.cancelled + pst.stale_discarded > 0u);
        CHECK(pst.committed > 0u);
        worker.shutdown();
        store.close();
    }

    // 15. [VkvAsyncPrefetchConcurrentAppend] Concurrent append_block_f32 during active prefetch.
    {
        const std::string cdir = tmp_dir + "/vkv_async_concurrent_append";
        fs::create_directories(cdir);
        constexpr uint32_t kCLayers = 4u, kCIdxDim = 128u, kCIdxHeads = 4u;
        constexpr uint32_t kCInitBlks = 512u, kCAppendBlks = 200u;

        phollama::VkvStoreConfig ccfg;
        ccfg.dir = cdir;
        ccfg.model_fingerprint = 0xC0CC0002ULL;
        ccfg.max_bytes = 256ULL << 20;
        ccfg.n_layers = kCLayers;
        ccfg.n_head_kv = 2u;
        ccfg.head_dim_k = 64u;
        ccfg.head_dim_v = 64u;
        ccfg.block_tokens = 4u;
        ccfg.idx_dim = kCIdxDim;
        ccfg.quant = phollama::VkvQuantType::Hq4_0;
        ccfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        ccfg.hadamard_enabled = false;
        ccfg.persistent = false;
        ccfg.check_disk_guard = false;

        phollama::NvmeKvStore store(ccfg);
        CHECK(store.open());
        const size_t kElemsBlk = 4u * 2u * 64u;
        auto make_kv = [&](uint32_t l, uint32_t b, std::vector<float>& kf, std::vector<float>& vf, std::vector<float>& ik) {
            kf.resize(kElemsBlk);
            vf.resize(kElemsBlk);
            ik.resize(kCIdxDim);
            for (size_t j = 0; j < kElemsBlk; ++j) {
                kf[j] = static_cast<float>((b % 17u) + l) * 0.05f;
                vf[j] = -static_cast<float>((b % 13u) + l) * 0.04f;
            }
            for (uint32_t d = 0; d < kCIdxDim; ++d) {
                ik[d] = std::sin(static_cast<float>(b * 7u + d + l * 11u) * 0.07f);
            }
        };
        std::vector<float> kf, vf, ik;
        for (uint32_t l = 0; l < kCLayers; ++l) {
            for (uint32_t b = 0; b < kCInitBlks; ++b) {
                make_kv(l, b, kf, vf, ik);
                CHECK(store.append_block_f32(0u, l, static_cast<int32_t>(b * 4u), 4u,
                                             kf.data(), vf.data(), ik.data(), nullptr, nullptr));
            }
        }
        phollama::VkvWorkingSetTracker tracker(1.0f, 64u, 4u);
        std::mutex mu;
        phollama::VkvPrefetchWorker worker(
            &store,
            [&](uint32_t seq_id, const std::vector<int32_t>& layers, uint32_t max_ws,
                std::vector<phollama::VkvPrefetchLayerSnapshot>& out) -> bool {
                std::lock_guard<std::mutex> lk(mu);
                out.clear();
                for (int32_t l : layers) {
                    phollama::VkvPrefetchLayerSnapshot sn;
                    sn.layer = l;
                    sn.tracker_state = tracker.get_slot_state(seq_id, static_cast<uint32_t>(l));
                    sn.slot_phys.assign(max_ws, UINT64_MAX);
                    out.push_back(std::move(sn));
                }
                return true;
            });
        const size_t k_blk_b = 4u * phollama::vkv_q8_0_row_bytes(2u * 64u);
        uint32_t next_b = kCInitBlks;
        std::vector<uint64_t> appended_pids;
        for (int round = 0; round < 20; ++round) {
            phollama::VkvPrefetchJob job;
            job.seq_id = 0u;
            job.layers = {0, 1, 2, 3};
            job.q_idx_all.resize(kCLayers * kCIdxHeads * kCIdxDim);
            for (size_t i = 0; i < job.q_idx_all.size(); ++i) {
                job.q_idx_all[i] = std::cos(static_cast<float>(round * 131u + i) * 0.05f);
            }
            job.n_idx_heads = kCIdxHeads;
            job.idx_dim = kCIdxDim;
            job.demand_blocks = 16u;
            job.max_ws_blocks = 64u;
            job.k_block_bytes = k_blk_b;
            job.v_block_bytes = k_blk_b;
            job.gpu_type_k = phollama::VkvGpuKvFormat::Q8_0;
            job.gpu_type_v = phollama::VkvGpuKvFormat::Q8_0;
            job.n_head_kv = 2u;
            job.head_dim_k = 64u;
            job.head_dim_v = 64u;
            job.block_tokens = 4u;
            job.tracker_cfg = tracker.config();
            CHECK(worker.submit(std::move(job)));
            for (uint32_t a = 0; a < kCAppendBlks / 20u; ++a) {
                make_kv(0u, next_b, kf, vf, ik);
                uint64_t pid = 0;
                CHECK(store.append_block_f32(0u, 0u, static_cast<int32_t>(next_b * 4u), 4u,
                                             kf.data(), vf.data(), ik.data(), nullptr, &pid));
                appended_pids.push_back(pid);
                ++next_b;
            }
            phollama::VkvPrefetchStagedBatch batch;
            CHECK(worker.wait_and_take_staged(0u, batch));
            CHECK(batch.valid && batch.ok && batch.layers.size() == kCLayers);
            worker.recycle_buffer(std::move(batch.flat_kv_buf));
        }
        std::vector<phollama::VkvDecodedBlock> verify;
        CHECK(store.read_blocks_f32(appended_pids, verify));
        CHECK(verify.size() == appended_pids.size());
        CHECK(store.sequence_block_count(0u, 0u) == kCInitBlks + kCAppendBlks);
        worker.shutdown();
        store.close();
    }

    // 16. [VkvMultiLayerScoringParity] Multi-layer vs single-layer scoring parity
    {
        const std::string mdir = tmp_dir + "/vkv_ml_parity";
        fs::create_directories(mdir);
        constexpr uint32_t kMLayers = 6u;
        constexpr uint32_t kMIdxDim = 128u;
        constexpr uint32_t kMIdxHeads = 4u;
        phollama::VkvStoreConfig mcfg;
        mcfg.dir = mdir;
        mcfg.model_fingerprint = 0x101A7E21ULL;
        mcfg.max_bytes = 128ULL << 20;
        mcfg.n_layers = kMLayers;
        mcfg.n_head_kv = 2u;
        mcfg.head_dim_k = 64u;
        mcfg.head_dim_v = 64u;
        mcfg.block_tokens = 4u;
        mcfg.idx_dim = kMIdxDim;
        mcfg.quant = phollama::VkvQuantType::Hq4_0;
        mcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        mcfg.hadamard_enabled = false;
        mcfg.persistent = false;
        mcfg.check_disk_guard = false;
        phollama::NvmeKvStore store(mcfg);
        CHECK(store.open());
        std::vector<float> zk(4u * 2u * 64u, 0.1f), zv(4u * 2u * 64u, -0.1f), ik(kMIdxDim, 0.0f);
        std::vector<int32_t> layers(kMLayers);
        for (uint32_t l = 0; l < kMLayers; ++l) {
            layers[l] = static_cast<int32_t>(l);
            for (uint32_t b = 0; b < 64u; ++b) {
                for (uint32_t d = 0; d < kMIdxDim; ++d) ik[d] = std::sin(static_cast<float>((b / 4u + 1u) * (d + 1u) + l));
                CHECK(store.append_block_f32(0u, l, static_cast<int32_t>(b * 4u), 4u,
                                             zk.data(), zv.data(), ik.data(), nullptr, nullptr));
            }
        }
        std::vector<float> q_all(kMLayers * kMIdxHeads * kMIdxDim, 0.0f);
        for (size_t i = 0; i < q_all.size(); ++i) q_all[i] = std::cos(static_cast<float>(i) * 0.13f);
        std::vector<std::vector<uint64_t>> ml_pids;
        std::vector<std::vector<float>> ml_scores;
        CHECK(store.score_qsa_index_multi_layer(
            0u, layers.data(), layers.size(), q_all.data(), kMIdxHeads, 16u, ml_pids, ml_scores));
        for (uint32_t l = 0; l < kMLayers; ++l) {
            std::vector<uint64_t> ref_pids;
            std::vector<float> ref_scores;
            CHECK(store.score_qsa_index(
                0u, l, q_all.data() + static_cast<size_t>(l) * kMIdxHeads * kMIdxDim,
                kMIdxHeads, 1u, 0u, 16u, ref_pids, ref_scores));
            CHECK(ml_pids[l] == ref_pids);
            CHECK(ml_scores[l] == ref_scores);
        }
        store.close();
    }

    std::cout << "  [NvmeVkv] PASS\n";
}
