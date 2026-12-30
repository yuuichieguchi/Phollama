#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace phollama {

// Zero-dependency C++17 production scheduler for NVMe-VKV multi-sequence decode phasing.
// Shared directly between llama_memory_hybrid_idx (llama.cpp) and unit/model-check tests.
//
// Invariants:
//   - Only active 1-token paged sequences inside the current ubatch influence load[].
//     Idle slots outside the current ubatch never pollute phase assignment.
//   - Two-pass begin_step():
//       Pass 1 advances already-initialized sequences in the current ubatch so their
//         exact post-decrement commit residues are known.
//       Pass 2 assigns uninitialized 1-token paged sequences to the smallest offset
//         p in [0, interval - 1] minimizing load[(step_counter + interval + p) % interval],
//         updating load[] immediately so simultaneous entrants spread across distinct phases.
//   - should_submit_prefetch() requires:
//       * warmup (not just_committed): steps_until_commit == interval - 1
//         => commit_step - submit_step == interval - 1 (>= 2 full GPU overlap steps for interval == 4)
//       * steady state (just_committed): steps_until_commit == interval
//         => commit_step - submit_step == interval (>= 3 full GPU overlap steps for interval == 4)
//   - For a single paged sequence (n_paged_in_ub <= 1), offset p == 0 is always chosen,
//     giving exact step-for-step parity with v0.19.5 (batch=1).
template <size_t MaxSeq = 256>
class VkvDecodeScheduler {
public:
    enum class StepKind : uint8_t {
        FusedNoPaging = 0,
        SyncRefresh = 1,
        FusedReuse = 2,
        FusedAsyncCommit = 3,
    };

    enum class SeqAction : uint8_t {
        None = 0,
        CancelAndSync = 1,
        InitialSync = 2,
        FusedReuse = 3,
        CommitOrSyncFallback = 4,
    };

    struct UbSeqEntry {
        int32_t seq_id = 0;
        std::vector<uint32_t> tok_indices;
        SeqAction action = SeqAction::None;
        bool needs_sync = false;
    };

    struct SeqState {
        uint64_t cold_blocks = 0;
        uint32_t ws_active_blocks = 0;
        uint32_t steps_until_commit = 0;
        bool initialized = false;
        bool prefetch_in_flight = false;
        bool was_sync = false;
        bool just_committed = false;
    };

    explicit VkvDecodeScheduler(uint32_t refresh_interval = 4u)
        : interval_(refresh_interval > 0u ? refresh_interval : 4u) {}

    void set_refresh_interval(uint32_t refresh_interval) {
        interval_ = refresh_interval > 0u ? refresh_interval : 4u;
    }

    uint32_t refresh_interval() const { return interval_; }
    uint64_t step_counter() const { return step_counter_; }
    bool is_decode_batch() const { return ub_is_decode_batch_; }
    StepKind cur_step() const { return cur_step_; }

    const std::vector<UbSeqEntry>& ub_seqs() const { return ub_seqs_; }
    std::vector<UbSeqEntry>& mutable_ub_seqs() { return ub_seqs_; }

    bool valid_seq(int32_t s) const {
        return s >= 0 && static_cast<size_t>(s) < MaxSeq;
    }

    uint64_t cold_blocks(int32_t s) const {
        return valid_seq(s) ? seqs_[static_cast<size_t>(s)].cold_blocks : 0u;
    }

    void set_cold_blocks(int32_t s, uint64_t v) {
        if (valid_seq(s)) seqs_[static_cast<size_t>(s)].cold_blocks = v;
    }

    void inc_cold_blocks(int32_t s) {
        if (valid_seq(s)) ++seqs_[static_cast<size_t>(s)].cold_blocks;
    }

    uint32_t ws_active_blocks(int32_t s) const {
        return valid_seq(s) ? seqs_[static_cast<size_t>(s)].ws_active_blocks : 0u;
    }

    void set_ws_active_blocks(int32_t s, uint32_t v) {
        if (valid_seq(s)) seqs_[static_cast<size_t>(s)].ws_active_blocks = v;
    }

    void inc_ws_active_blocks(int32_t s) {
        if (valid_seq(s)) ++seqs_[static_cast<size_t>(s)].ws_active_blocks;
    }

    uint32_t steps_until_commit(int32_t s) const {
        return valid_seq(s) ? seqs_[static_cast<size_t>(s)].steps_until_commit : 0u;
    }

    bool is_initialized(int32_t s) const {
        return valid_seq(s) && seqs_[static_cast<size_t>(s)].initialized;
    }

    bool prefetch_in_flight(int32_t s) const {
        return valid_seq(s) && seqs_[static_cast<size_t>(s)].prefetch_in_flight;
    }

    void set_prefetch_in_flight(int32_t s, bool in_flight) {
        if (valid_seq(s)) {
            seqs_[static_cast<size_t>(s)].prefetch_in_flight = in_flight;
        }
    }

    void clear_in_flight(int32_t seq_id) {
        if (seq_id < 0) {
            for (auto& st : seqs_) {
                st.prefetch_in_flight = false;
            }
        } else if (valid_seq(seq_id)) {
            seqs_[static_cast<size_t>(seq_id)].prefetch_in_flight = false;
        }
    }

    bool was_sync(int32_t s) const {
        return valid_seq(s) && seqs_[static_cast<size_t>(s)].was_sync;
    }

    bool just_committed(int32_t s) const {
        return valid_seq(s) && seqs_[static_cast<size_t>(s)].just_committed;
    }

    uint64_t total_cold_blocks() const {
        uint64_t total = 0;
        for (const auto& st : seqs_) total += st.cold_blocks;
        return total;
    }

    bool has_cold_blocks() const {
        for (const auto& st : seqs_) {
            if (st.cold_blocks > 0u) return true;
        }
        return false;
    }

    void reset_phase(int32_t s) {
        if (!valid_seq(s)) return;
        auto& st = seqs_[static_cast<size_t>(s)];
        st.steps_until_commit = 0u;
        st.initialized = false;
        st.was_sync = false;
        st.just_committed = false;
    }

    void reset_all_phases() {
        for (size_t s = 0; s < MaxSeq; ++s) {
            reset_phase(static_cast<int32_t>(s));
        }
    }

    void on_clear() {
        for (auto& st : seqs_) {
            st = SeqState{};
        }
        step_counter_ = 0u;
        ub_seqs_.clear();
        ub_is_decode_batch_ = false;
        cur_step_ = StepKind::FusedNoPaging;
    }

    void on_seq_rm(int32_t seq_id, int64_t p0, int64_t p1) {
        if (seq_id < 0) {
            reset_all_phases();
            clear_in_flight(-1);
            if (p0 <= 0 && p1 < 0) {
                for (auto& st : seqs_) {
                    st.cold_blocks = 0u;
                    st.ws_active_blocks = 0u;
                }
            }
        } else if (valid_seq(seq_id)) {
            auto& st = seqs_[static_cast<size_t>(seq_id)];
            st.prefetch_in_flight = false;
            reset_phase(seq_id);
            if (p0 <= 0 && p1 < 0) {
                st.cold_blocks = 0u;
                st.ws_active_blocks = 0u;
            }
        }
    }

    void on_seq_cp(int32_t src, int32_t dst) {
        if (!valid_seq(src) || !valid_seq(dst)) return;
        const auto& src_st = seqs_[static_cast<size_t>(src)];
        auto& dst_st = seqs_[static_cast<size_t>(dst)];
        dst_st.cold_blocks = src_st.cold_blocks;
        dst_st.ws_active_blocks = src_st.ws_active_blocks;
        dst_st.prefetch_in_flight = false;
        reset_phase(dst);
    }

    void on_seq_keep(int32_t keep_seq_id) {
        for (size_t s = 0; s < MaxSeq; ++s) {
            if (static_cast<int32_t>(s) != keep_seq_id) {
                seqs_[s] = SeqState{};
            } else {
                seqs_[s].prefetch_in_flight = false;
                reset_phase(static_cast<int32_t>(s));
            }
        }
    }

    void on_seq_pos_edit(int32_t seq_id) {
        if (seq_id < 0) {
            reset_all_phases();
            clear_in_flight(-1);
        } else if (valid_seq(seq_id)) {
            seqs_[static_cast<size_t>(seq_id)].prefetch_in_flight = false;
            reset_phase(seq_id);
        }
    }

    void on_state_drop(int32_t seq_id) {
        if (seq_id < 0) {
            on_clear();
        } else if (valid_seq(seq_id)) {
            seqs_[static_cast<size_t>(seq_id)] = SeqState{};
        }
    }

    void on_state_restored(int32_t seq_id) {
        if (seq_id < 0) {
            reset_all_phases();
            clear_in_flight(-1);
        } else if (valid_seq(seq_id)) {
            seqs_[static_cast<size_t>(seq_id)].prefetch_in_flight = false;
            reset_phase(seq_id);
        }
    }

    void export_counts(std::array<uint64_t, MaxSeq>& cold_out,
                       std::array<uint32_t, MaxSeq>& ws_out) const {
        for (size_t s = 0; s < MaxSeq; ++s) {
            cold_out[s] = seqs_[s].cold_blocks;
            ws_out[s] = seqs_[s].ws_active_blocks;
        }
    }

    void import_counts(const std::array<uint64_t, MaxSeq>& cold_in,
                       const std::array<uint32_t, MaxSeq>& ws_in) {
        for (size_t s = 0; s < MaxSeq; ++s) {
            seqs_[s].cold_blocks = cold_in[s];
            seqs_[s].ws_active_blocks = ws_in[s];
        }
    }

    // Two-pass planning over the active ubatch sequences.
    // Callbacks:
    //   commit_fn(seq_id) -> bool: attempts committing an in-flight async prefetch when due.
    //   drain_fn(seq_id)  -> void: cancels and drains an in-flight async prefetch on sync/reset.
    template <typename CommitFn, typename DrainFn>
    StepKind begin_step(std::vector<UbSeqEntry> entries,
                        bool has_cbs,
                        uint32_t ws_blocks,
                        bool is_decode_batch,
                        CommitFn&& commit_fn,
                        DrainFn&& drain_fn) {
        ub_seqs_ = std::move(entries);
        ub_is_decode_batch_ = is_decode_batch;
        if (ub_is_decode_batch_) {
            ++step_counter_;
        }

        uint32_t n_paged_in_ub = 0u;
        for (const auto& e : ub_seqs_) {
            if (!valid_seq(e.seq_id)) continue;
            if (has_cbs && seqs_[static_cast<size_t>(e.seq_id)].cold_blocks > static_cast<uint64_t>(ws_blocks)) {
                ++n_paged_in_ub;
            }
        }

        bool any_sync = false;
        bool any_committed = false;

        // Pass 1: advance already-initialized sequences (and handle non-paged / multi-token sequences).
        std::vector<size_t> new_entrants;
        new_entrants.reserve(ub_seqs_.size());
        for (size_t idx = 0; idx < ub_seqs_.size(); ++idx) {
            auto& e = ub_seqs_[idx];
            if (!valid_seq(e.seq_id)) {
                e.action = SeqAction::None;
                e.needs_sync = false;
                continue;
            }
            auto& st = seqs_[static_cast<size_t>(e.seq_id)];
            const bool needs_paging = has_cbs && (st.cold_blocks > static_cast<uint64_t>(ws_blocks));
            if (!needs_paging) {
                reset_phase(e.seq_id);
                e.action = SeqAction::None;
                e.needs_sync = false;
                continue;
            }
            if (e.tok_indices.size() > 1u) {
                if (st.prefetch_in_flight) {
                    drain_fn(e.seq_id);
                    st.prefetch_in_flight = false;
                }
                st.steps_until_commit = 0u;
                st.initialized = false;
                st.was_sync = true;
                st.just_committed = false;
                e.action = SeqAction::CancelAndSync;
                e.needs_sync = true;
                any_sync = true;
                continue;
            }
            if (!st.initialized) {
                new_entrants.push_back(idx);
                continue;
            }
            // Already-initialized 1-token paged decode sequence.
            if (st.steps_until_commit > 0u) {
                --st.steps_until_commit;
            }
            if (st.steps_until_commit == 0u) {
                if (st.prefetch_in_flight && commit_fn(e.seq_id)) {
                    st.prefetch_in_flight = false;
                    st.steps_until_commit = interval_;
                    st.was_sync = false;
                    st.just_committed = true;
                    e.action = SeqAction::CommitOrSyncFallback;
                    e.needs_sync = false;
                    any_committed = true;
                } else {
                    if (st.prefetch_in_flight) {
                        drain_fn(e.seq_id);
                        st.prefetch_in_flight = false;
                    }
                    st.steps_until_commit = interval_;
                    st.was_sync = true;
                    st.just_committed = false;
                    e.action = SeqAction::CommitOrSyncFallback;
                    e.needs_sync = true;
                    any_sync = true;
                }
            } else {
                st.was_sync = false;
                st.just_committed = false;
                e.action = SeqAction::FusedReuse;
                e.needs_sync = false;
            }
        }

        // Pass 2: assign uninitialized 1-token paged sequences using ONLY active initialized
        // paged sequences in the current ubatch (their exact post-Pass-1 future commit residues).
        if (!new_entrants.empty()) {
            std::vector<uint32_t> load(interval_, 0u);
            for (const auto& e : ub_seqs_) {
                if (!valid_seq(e.seq_id) || e.tok_indices.size() != 1u) continue;
                const auto& st = seqs_[static_cast<size_t>(e.seq_id)];
                if (!st.initialized) continue;
                if (!has_cbs || st.cold_blocks <= static_cast<uint64_t>(ws_blocks)) continue;
                const uint32_t r = static_cast<uint32_t>((step_counter_ + st.steps_until_commit) % interval_);
                ++load[r];
            }
            for (size_t idx : new_entrants) {
                auto& e = ub_seqs_[idx];
                auto& st = seqs_[static_cast<size_t>(e.seq_id)];
                if (st.prefetch_in_flight) {
                    drain_fn(e.seq_id);
                    st.prefetch_in_flight = false;
                }
                uint32_t chosen_p = 0u;
                if (n_paged_in_ub > 1u && interval_ > 1u) {
                    uint32_t best_load = UINT32_MAX;
                    for (uint32_t p = 0u; p < interval_; ++p) {
                        const uint32_t cand_steps = interval_ + p;
                        const uint32_t r = static_cast<uint32_t>((step_counter_ + cand_steps) % interval_);
                        if (load[r] < best_load) {
                            best_load = load[r];
                            chosen_p = p;
                        }
                    }
                }
                const uint32_t assigned_steps = interval_ + chosen_p;
                const uint32_t chosen_r = static_cast<uint32_t>((step_counter_ + assigned_steps) % interval_);
                ++load[chosen_r];
                st.initialized = true;
                st.steps_until_commit = assigned_steps;
                st.was_sync = true;
                st.just_committed = false;
                e.action = SeqAction::InitialSync;
                e.needs_sync = true;
                any_sync = true;
            }
        }

        if (any_sync) {
            cur_step_ = StepKind::SyncRefresh;
        } else if (any_committed) {
            cur_step_ = StepKind::FusedAsyncCommit;
        } else if (n_paged_in_ub > 0u) {
            cur_step_ = StepKind::FusedReuse;
        } else {
            cur_step_ = StepKind::FusedNoPaging;
        }
        return cur_step_;
    }

    // Determines whether sequence `s` should launch its async prefetch after the current graph compute.
    // Guarantees:
    //   - warmup submit happens at steps_until_commit == interval - 1 (commit - submit == interval - 1)
    //   - steady-state submit happens right after commit at steps_until_commit == interval (commit - submit == interval)
    bool should_submit_prefetch(int32_t s, bool has_cbs, uint32_t ws_blocks) const {
        if (!ub_is_decode_batch_ || !valid_seq(s) || !has_cbs) return false;
        const auto& st = seqs_[static_cast<size_t>(s)];
        if (st.cold_blocks <= static_cast<uint64_t>(ws_blocks)) return false;
        if (!st.initialized || st.was_sync || st.prefetch_in_flight) return false;
        if (st.just_committed) {
            return st.steps_until_commit == interval_;
        }
        const uint32_t target = (interval_ > 1u) ? (interval_ - 1u) : 1u;
        return st.steps_until_commit == target;
    }

private:
    uint32_t interval_ = 4u;
    uint64_t step_counter_ = 0u;
    bool ub_is_decode_batch_ = false;
    StepKind cur_step_ = StepKind::FusedNoPaging;
    std::array<SeqState, MaxSeq> seqs_{};
    std::vector<UbSeqEntry> ub_seqs_;
};

} // namespace phollama
