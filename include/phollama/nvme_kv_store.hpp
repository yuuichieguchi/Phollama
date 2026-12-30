#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace phollama {

constexpr size_t kVkvDirectIoAlign = 4096u;

// Move-only RAII 4 KiB-aligned byte buffer for Direct-I/O (.kvblk) transfers.
// Whenever size_ > 0, data_ is aligned to kVkvDirectIoAlign, cap_ is a multiple
// of kVkvDirectIoAlign, and cap_ >= size_.
class VkvAlignedBuffer {
public:
    VkvAlignedBuffer() = default;
    ~VkvAlignedBuffer() { release(); }

    VkvAlignedBuffer(const VkvAlignedBuffer&) = delete;
    VkvAlignedBuffer& operator=(const VkvAlignedBuffer&) = delete;
    VkvAlignedBuffer(VkvAlignedBuffer&& other) noexcept;
    VkvAlignedBuffer& operator=(VkvAlignedBuffer&& other) noexcept;

    bool resize(size_t n);
    bool resize_zero(size_t n);
    void clear() { size_ = 0; }
    void release();

    uint8_t* data() { return data_; }
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    size_t capacity() const { return cap_; }
    bool empty() const { return size_ == 0; }

private:
    uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

enum class VkvQuantType : uint8_t {
    Hq4_0 = 0,       // Hadamard-rotated block-32 Q4_0 (smallest NVMe footprint and I/O)
    Q8_0 = 1,        // Block-32 symmetric Q8_0 (highest cold KV fidelity)
    AsymQ8K_Q4V = 2, // Asymmetric: Q8_0 keys + Q4_0 values (with Hadamard option)
};

enum class VkvIndexKind : uint8_t {
    QsaPooledKey = 0,    // Hybrid indexer pooled keys (e.g., Qwen4 QSA 4-token blocks)
    HierarchicalBox = 1, // 2-level exact min-max bounding box (L1 256-tok -> L2 16-tok)
};

const char* vkv_quant_name(VkvQuantType q);
bool parse_vkv_quant_type(const std::string& s, VkvQuantType& out);

struct VkvStoreConfig {
    std::string dir;
    uint64_t model_fingerprint = 0;
    uint64_t max_bytes = 16ULL << 30; // 16 GiB default cap
    uint32_t n_layers = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    uint32_t block_tokens = 4; // 4 for Qwen4 QSA, 16 for generic box index
    uint32_t idx_dim = 0;      // Pooled indexer key dim (QsaPooledKey mode)
    uint32_t superbox_fanout = 16; // 16 leaf boxes per L1 superbox (16 * 16 = 256 tokens)
    VkvQuantType quant = VkvQuantType::Hq4_0;
    VkvIndexKind index_kind = VkvIndexKind::QsaPooledKey;
    bool hadamard_enabled = true;
    bool persistent = false;       // Keep files across close and load/save .kvman
    bool check_disk_guard = true;  // Gate writes via DiskCacheGuard
    uint32_t io_queue_depth = 16;  // Parallel pread workers on macOS/POSIX
};

struct VkvStoreStats {
    uint64_t total_physical_blocks = 0;
    uint64_t free_physical_blocks = 0;
    uint64_t total_kv_bytes = 0;
    uint64_t total_idx_bytes = 0;
    uint64_t disk_bytes = 0;
    uint64_t active_bytes = 0;
    uint64_t pwrite_ops = 0;
    uint64_t pread_ops = 0;
    uint64_t pread_blocks = 0;
    uint64_t pread_us = 0;
    uint64_t pwrite_us = 0;
    uint64_t cow_forks = 0;
    uint64_t cow_freed_blocks = 0;
    uint64_t refresh_hits = 0;
    uint64_t refresh_misses = 0;
    uint64_t l1_boxes_scanned = 0;
    uint64_t l2_boxes_scanned = 0;
    uint64_t l2_boxes_pruned = 0;
    uint64_t guard_blocked_writes = 0;
    bool direct_io_active = false;
};

struct VkvBlockMeta {
    uint64_t physical_id = 0;
    int32_t start_pos = 0;
    uint32_t n_valid = 0;
    uint32_t layer = 0;
    std::vector<int32_t> token_pos; // Optional exact token positions (size n_valid)
};

// Encoded IEEE-754 float16 helpers (no external dependencies).
uint16_t vkv_f32_to_f16(float f);
float vkv_f16_to_f32(uint16_t h);

// In-place orthonormal Walsh-Hadamard transform on power-of-two length vector.
// Self-inverse: applying twice recovers the original vector up to fp32 rounding.
void vkv_walsh_hadamard_inplace(float* x, size_t n);

// Block-32 Q8_0 (34 bytes per 32 floats) & Q4_0 (18 bytes per 32 floats) matching GGML layouts.
size_t vkv_q8_0_row_bytes(size_t dim);
size_t vkv_q4_0_row_bytes(size_t dim);
size_t vkv_quant_row_bytes(VkvQuantType q, bool is_v, size_t dim);

void vkv_quantize_q8_0(const float* src, size_t n, uint8_t* dst);
void vkv_dequantize_q8_0(const uint8_t* src, size_t n, float* dst);
void vkv_quantize_q4_0(const float* src, size_t n, uint8_t* dst);
void vkv_dequantize_q4_0(const uint8_t* src, size_t n, float* dst);
// Bit-exact zero-float repack from block-32 Q4_0 (18 bytes/32) to Q8_0 (34 bytes/32).
void vkv_repack_q4_0_to_q8_0(const uint8_t* src, size_t n, uint8_t* dst);

// Exact per-block min-max bounding box for sound RoPE-exact upper-bound pruning.
// For any vector k_t in the block and any query q:
//   dot(q, k_t) <= scale * (dot(max(q, 0), bmax) + dot(min(q, 0), bmin))
struct VkvMinMaxBox {
    uint16_t scale_f16 = 0;
    std::vector<int8_t> bmin; // size = dim
    std::vector<int8_t> bmax; // size = dim

    float upper_bound(const float* q, size_t dim) const;
    static VkvMinMaxBox from_vectors(const float* vecs, size_t n_vecs, size_t dim);
    static VkvMinMaxBox merge(const VkvMinMaxBox* boxes, size_t n_boxes, size_t dim);
};

// Decoded block payload returned from coalesced Direct-I/O reads.
struct VkvDecodedBlock {
    uint64_t physical_id = 0;
    uint32_t layer = 0;
    int32_t start_pos = 0;
    uint32_t n_valid = 0;
    // Row-major [n_head_kv * block_tokens, head_dim] float32 (or raw bytes when requested).
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<int32_t> token_pos;
};

// Raw encoded block payload for zero-requantization storage paths.
struct VkvRawBlock {
    uint64_t physical_id = 0;
    uint32_t layer = 0;
    int32_t start_pos = 0;
    uint32_t n_valid = 0;
    std::vector<uint8_t> k_bytes;
    std::vector<uint8_t> v_bytes;
    std::vector<int32_t> token_pos;
};

// Adaptive working-set refresh tracker using Jaccard overlap of selected block IDs.
enum class VkvRefreshAction : uint8_t {
    ReuseCached = 0, // Overlap >= threshold and age < max_age: zero NVMe I/O
    DeltaFetch = 1,  // Fetch only blocks missing from resident working set
};

struct VkvRefreshDecision {
    VkvRefreshAction action = VkvRefreshAction::ReuseCached;
    float jaccard = 1.0f;
    std::vector<uint64_t> delta_fetch_ids;  // Logical or physical IDs to read from NVMe
    std::vector<uint64_t> evict_ids;        // Resident IDs to evict to make room
};

class VkvWorkingSetTracker {
public:
    struct Config {
        float jaccard_threshold = 0.85f;
        uint32_t max_age_steps = 64;
        size_t priority_top_k = 16;
    };

    struct SlotState {
        std::unordered_map<uint64_t, uint64_t> resident_last_step;
        uint64_t step = 0;
        uint32_t age = 0;
        bool initialized = false;
    };

    struct PlannedSlotResult {
        VkvRefreshDecision decision;
        SlotState next_state;
        bool is_hit = false;
    };

    struct SequenceSnapshot {
        std::unordered_map<uint32_t, SlotState> layers;
    };

    VkvWorkingSetTracker(float jaccard_threshold = 0.85f,
                         uint32_t max_age_steps = 64,
                         size_t priority_top_k = 16);

    void set_params(float jaccard_threshold, uint32_t max_age_steps, size_t priority_top_k = 16);
    Config config() const { return Config{jaccard_threshold_, max_age_steps_, priority_top_k_}; }

    void seed_resident(uint32_t seq_id,
                       uint32_t layer,
                       uint64_t phys_id,
                       size_t max_resident_blocks);

    static PlannedSlotResult preview_refresh_with_config(const Config& cfg,
                                                         const SlotState& current_state,
                                                         const std::vector<uint64_t>& selected_ids,
                                                         size_t max_resident_blocks);

    SlotState get_slot_state(uint32_t seq_id, uint32_t layer) const;
    void commit_slot_state(uint32_t seq_id, uint32_t layer, SlotState next_state, bool is_hit);

    VkvRefreshDecision plan_refresh(uint32_t seq_id,
                                    uint32_t layer,
                                    const std::vector<uint64_t>& selected_ids,
                                    size_t max_resident_blocks);

    SequenceSnapshot snapshot_sequence(uint32_t seq_id) const;
    void restore_sequence(uint32_t seq_id, const SequenceSnapshot& snap);

    void reset_sequence(uint32_t seq_id);
    void reset_all();

    size_t resident_count(uint32_t seq_id, uint32_t layer) const;
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    static uint64_t make_key(uint32_t seq_id, uint32_t layer) {
        return (static_cast<uint64_t>(seq_id) << 32) | static_cast<uint64_t>(layer);
    }

    float jaccard_threshold_ = 0.85f;
    uint32_t max_age_steps_ = 64;
    size_t priority_top_k_ = 16;
    std::unordered_map<uint64_t, SlotState> slots_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

class VkvWorkerPool;

// Row-major GEMM C[M, N] = A[M, K] * B[N, K]^T using portable SIMD microkernels
// (runtime-dispatched AVX2+FMA on x86_64, NEON on ARM64, scalar fallback).
// Parallelizes across (M, N) tiles when pool is non-null and work exceeds threshold.
void vkv_sgemm_nt(uint32_t M,
                  size_t N,
                  size_t K,
                  const float* A,
                  const float* B,
                  float* C,
                  VkvWorkerPool* pool = nullptr);

// Multi-threaded entry point using an internal VkvWorkerPool (for standalone verification).
void vkv_sgemm_nt_parallel(uint32_t M,
                           size_t N,
                           size_t K,
                           const float* A,
                           const float* B,
                           float* C);

// Cross-platform 4 KiB-aligned Direct-I/O NVMe Block KV Store ("PHVK0001").
// Uses macOS F_NOCACHE + GCD, Linux O_DIRECT + static io_uring, and Windows
// FILE_FLAG_NO_BUFFERING + FILE_FLAG_OVERLAPPED async QD=16 reads on .kvblk
// with automatic buffered fallback when unsupported by the filesystem.
// QSA index scoring uses ARM NEON / Apple Accelerate on Apple Silicon and
// runtime-dispatched AVX2+FMA / NEON + persistent worker pool on Linux/Windows.
// Supports CoW refcounting for seq_cp branching, persistent manifest reload,
// QSA pooled-key streaming scoring, and 2-level hierarchical min-max box pruning.
class NvmeKvStore {
public:
    explicit NvmeKvStore(const VkvStoreConfig& cfg);
    ~NvmeKvStore();

    NvmeKvStore(const NvmeKvStore&) = delete;
    NvmeKvStore& operator=(const NvmeKvStore&) = delete;

    // Open (or create) store files. When cfg.persistent is true, reloads matching .kvman.
    // Returns false on guard refusal, I/O error, or incompatible existing manifest.
    bool open(std::string* err_out = nullptr);
    void close();
    bool is_open() const { return is_open_; }
    bool is_direct_io_active() const;

    // Safely remove orphaned vkv_*.kvblk/.kvidx/.kvman files in dir not locked by a live process.
    // Returns total number of deleted files.
    static size_t cleanup_orphaned_files(const std::string& dir);

    const VkvStoreConfig& config() const { return cfg_; }
    VkvStoreStats stats() const;
    std::string blk_path() const { return blk_path_; }
    std::string idx_path() const { return idx_path_; }
    std::string man_path() const { return man_path_; }

    // Append one cold block of [n_head_kv, block_tokens, head_dim] float32 K and V.
    // When cfg.index_kind == QsaPooledKey, `pooled_idx_key` must have length cfg.idx_dim.
    // When cfg.index_kind == HierarchicalBox, L2/L1 min-max boxes are computed automatically
    // from the unrotated/rotated K vectors provided (matching query space).
    bool append_block_f32(uint32_t seq_id,
                          uint32_t layer,
                          int32_t start_pos,
                          uint32_t n_valid,
                          const float* k_f32,
                          const float* v_f32,
                          const float* pooled_idx_key,
                          const int32_t* token_pos,
                          uint64_t* out_phys_id = nullptr);

    // Append one cold block using pre-quantized bytes (zero requantization path).
    // If `box_keys_f32` is provided in HierarchicalBox mode, exact bounding boxes are computed from it.
    bool append_block_raw(uint32_t seq_id,
                          uint32_t layer,
                          int32_t start_pos,
                          uint32_t n_valid,
                          const void* k_bytes,
                          size_t k_nbytes,
                          const void* v_bytes,
                          size_t v_nbytes,
                          const float* pooled_idx_key,
                          const float* box_keys_f32,
                          const int32_t* token_pos,
                          uint64_t* out_phys_id = nullptr);

    // CoW sequence lifecycle (I3: refcounts never leak or underflow).
    // fork_sequence increments refcounts for every block mapped to src with zero disk writes.
    bool fork_sequence(uint32_t src_seq_id, uint32_t dst_seq_id);
    void truncate_sequence(uint32_t seq_id, int32_t max_keep_pos_inclusive);
    void truncate_sequences_below(uint32_t limit_exclusive, int32_t max_keep_pos_inclusive);
    void drop_sequence(uint32_t seq_id);
    void drop_sequences_below(uint32_t limit_exclusive, int64_t keep_seq_id = -1);
    void clear_all();

    // Query sequence logical block inventory.
    size_t sequence_block_count(uint32_t seq_id, uint32_t layer) const;
    std::vector<uint64_t> sequence_physical_blocks(uint32_t seq_id, uint32_t layer) const;
    bool get_block_meta(uint64_t physical_id, VkvBlockMeta& out) const;

    // Coalesced QD=16 Direct-I/O reads (sorts, coalesces contiguous runs bridging gaps <= 2).
    bool read_blocks_f32(const std::vector<uint64_t>& physical_ids,
                         std::vector<VkvDecodedBlock>& out_blocks);
    bool read_blocks_raw(const std::vector<uint64_t>& physical_ids,
                         std::vector<VkvRawBlock>& out_blocks);

    // Upper Layer 1: Stream QSA pooled indexer keys from .kvidx (0 MiB permanent host RAM)
    // and return top_k physical block IDs scored by sum_h max(0, q_h . k_b) / sqrt(idx_dim).
    bool score_qsa_index(uint32_t seq_id,
                         uint32_t layer,
                         const float* q_idx,       // [n_tokens, n_idx_heads, idx_dim]
                         uint32_t n_idx_heads,
                         uint32_t n_tokens,
                         uint32_t n_complete_blocks,
                         uint32_t top_k_blocks,
                         std::vector<uint64_t>& out_phys_ids,
                         std::vector<float>& out_scores) const;

    // Batched single-token multi-layer QSA scoring under a single shared_lock.
    // Preserves exact (score desc, pid asc) tie-breaking parity with score_qsa_index.
    bool score_qsa_index_multi_layer(uint32_t seq_id,
                                     const int32_t* layers,
                                     size_t n_layers,
                                     const float* q_idx_all, // [n_layers, n_idx_heads, idx_dim]
                                     uint32_t n_idx_heads,
                                     uint32_t top_k_blocks,
                                     std::vector<std::vector<uint64_t>>& out_phys_ids,
                                     std::vector<std::vector<float>>& out_scores) const;

    // Read dequantized pooled indexer keys ([physical_ids.size() * idx_dim]) from .kvidx.
    bool read_qsa_pooled_keys(const std::vector<uint64_t>& physical_ids,
                              std::vector<float>& out_flat_f32) const;

    // Upper Layer 2: 2-level hierarchical min-max box pruning over cold blocks.
    // Stage 1 scans in-RAM L1 coarse superboxes (256 tokens default).
    // Stage 2 coalesced-preads only surviving L2 leaf boxes (16 tokens) from .kvidx.
    // Returns top candidate leaf physical block IDs across the union of `n_q` query vectors.
    bool query_hierarchical_box(uint32_t seq_id,
                                uint32_t layer,
                                uint32_t kv_group,
                                const float* q_vecs,  // [n_q, head_dim_k]
                                uint32_t n_q,
                                uint32_t top_superboxes,
                                uint32_t top_leaf_boxes,
                                std::vector<uint64_t>& out_phys_ids);

    // Persist/reload CoW manifest atomically (.tmp -> fsync -> rename).
    bool persist_manifest(std::string* err_out = nullptr) const;
    bool load_manifest(std::string* err_out = nullptr);

    // Record external refresh metrics (from VkvWorkingSetTracker) into store stats.
    void record_refresh_result(bool is_hit);

private:
    struct PhysBlockRecord {
        uint64_t physical_id = 0;
        uint32_t refcount = 0;
        uint32_t layer = 0;
        int32_t start_pos = 0;
        uint32_t n_valid = 0;
        uint64_t blk_offset = 0; // Byte offset in .kvblk (4 KiB aligned)
        uint64_t idx_offset = 0; // Byte offset in .kvidx
        std::vector<int32_t> token_pos;
        bool alive = false;
    };

    struct SuperBoxEntry {
        uint32_t layer = 0;
        uint32_t kv_group = 0;
        std::vector<uint64_t> leaf_phys_ids; // up to superbox_fanout
        VkvMinMaxBox box;                    // Sound envelope over all leaf boxes
    };

    struct LayerSeqKey {
        uint32_t seq_id = 0;
        uint32_t layer = 0;
        bool operator==(const LayerSeqKey& o) const { return seq_id == o.seq_id && layer == o.layer; }
    };
    struct LayerSeqKeyHash {
        size_t operator()(const LayerSeqKey& k) const {
            return std::hash<uint64_t>{}((static_cast<uint64_t>(k.seq_id) << 32) | k.layer);
        }
    };

    struct BoxGroupKey {
        uint32_t seq_id = 0;
        uint32_t layer = 0;
        uint32_t kv_group = 0;
        bool operator==(const BoxGroupKey& o) const {
            return seq_id == o.seq_id && layer == o.layer && kv_group == o.kv_group;
        }
    };
    struct BoxGroupKeyHash {
        size_t operator()(const BoxGroupKey& k) const {
            uint64_t h = static_cast<uint64_t>(k.seq_id) * 1099511628211ULL;
            h = (h ^ k.layer) * 1099511628211ULL;
            h = (h ^ k.kv_group) * 1099511628211ULL;
            return static_cast<size_t>(h);
        }
    };

    bool write_block_record_locked(uint32_t seq_id,
                                   uint32_t layer,
                                   int32_t start_pos,
                                   uint32_t n_valid,
                                   const uint8_t* k_data,
                                   size_t k_nbytes,
                                   const uint8_t* v_data,
                                   size_t v_nbytes,
                                   const float* pooled_idx_key,
                                   const float* box_keys_f32,
                                   const int32_t* token_pos,
                                   uint64_t* out_phys_id);
    bool pread_exact_locked(int fd, void* dst, size_t nbytes, uint64_t offset) const;
    bool pwrite_exact_locked(int fd, const void* src, size_t nbytes, uint64_t offset) const;
    bool read_coalesced_bytes_locked(const std::vector<std::pair<uint64_t, uint64_t>>& runs_off_len,
                                     std::vector<VkvAlignedBuffer>& out_bufs) const;
    int blk_fd_arg() const;
    int idx_fd_arg() const;
    void wait_for_active_blk_reads_locked();
    void close_locked();
    void release_phys_locked(uint64_t phys_id);
    void rebuild_superboxes_locked(uint32_t seq_id, uint32_t layer);
    bool decode_payload_to_f32(const uint8_t* rec_buf,
                               uint32_t layer,
                               const PhysBlockRecord& meta,
                               VkvDecodedBlock& out) const;
    uint64_t compute_blk_record_bytes() const;
    uint64_t compute_idx_record_bytes() const;
    uint64_t allocate_phys_id_locked(uint32_t seq_id,
                                     uint32_t layer,
                                     uint64_t& out_blk_off,
                                     uint64_t& out_idx_off,
                                     bool& out_reused);

    static constexpr uint64_t kLayerSlabBlocks = 64ULL;

    VkvStoreConfig cfg_;
    std::string blk_path_;
    std::string idx_path_;
    std::string man_path_;
    bool is_open_ = false;
    uint64_t blk_record_bytes_ = 0; // 4 KiB-aligned size of one .kvblk slot
    uint64_t idx_record_bytes_ = 0; // size of one .kvidx slot
    uint64_t k_payload_bytes_ = 0;
    uint64_t v_payload_bytes_ = 0;

    // Strict lock ordering: mu_ < io_mu_.
    mutable std::shared_mutex mu_;
    mutable std::mutex io_mu_;
    mutable std::condition_variable io_cv_;
    mutable size_t active_blk_reads_ = 0;
    std::unique_ptr<VkvWorkerPool> worker_pool_;
    std::unique_ptr<VkvWorkerPool> io_pool_;
    int blk_fd_ = -1;
    int idx_fd_ = -1;
    bool blk_direct_io_ = false;
#if defined(_WIN32)
    bool blk_overlapped_ = false;
    void* blk_handle_ = nullptr;
    void* idx_handle_ = nullptr;
#endif

    uint64_t next_phys_id_ = 0;
    uint64_t allocated_phys_blocks_ = 0;
    uint64_t free_phys_count_ = 0;
    uint64_t disk_guard_verified_blocks_ = 0;
    std::vector<uint64_t> free_phys_ids_;
    std::unordered_map<uint32_t, std::vector<uint64_t>> free_phys_by_layer_;
    std::unordered_map<LayerSeqKey, std::pair<uint64_t, uint64_t>, LayerSeqKeyHash> layer_slabs_;
    std::vector<std::pair<uint64_t, uint64_t>> free_slab_ranges_;
    std::unordered_map<uint64_t, PhysBlockRecord> phys_table_;
    std::unordered_map<LayerSeqKey, std::vector<uint64_t>, LayerSeqKeyHash> seq_blocks_;
    std::vector<uint8_t> phys_qsa_q8_;
    std::unordered_map<BoxGroupKey, std::vector<SuperBoxEntry>, BoxGroupKeyHash> superboxes_;
    std::unordered_map<uint64_t, std::vector<VkvMinMaxBox>> leaf_box_cache_for_rollup_;

    mutable std::atomic<uint64_t> pread_ops_{0};
    mutable std::atomic<uint64_t> pread_blocks_{0};
    mutable std::atomic<uint64_t> pread_us_{0};
    mutable std::atomic<uint64_t> refresh_hits_{0};
    mutable std::atomic<uint64_t> refresh_misses_{0};
    mutable VkvStoreStats stats_;
};

// Asynchronous decode prefetch worker for NVMe-VKV.
// State machine: Idle -> Prefetching -> Staged -> Committed / Cancelled.
// Preconditions & invariants:
//   - Only one job is in flight at a time (Prefetching rejects concurrent submit()).
//   - Monotonic epoch_ prevents stale commits: cancel_and_drain(true) bumps epoch_
//     and blocks until any active worker exits Prefetching.
//   - Worker never mutates live VkvWorkingSetTracker or slot_phys directly; it operates
//     on a snapshot copied via SnapshotFn and returns staged next_state/next_slot_phys
//     plus packed KV bytes for main-thread commit after epoch/seq_id verification.
//   - Lock order: worker mu_ is never held while invoking snapshot_fn_ or NvmeKvStore.
enum class VkvPrefetchState : uint8_t {
    Idle = 0,
    Prefetching = 1,
    Staged = 2,
    Committed = 3,
    Cancelled = 4,
};

enum class VkvGpuKvFormat : uint8_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
};

struct VkvPrefetchStats {
    uint64_t submitted = 0;
    uint64_t staged = 0;
    uint64_t committed = 0;
    uint64_t cancelled = 0;
    uint64_t stale_discarded = 0;
    uint64_t failed = 0;
    uint64_t total_bg_us = 0;
    uint64_t total_wait_us = 0;
};

struct VkvPrefetchJob {
    uint64_t epoch = 0;
    uint32_t seq_id = 0;
    std::vector<int32_t> layers;
    std::vector<float> q_idx_all; // [layers.size() * n_idx_heads * idx_dim]
    uint32_t n_idx_heads = 0;
    uint32_t idx_dim = 0;
    uint32_t demand_blocks = 0;
    uint32_t max_ws_blocks = 0;
    size_t k_block_bytes = 0;
    size_t v_block_bytes = 0;
    VkvGpuKvFormat gpu_type_k = VkvGpuKvFormat::Q8_0;
    VkvGpuKvFormat gpu_type_v = VkvGpuKvFormat::Q8_0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    uint32_t block_tokens = 4;
    VkvWorkingSetTracker::Config tracker_cfg;
};

struct VkvPrefetchLayerSnapshot {
    int32_t layer = 0;
    VkvWorkingSetTracker::SlotState tracker_state;
    std::vector<uint64_t> slot_phys;
};

struct VkvPrefetchLayerStaged {
    int32_t layer = 0;
    bool is_hit = false;
    uint32_t active_slots = 0;
    uint32_t n_delta = 0;
    VkvWorkingSetTracker::SlotState next_tracker_state;
    std::vector<uint64_t> next_slot_phys;
    std::vector<uint32_t> delta_slot_indices;
    size_t k_buf_offset = 0; // Offset within VkvPrefetchStagedBatch::flat_kv_buf
    size_t v_buf_offset = 0; // Offset within VkvPrefetchStagedBatch::flat_kv_buf
    size_t k_block_bytes = 0;
    size_t v_block_bytes = 0;
    std::vector<float> pooled_slot_bufs; // [n_delta * idx_dim]
    uint32_t idx_dim = 0;
};

struct VkvPrefetchStagedBatch {
    uint64_t epoch = 0;
    uint32_t seq_id = 0;
    bool valid = false;
    bool ok = false;
    std::vector<VkvPrefetchLayerStaged> layers;
    std::vector<uint8_t> flat_kv_buf;
};

class VkvPrefetchWorker {
public:
    using SnapshotFn = std::function<bool(
        uint32_t seq_id,
        const std::vector<int32_t>& layers,
        uint32_t max_ws_blocks,
        std::vector<VkvPrefetchLayerSnapshot>& out_snaps)>;

    VkvPrefetchWorker(NvmeKvStore* store, SnapshotFn snapshot_fn, size_t max_workers = 1);
    ~VkvPrefetchWorker();

    VkvPrefetchWorker(const VkvPrefetchWorker&) = delete;
    VkvPrefetchWorker& operator=(const VkvPrefetchWorker&) = delete;

    // Submit a new prefetch job for job.seq_id. Returns false if stopped or seq_id is already Prefetching.
    bool submit(VkvPrefetchJob&& job);

    // Wait for any active Prefetching job for expected_seq_id and take staged batch if epoch matches.
    // Returns false and discards staged data if cancelled, failed, or mismatched.
    bool wait_and_take_staged(uint32_t expected_seq_id, VkvPrefetchStagedBatch& out);

    // Return flat_kv_buf capacity after H2D commit to avoid repeated large allocations.
    void recycle_buffer(std::vector<uint8_t>&& buf);

    // Cancel any in-flight/staged job for a single sequence and block until it exits Prefetching.
    void cancel_sequence(uint32_t seq_id, bool bump_epoch = true);

    // Cancel all in-flight/staged jobs across all sequences and block until workers exit Prefetching.
    void cancel_and_drain(bool bump_epoch = true);

    // Drain, stop background threads, and join.
    void shutdown();

    // Synchronous execution helper sharing the exact staging logic (for parity testing).
    bool execute_job_sync(const VkvPrefetchJob& job, VkvPrefetchStagedBatch& out) const;

    VkvPrefetchState state() const;
    VkvPrefetchState state(uint32_t seq_id) const;
    uint64_t epoch() const;
    uint64_t epoch(uint32_t seq_id) const;
    VkvPrefetchStats stats() const;

private:
    struct SeqSlot {
        VkvPrefetchState state = VkvPrefetchState::Idle;
        uint64_t epoch = 0;
        std::shared_ptr<std::atomic<bool>> cancel_token;
        VkvPrefetchJob pending_job;
        VkvPrefetchStagedBatch staged;
        bool queued = false;
        bool running = false;
    };

    bool execute_job_impl(const VkvPrefetchJob& job,
                          VkvPrefetchStagedBatch& out,
                          std::vector<uint8_t>& reusable_buf,
                          const std::atomic<bool>* cancel_token) const;
    void ensure_workers_locked(size_t desired);
    void recycle_buffer_locked(std::vector<uint8_t>&& buf);
    void worker_loop();

    NvmeKvStore* store_ = nullptr;
    SnapshotFn snapshot_fn_;
    size_t max_workers_ = 1;

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
    uint64_t global_epoch_ = 0;
    VkvPrefetchState last_state_ = VkvPrefetchState::Idle;
    std::unordered_map<uint32_t, SeqSlot> slots_;
    std::deque<uint32_t> ready_queue_;
    std::vector<std::vector<uint8_t>> recycle_kv_bufs_;
    VkvPrefetchStats stats_;
    bool profile_log_ = false;
    bool profile_printed_ = false;
};

// Reserved sequence ID base for RAII VkvSnapshotHandle entries.
// Live context sequences always satisfy seq_id < kVkvSnapshotSeqBase.
constexpr uint32_t kVkvSnapshotSeqBase = 0x40000000u;

struct VkvSeqLayerWorkingSet {
    VkvWorkingSetTracker::SlotState tracker_state;
    std::vector<uint64_t> slot_phys;
};

class VkvSessionCore;

// Move-only RAII handle owning one CoW snapshot sequence in NvmeKvStore and its
// working-set snapshot in VkvSessionCore. Automatically drops both on destruction,
// eviction, overwrite, or shutdown regardless of manager destruction order.
class VkvSnapshotHandle {
public:
    VkvSnapshotHandle() = default;
    ~VkvSnapshotHandle();

    VkvSnapshotHandle(const VkvSnapshotHandle&) = delete;
    VkvSnapshotHandle& operator=(const VkvSnapshotHandle&) = delete;
    VkvSnapshotHandle(VkvSnapshotHandle&& other) noexcept;
    VkvSnapshotHandle& operator=(VkvSnapshotHandle&& other) noexcept;

    bool valid() const { return core_ != nullptr && seq_id_ != UINT32_MAX; }
    explicit operator bool() const { return valid(); }
    uint32_t snap_seq_id() const { return seq_id_; }
    void reset();

private:
    friend class VkvSessionManager;
    VkvSnapshotHandle(std::shared_ptr<VkvSessionCore> core, uint32_t seq_id)
        : core_(std::move(core)), seq_id_(seq_id) {}

    std::shared_ptr<VkvSessionCore> core_;
    uint32_t seq_id_ = UINT32_MAX;
};

// Single host-side owner of live & snapshot NVMe-VKV sequence state.
// Unifies NvmeKvStore blocks, VkvWorkingSetTracker::SlotState, Region A slot_phys
// mappings, VkvPrefetchWorker coordination, and RAII VkvSnapshotHandle lifetime.
class VkvSessionManager {
public:
    struct Config {
        VkvWorkingSetTracker::Config tracker_cfg;
        VkvGpuKvFormat gpu_type_k = VkvGpuKvFormat::Q8_0;
        VkvGpuKvFormat gpu_type_v = VkvGpuKvFormat::Q8_0;
        uint32_t n_head_kv = 0;
        uint32_t head_dim_k = 0;
        uint32_t head_dim_v = 0;
        uint32_t block_tokens = 4;
        size_t max_prefetch_workers = 1;
    };

    VkvSessionManager(std::shared_ptr<NvmeKvStore> store, const Config& cfg);
    ~VkvSessionManager();

    VkvSessionManager(const VkvSessionManager&) = delete;
    VkvSessionManager& operator=(const VkvSessionManager&) = delete;

    NvmeKvStore* store() const;
    std::shared_ptr<NvmeKvStore> shared_store() const;
    const Config& config() const { return cfg_; }
    VkvPrefetchWorker* prefetch_worker() const { return prefetch_worker_.get(); }

    void seed_ws_slot(uint32_t seq_id,
                      uint32_t layer,
                      uint32_t slot,
                      uint64_t phys_id,
                      uint32_t max_ws_blocks);

    bool snapshot_layers(uint32_t seq_id,
                         const std::vector<int32_t>& layers,
                         uint32_t max_ws_blocks,
                         std::vector<VkvPrefetchLayerSnapshot>& out_snaps) const;

    bool fork_sequence(uint32_t src_seq_id, uint32_t dst_seq_id);

    // seq_id < 0 operates on all live sequences (< kVkvSnapshotSeqBase) and preserves snapshots.
    void remove_sequence(int64_t seq_id, int64_t p0, int64_t p1);

    // Drops all live sequences (< kVkvSnapshotSeqBase) except keep_seq_id, preserving snapshots.
    void keep_only_sequence(int64_t keep_seq_id);

    // Cancels all in-flight prefetches and drops all live sequences (< kVkvSnapshotSeqBase),
    // leaving RAII VkvSnapshotHandle entries intact.
    void clear_live_sequences();

    VkvSnapshotHandle create_snapshot(uint32_t src_seq_id);
    bool restore_snapshot(const VkvSnapshotHandle& snap, uint32_t dst_seq_id);

    // Shared delta fetch + pack helper (used by both sync score_and_fetch and tests).
    bool score_and_fetch_sync(uint32_t layer,
                              uint32_t seq_id,
                              const float* q_idx_f32,
                              uint32_t n_idx_heads,
                              uint32_t n_tokens,
                              uint32_t idx_dim,
                              uint32_t demand_blocks,
                              uint32_t max_ws_blocks,
                              uint32_t* out_active_slots,
                              bool* out_reused,
                              void* out_k_slot_bufs,
                              size_t k_block_bytes,
                              void* out_v_slot_bufs,
                              size_t v_block_bytes,
                              float* out_pooled_slot_bufs,
                              uint32_t* out_delta_slot_indices,
                              uint32_t* out_n_delta);

    bool submit_prefetch(uint32_t seq_id,
                         const int32_t* layers,
                         uint32_t n_layers,
                         const float* q_idx_all_f32,
                         uint32_t n_idx_heads,
                         uint32_t idx_dim,
                         uint32_t demand_blocks,
                         uint32_t max_ws_blocks,
                         size_t k_block_bytes,
                         size_t v_block_bytes);

    bool commit_prefetch(uint32_t expected_seq_id, VkvPrefetchStagedBatch& out_batch);
    void recycle_buffer(std::vector<uint8_t>&& buf);
    void cancel_sequence(int64_t seq_id, bool bump_epoch = true);
    void cancel_all(bool bump_epoch = true);
    void shutdown_prefetch();

    // Inspection helpers for bijection and lifecycle tests.
    bool get_working_set(uint32_t seq_id, uint32_t layer, VkvSeqLayerWorkingSet& out) const;
    size_t tracked_working_set_count() const;
    size_t live_snapshot_count() const;

private:
    std::shared_ptr<VkvSessionCore> core_;
    Config cfg_;
    std::unique_ptr<VkvPrefetchWorker> prefetch_worker_;
};

} // namespace phollama
