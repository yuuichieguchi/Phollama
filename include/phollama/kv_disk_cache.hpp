#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace phollama {
class NvmeKvStore;

struct DiskKvEntryMeta {
    std::string filename;
    std::vector<uint32_t> tokens;
    uint64_t file_bytes = 0;
    int64_t last_used_ns = 0;
    bool is_hybrid_recurrent = false;
    bool is_modular_chunk = false;
    bool is_kvzip_compressed = false;
};

// ---------------------------------------------------------------------------
// F5: KVzip query-agnostic reconstruction KV cache compression
// ---------------------------------------------------------------------------

struct KvzipBlobStats {
    uint32_t original_cells = 0;
    uint32_t kept_cells = 0;
    size_t bytes_before = 0;
    size_t bytes_after = 0;
    uint32_t demoted_cells = 0;
    uint32_t demoted_blocks = 0;
};

struct VkvQueryGroup {
    uint32_t layer = 0;
    uint32_t kv_group = 0;
    uint32_t n_q = 0;
    std::vector<float> q_vecs; // [n_q, head_dim_k]
};

struct KvzipRecallStats {
    uint32_t candidate_blocks = 0;
    uint32_t recalled_cells = 0;
    uint32_t skipped_duplicate_pos = 0;
    uint64_t elapsed_us = 0;
};

// Score context cells [0, context_len) by true KVzip reconstruction attention:
// max_{query in recon, head} softmax(Qcur · K^T / sqrt(d_head)) summed over sampled layers.
bool score_kvzip_reconstruction_attention(
    const std::vector<uint8_t>& probe_seq_blob,
    uint32_t context_len,
    uint32_t instr_len,
    uint32_t recon_len,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    const std::vector<std::pair<uint32_t, std::vector<float>>>& captured_q_layers,
    std::vector<double>& io_context_scores,
    uint32_t chunk_start = 0);

bool compress_llama_seq_state_kvzip(const std::vector<uint8_t>& full_seq_blob,
                                    uint32_t context_len,
                                    float retain_ratio,
                                    const std::vector<uint32_t>& protected_positions,
                                    std::vector<uint8_t>& out_compressed_blob,
                                    KvzipBlobStats* out_stats = nullptr,
                                    uint32_t sink_tokens = 8,
                                    uint32_t min_recent_tokens = 16,
                                    const std::vector<double>* external_token_scores = nullptr);

// Phase 3: Reversible KVzip (F5 extension) that demotes evicted cells to NvmeKvStore
// with 2-level hierarchical min-max bounding boxes instead of discarding them.
bool compress_llama_seq_state_kvzip_tiered(const std::vector<uint8_t>& full_seq_blob,
                                           uint32_t context_len,
                                           float retain_ratio,
                                           const std::vector<uint32_t>& protected_positions,
                                           std::vector<uint8_t>& out_compressed_blob,
                                           NvmeKvStore* cold_store,
                                           uint32_t vkv_seq_id,
                                           KvzipBlobStats* out_stats = nullptr,
                                           uint32_t sink_tokens = 8,
                                           uint32_t min_recent_tokens = 16,
                                           const std::vector<double>* external_token_scores = nullptr);

// Recall evicted cold cells matching `queries` via 2-level hierarchical box pruning,
// merging them disjointly (zero duplicate pos) into `compressed_blob`.
bool recall_cold_kv_blocks_for_query(const std::vector<uint8_t>& compressed_blob,
                                     NvmeKvStore& cold_store,
                                     uint32_t vkv_seq_id,
                                     const std::vector<VkvQueryGroup>& queries,
                                     uint32_t top_superboxes,
                                     uint32_t top_leaf_boxes,
                                     uint32_t max_recalled_cells,
                                     std::vector<uint8_t>& out_merged_blob,
                                     KvzipRecallStats* out_stats = nullptr);

// Footer helpers ('PHVK') linking persistent KVzip blobs to demoted NvmeKvStore blocks.
std::vector<uint8_t> encode_kvzip_vkv_footer(const std::vector<uint8_t>& payload,
                                             uint32_t vkv_seq_id,
                                             uint32_t cold_blocks);
bool decode_kvzip_vkv_footer(const std::vector<uint8_t>& payload,
                             std::vector<uint8_t>& out_inner_payload,
                             uint32_t& out_vkv_seq_id,
                             uint32_t& out_cold_blocks,
                             bool& out_has_vkv);

// Footer helpers ('PHKZ') appended to KVzip-compressed disk KV blobs.
std::vector<uint8_t> encode_kvzip_footer(const std::vector<uint8_t>& compressed_blob,
                                         uint32_t logical_tokens,
                                         uint32_t physical_cells);
bool decode_kvzip_footer(const std::vector<uint8_t>& payload,
                         std::vector<uint8_t>& out_compressed_blob,
                         uint32_t& out_logical_tokens,
                         uint32_t& out_physical_cells,
                         bool& out_is_kvzip);

// ---------------------------------------------------------------------------
// F8: modular (non-prefix) KV chunks.
// ---------------------------------------------------------------------------

struct TokenChunkSpan {
    size_t start = 0;
    size_t length = 0;
    uint64_t hash = 0;
};

// Content-defined chunking by Winnowing: position i (a 4-gram hash minimum inside a +-horizon
// window) starts a new chunk. Cut points depend only on local content, so an unchanged document
// is cut identically wherever it appears in a prompt. Structural break tokens (turn ends, blank
// lines, fences, tool-result closers) win every window and therefore always become anchors
// unless an earlier anchor lies within `horizon`. Consecutive anchors are at least
// `horizon + 1` tokens apart. Spans longer than `max_chunk_len` are cut every 256 tokens.
std::vector<TokenChunkSpan> segment_tokens_modular(const std::vector<uint32_t>& tokens,
                                                   const std::vector<uint32_t>& structural_break_tids = {},
                                                   size_t horizon = 48,
                                                   size_t max_chunk_len = 384);

// Extracts the cells with positions [p_start, p_end) from a single-stream `llama_state_seq`
// blob (as produced by llama_state_seq_get_data for a plain `llama_kv_cache`). The cells keep
// their original positions so llama_memory_seq_add can shift positions and K rotations together.
// Also reports the contiguous "HKVD" window (relative to p_start) with the largest Layer-0/1 KV
// energy, i.e. the span whose keys/values deviate most and are best recomputed after a shift.
// Returns false (and leaves outputs untouched) for any layout it does not fully understand.
bool slice_llama_seq_state_chunk(const std::vector<uint8_t>& full_seq_blob,
                                 uint32_t p_start,
                                 uint32_t p_end,
                                 std::vector<uint8_t>& out_chunk_blob,
                                 uint16_t* out_hkvd_offset = nullptr,
                                 uint16_t* out_hkvd_len = nullptr);

// Footer helpers ('PHCB') appended to modular chunk payloads.
std::vector<uint8_t> encode_modular_kv_chunk_blob(const std::vector<uint8_t>& chunk_seq_blob,
                                                  uint32_t orig_start_pos,
                                                  uint16_t hkvd_offset,
                                                  uint16_t hkvd_len);
bool decode_modular_kv_chunk_blob(const std::vector<uint8_t>& payload,
                                  std::vector<uint8_t>& out_chunk_seq_blob,
                                  uint32_t& out_orig_start_pos,
                                  uint16_t& out_hkvd_offset,
                                  uint16_t& out_hkvd_len);

class KvDiskCache {
public:
    KvDiskCache(std::string cache_dir, uint64_t model_fingerprint, size_t max_bytes);

    static std::string default_cache_dir();
    static uint64_t compute_tokens_hash(const std::vector<uint32_t>& tokens);
    static uint64_t compute_tokens_hash(const uint32_t* tokens, size_t n);
    static uint64_t fnv1a64_append(uint64_t seed, const void* data, size_t nbytes);

    bool find_best_match(const std::vector<uint32_t>& prompt,
                         bool allow_partial_trim,
                         size_t min_tokens,
                         DiskKvEntryMeta& out_entry,
                         size_t& out_lcp) const;

    bool has_exact_entry(const std::vector<uint32_t>& tokens) const;

    bool load_payload(const std::string& filename,
                      std::vector<uint32_t>& out_tokens,
                      std::vector<uint8_t>& out_payload);

    bool save_entry(const std::vector<uint32_t>& tokens,
                    const std::vector<uint8_t>& payload,
                    bool is_hybrid_recurrent);

    // F5: KVzip-compressed persistent KV entry (retains logical token list, stores compressed cells).
    bool save_kvzip_entry(const std::vector<uint32_t>& logical_tokens,
                          const std::vector<uint8_t>& compressed_blob,
                          uint32_t physical_cells);
    bool is_kvzip_compressed(const std::string& filename) const;

    // F8: modular chunk persistence (keyed by the chunk's own token hash, independent of prefix).
    bool save_modular_chunk(const std::vector<uint32_t>& chunk_tokens,
                            uint32_t orig_start_pos,
                            uint16_t hkvd_offset,
                            uint16_t hkvd_len,
                            const std::vector<uint8_t>& chunk_seq_blob);
    bool load_modular_chunk(const uint32_t* toks,
                            size_t len,
                            uint32_t& out_orig_start_pos,
                            uint16_t& out_hkvd_offset,
                            uint16_t& out_hkvd_len,
                            std::vector<uint8_t>& out_chunk_seq_blob);
    bool has_modular_chunk(const uint32_t* toks, size_t len) const;

    size_t entry_count() const;
    size_t total_bytes() const;
    uint64_t mutation_gen() const noexcept { return mutation_gen_.load(std::memory_order_acquire); }
    std::vector<DiskKvEntryMeta> list_entries(size_t max_entries = 32) const;
    const std::string& cache_dir() const { return cache_dir_; }

private:
    struct TrackedFile {
        std::string filename;
        uint64_t file_bytes = 0;
        int64_t last_used_ns = 0;
        bool is_current_model = false;
    };

    bool save_with_flags(const std::vector<uint32_t>& tokens,
                         const std::vector<uint8_t>& payload,
                         uint32_t flags,
                         const std::string& fname);
    void scan_directory();
    void evict_if_needed_locked(const std::string& protect_filename = "");
    void remove_file_locked(const std::string& filename);

    std::string cache_dir_;
    uint64_t model_fingerprint_ = 0;
    size_t max_bytes_ = 0;

    mutable std::mutex mutex_;
    std::vector<DiskKvEntryMeta> entries_;
    std::vector<TrackedFile> all_files_;
    std::unordered_set<std::string> modular_names_;
    size_t total_bytes_ = 0;
    std::atomic<uint64_t> mutation_gen_{1};
};

// In-RAM hot LRU of modular KV chunks, optionally backed by a KvDiskCache for persistence.
class ModularKvStore {
public:
    struct Entry {
        std::vector<uint32_t> tokens;
        uint32_t orig_start_pos = 0;
        uint16_t hkvd_offset = 0;
        uint16_t hkvd_len = 0;
        std::shared_ptr<const std::vector<uint8_t>> blob;
    };

    ModularKvStore(size_t max_ram_bytes, KvDiskCache* disk);

    bool contains(const uint32_t* toks, size_t len) const;
    void put(const std::vector<uint32_t>& chunk_tokens,
             uint32_t orig_start_pos,
             uint16_t hkvd_offset,
             uint16_t hkvd_len,
             std::vector<uint8_t> chunk_seq_blob);
    bool get(const uint32_t* toks, size_t len, Entry& out);
    void clear();
    size_t ram_entry_count() const;
    size_t ram_bytes() const;

private:
    struct Node {
        uint64_t key = 0;
        Entry entry;
    };
    void evict_locked();

    size_t max_ram_bytes_ = 0;
    KvDiskCache* disk_ = nullptr;
    mutable std::mutex mu_;
    std::list<Node> lru_; // front = most recent
    std::unordered_map<uint64_t, std::list<Node>::iterator> index_;
    size_t ram_bytes_ = 0;
};

// Append / extract optional MTP pending hidden state + MTP sequence KV state footer ('PHMT') on disk KV blobs
std::vector<uint8_t> encode_disk_kv_with_mtp(const std::vector<uint8_t>& ctx_blob,
                                             const std::vector<float>& mtp_pending_h,
                                             const std::vector<uint8_t>& mtp_seq_blob);

bool decode_disk_kv_with_mtp(const std::vector<uint8_t>& payload,
                             std::vector<uint8_t>& out_ctx_blob,
                             std::vector<float>& out_mtp_pending_h,
                             std::vector<uint8_t>& out_mtp_seq_blob,
                             bool& out_has_mtp);

// Append / extract optional DFlash / DFlash2 SWA sequence state footer ('PHDF') outside PHMT / raw KV blobs.
std::vector<uint8_t> encode_disk_kv_with_dflash(const std::vector<uint8_t>& inner_payload,
                                                uint64_t dflash_kv_min_pos,
                                                const std::vector<uint8_t>& dflash_seq_blob);

bool decode_disk_kv_with_dflash(const std::vector<uint8_t>& payload,
                                std::vector<uint8_t>& out_inner_payload,
                                uint64_t& out_dflash_kv_min_pos,
                                std::vector<uint8_t>& out_dflash_seq_blob,
                                bool& out_has_dflash);

// Active long-context KV / session spill store for offloading evicted slot KV snapshots
// to disk so long conversations survive slot reclamation without full re-prefill.
class KvSpillStore {
public:
    struct SpillMeta {
        std::string filename;
        uint64_t token_hash = 0;
        std::vector<uint32_t> tokens;
        uint64_t file_bytes = 0;
        int64_t last_used_ns = 0;
    };

    KvSpillStore(std::string dir, uint64_t model_fingerprint, size_t max_bytes);

    bool save_session(const std::vector<uint32_t>& tokens,
                      const std::vector<uint8_t>& blob,
                      bool is_hybrid_recurrent = false);

    bool find_best_match(const std::vector<uint32_t>& prompt,
                         size_t min_tokens,
                         SpillMeta& out_meta,
                         size_t& out_lcp) const;

    bool load_session(const std::string& filename,
                      std::vector<uint32_t>& out_tokens,
                      std::vector<uint8_t>& out_blob,
                      bool& out_is_hybrid);

    size_t entry_count() const;
    size_t total_bytes() const;
    const std::string& spill_dir() const { return dir_; }
    void clear();

private:
    void scan_dir();
    void evict_if_needed_locked(const std::string& protect_name);

    std::string dir_;
    uint64_t model_fingerprint_ = 0;
    size_t max_bytes_ = 0;
    mutable std::mutex mutex_;
    std::vector<SpillMeta> entries_;
    size_t total_bytes_ = 0;
};

} // namespace phollama
