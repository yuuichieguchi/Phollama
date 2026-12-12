#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace phollama {

struct DiskKvEntryMeta {
    std::string filename;
    std::vector<uint32_t> tokens;
    uint64_t file_bytes = 0;
    int64_t last_used_ns = 0;
    bool is_hybrid_recurrent = false;
};

class KvDiskCache {
public:
    KvDiskCache(std::string cache_dir, uint64_t model_fingerprint, size_t max_bytes);

    static std::string default_cache_dir();
    static uint64_t compute_tokens_hash(const std::vector<uint32_t>& tokens);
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

    void scan_directory();
    void evict_if_needed_locked(const std::string& protect_filename = "");
    void remove_file_locked(const std::string& filename);

    std::string cache_dir_;
    uint64_t model_fingerprint_ = 0;
    size_t max_bytes_ = 0;

    mutable std::mutex mutex_;
    std::vector<DiskKvEntryMeta> entries_;
    std::vector<TrackedFile> all_files_;
    size_t total_bytes_ = 0;
    std::atomic<uint64_t> mutation_gen_{1};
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

} // namespace phollama
