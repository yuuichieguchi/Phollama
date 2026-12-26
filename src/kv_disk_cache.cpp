#include "phollama/kv_disk_cache.hpp"
#include "phollama/disk_cache_guard.hpp"
#include "phollama/nvme_kv_store.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <unordered_set>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace phollama {
namespace {

constexpr char kMagic[8] = {'P', 'H', 'K', 'V', '0', '0', '0', '1'};
constexpr uint32_t kFlagHybridRecurrent = 1u << 0;
constexpr uint32_t kFlagModularChunk = 1u << 1;
constexpr uint32_t kFlagKvzipCompressed = 1u << 2;

#pragma pack(push, 1)
struct RawHeader {
    char magic[8];
    uint64_t model_fingerprint;
    uint32_t n_tokens;
    uint32_t flags;
    uint64_t payload_size;
    uint64_t checksum;
};
#pragma pack(pop)
static_assert(sizeof(RawHeader) == 40, "RawHeader size mismatch");

int64_t steady_or_sys_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

size_t common_prefix_len(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

} // namespace

uint64_t KvDiskCache::fnv1a64_append(uint64_t seed, const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t KvDiskCache::compute_tokens_hash(const uint32_t* tokens, size_t n) {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    return fnv1a64_append(kFnvOffset, tokens, n * sizeof(uint32_t));
}

uint64_t KvDiskCache::compute_tokens_hash(const std::vector<uint32_t>& tokens) {
    return compute_tokens_hash(tokens.data(), tokens.size());
}

std::string KvDiskCache::default_cache_dir() {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg != nullptr && *xdg != '\0') {
        return (fs::path(xdg) / "phollama" / "kv").string();
    }
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home != nullptr && *home != '\0') {
        return (fs::path(home) / ".cache" / "phollama" / "kv").string();
    }
    return ".phollama_kv_cache";
}

KvDiskCache::KvDiskCache(std::string cache_dir, uint64_t model_fingerprint, size_t max_bytes)
    : cache_dir_(std::move(cache_dir)),
      model_fingerprint_(model_fingerprint),
      max_bytes_(max_bytes) {
    if (cache_dir_.empty()) {
        cache_dir_ = default_cache_dir();
    }
    std::error_code ec;
    fs::create_directories(cache_dir_, ec);
    scan_directory();
}

void KvDiskCache::scan_directory() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    all_files_.clear();
    modular_names_.clear();
    total_bytes_ = 0;

    std::error_code ec;
    if (!fs::exists(cache_dir_, ec)) {
        return;
    }

    for (const auto& dir_ent : fs::directory_iterator(cache_dir_, ec)) {
        if (!dir_ent.is_regular_file(ec)) {
            continue;
        }
        const fs::path& p = dir_ent.path();
        if (p.extension() != ".kvcache") {
            continue;
        }

        uint64_t fsize = dir_ent.file_size(ec);
        if (ec || fsize < sizeof(RawHeader)) {
            continue;
        }
        auto ftime = dir_ent.last_write_time(ec);
        int64_t mtime_ns = ec ? 0 : std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        ftime.time_since_epoch())
                                        .count();

        std::FILE* fp = std::fopen(p.string().c_str(), "rb");
        if (!fp) {
            continue;
        }

        RawHeader hdr{};
        bool ok_hdr = (std::fread(&hdr, sizeof(hdr), 1, fp) == 1) &&
                      (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) == 0);
        uint64_t expected_total = 0;
        if (ok_hdr) {
            expected_total = sizeof(RawHeader) +
                             static_cast<uint64_t>(hdr.n_tokens) * sizeof(uint32_t) +
                             hdr.payload_size;
            ok_hdr = (hdr.n_tokens > 0 && expected_total == fsize);
        }

        const std::string fname = p.filename().string();
        bool matches_model = ok_hdr && (hdr.model_fingerprint == model_fingerprint_);

        if (ok_hdr && matches_model) {
            DiskKvEntryMeta meta;
            meta.filename = fname;
            meta.file_bytes = fsize;
            meta.last_used_ns = mtime_ns;
            meta.is_hybrid_recurrent = (hdr.flags & kFlagHybridRecurrent) != 0;
            meta.is_modular_chunk = (hdr.flags & kFlagModularChunk) != 0;
            meta.is_kvzip_compressed = (hdr.flags & kFlagKvzipCompressed) != 0;
            meta.tokens.resize(hdr.n_tokens);
            if (std::fread(meta.tokens.data(), sizeof(uint32_t), hdr.n_tokens, fp) == hdr.n_tokens) {
                if (meta.is_modular_chunk) modular_names_.insert(fname);
                entries_.push_back(std::move(meta));
            } else {
                ok_hdr = false;
                matches_model = false;
            }
        }
        std::fclose(fp);

        if (!ok_hdr) {
            fs::remove(p, ec);
            continue;
        }

        all_files_.push_back({fname, fsize, mtime_ns, matches_model});
        total_bytes_ += static_cast<size_t>(fsize);
    }

    evict_if_needed_locked();
    mutation_gen_.fetch_add(1, std::memory_order_release);
}

void KvDiskCache::remove_file_locked(const std::string& filename) {
    const std::string target = filename;
    std::error_code ec;
    fs::remove(fs::path(cache_dir_) / target, ec);

    for (size_t i = 0; i < all_files_.size(); ++i) {
        if (all_files_[i].filename == target) {
            if (total_bytes_ >= all_files_[i].file_bytes) {
                total_bytes_ -= static_cast<size_t>(all_files_[i].file_bytes);
            } else {
                total_bytes_ = 0;
            }
            all_files_.erase(all_files_.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].filename == target) {
            entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }
    modular_names_.erase(target);
    mutation_gen_.fetch_add(1, std::memory_order_release);
}

void KvDiskCache::evict_if_needed_locked(const std::string& protect_filename) {
    if (max_bytes_ == 0) {
        while (!all_files_.empty()) {
            if (all_files_.size() == 1 && all_files_[0].filename == protect_filename) {
                break;
            }
            std::string victim = all_files_[0].filename == protect_filename ? all_files_[1].filename : all_files_[0].filename;
            remove_file_locked(victim);
        }
        return;
    }

    while (total_bytes_ > max_bytes_ && !all_files_.empty()) {
        size_t victim_idx = SIZE_MAX;
        for (size_t i = 0; i < all_files_.size(); ++i) {
            if (all_files_[i].filename == protect_filename) {
                continue;
            }
            if (victim_idx == SIZE_MAX || all_files_[i].last_used_ns < all_files_[victim_idx].last_used_ns) {
                victim_idx = i;
            }
        }
        if (victim_idx == SIZE_MAX) {
            break;
        }
        remove_file_locked(all_files_[victim_idx].filename);
    }
}

bool KvDiskCache::find_best_match(const std::vector<uint32_t>& prompt,
                                  bool allow_partial_trim,
                                  size_t min_tokens,
                                  DiskKvEntryMeta& out_entry,
                                  size_t& out_lcp) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (prompt.empty() || entries_.empty()) {
        out_lcp = 0;
        return false;
    }

    size_t best_lcp = 0;
    size_t best_idx = SIZE_MAX;

    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if (e.tokens.empty() || e.is_modular_chunk) {
            continue;
        }
        if (!allow_partial_trim) {
            if (e.tokens.size() >= prompt.size() || e.tokens.size() < min_tokens) {
                continue;
            }
            if (common_prefix_len(e.tokens, prompt) == e.tokens.size()) {
                if (e.tokens.size() > best_lcp) {
                    best_lcp = e.tokens.size();
                    best_idx = i;
                }
            }
        } else {
            size_t lcp = common_prefix_len(e.tokens, prompt);
            if (lcp == prompt.size() && lcp > 0) {
                --lcp;
            }
            if (lcp >= min_tokens && lcp > best_lcp) {
                best_lcp = lcp;
                best_idx = i;
            }
        }
    }

    if (best_idx == SIZE_MAX) {
        out_lcp = 0;
        return false;
    }

    out_entry = entries_[best_idx];
    out_lcp = best_lcp;
    return true;
}

bool KvDiskCache::has_exact_entry(const std::vector<uint32_t>& tokens) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& e : entries_) {
        if (!e.is_modular_chunk && e.tokens.size() == tokens.size() && e.tokens == tokens) {
            return true;
        }
    }
    return false;
}

bool KvDiskCache::load_payload(const std::string& filename,
                               std::vector<uint32_t>& out_tokens,
                               std::vector<uint8_t>& out_payload) {
    fs::path p = fs::path(cache_dir_) / filename;
    std::FILE* fp = std::fopen(p.string().c_str(), "rb");
    if (!fp) {
        std::lock_guard<std::mutex> lock(mutex_);
        remove_file_locked(filename);
        return false;
    }

    RawHeader hdr{};
    bool ok = (std::fread(&hdr, sizeof(hdr), 1, fp) == 1) &&
              (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) == 0) &&
              (hdr.model_fingerprint == model_fingerprint_) &&
              (hdr.n_tokens > 0);

    if (ok) {
        out_tokens.resize(hdr.n_tokens);
        ok = (std::fread(out_tokens.data(), sizeof(uint32_t), hdr.n_tokens, fp) == hdr.n_tokens);
    }
    if (ok) {
        out_payload.resize(static_cast<size_t>(hdr.payload_size));
        ok = (hdr.payload_size == 0 ||
              std::fread(out_payload.data(), 1, out_payload.size(), fp) == out_payload.size());
    }
    std::fclose(fp);

    if (ok) {
        constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
        uint64_t cksum = fnv1a64_append(kFnvOffset, out_tokens.data(), out_tokens.size() * sizeof(uint32_t));
        cksum = fnv1a64_append(cksum, out_payload.data(), out_payload.size());
        if (cksum != hdr.checksum) {
            ok = false;
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!ok) {
        out_tokens.clear();
        out_payload.clear();
        remove_file_locked(filename);
        return false;
    }

    const int64_t now_ns = steady_or_sys_now_ns();
    for (auto& e : entries_) {
        if (e.filename == filename) {
            e.last_used_ns = now_ns;
            break;
        }
    }
    for (auto& tf : all_files_) {
        if (tf.filename == filename) {
            tf.last_used_ns = now_ns;
            break;
        }
    }
    std::error_code ec;
    fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
    mutation_gen_.fetch_add(1, std::memory_order_release);
    return true;
}

bool KvDiskCache::save_entry(const std::vector<uint32_t>& tokens,
                             const std::vector<uint8_t>& payload,
                             bool is_hybrid_recurrent) {
    if (tokens.empty() || payload.empty() || max_bytes_ == 0) {
        return false;
    }

    const uint64_t tok_hash = compute_tokens_hash(tokens);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0')
        << std::setw(16) << model_fingerprint_ << "_"
        << std::setw(16) << tok_hash << "_"
        << std::dec << tokens.size() << ".kvcache";
    return save_with_flags(tokens, payload, is_hybrid_recurrent ? kFlagHybridRecurrent : 0u, oss.str());
}

bool KvDiskCache::save_kvzip_entry(const std::vector<uint32_t>& logical_tokens,
                                   const std::vector<uint8_t>& compressed_blob,
                                   uint32_t physical_cells) {
    if (logical_tokens.empty() || compressed_blob.empty() || max_bytes_ == 0) {
        return false;
    }
    const uint64_t tok_hash = compute_tokens_hash(logical_tokens);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0')
        << std::setw(16) << model_fingerprint_ << "_kvz_"
        << std::setw(16) << tok_hash << "_"
        << std::dec << logical_tokens.size() << ".kvcache";
    const std::vector<uint8_t> wrapped =
        encode_kvzip_footer(compressed_blob, static_cast<uint32_t>(logical_tokens.size()), physical_cells);
    return save_with_flags(logical_tokens, wrapped, kFlagKvzipCompressed, oss.str());
}

bool KvDiskCache::is_kvzip_compressed(const std::string& filename) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& e : entries_) {
        if (e.filename == filename) {
            return e.is_kvzip_compressed;
        }
    }
    return false;
}

bool KvDiskCache::save_with_flags(const std::vector<uint32_t>& tokens,
                                  const std::vector<uint8_t>& payload,
                                  uint32_t flags,
                                  const std::string& fname) {
    if (tokens.empty() || payload.empty() || max_bytes_ == 0) {
        return false;
    }
    const bool is_hybrid_recurrent = (flags & kFlagHybridRecurrent) != 0;
    const bool is_modular = (flags & kFlagModularChunk) != 0;
    const bool is_kvzip = (flags & kFlagKvzipCompressed) != 0;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].filename == fname && entries_[i].tokens == tokens) {
                entries_[i].last_used_ns = steady_or_sys_now_ns();
                for (auto& tf : all_files_) {
                    if (tf.filename == fname) {
                        tf.last_used_ns = entries_[i].last_used_ns;
                        break;
                    }
                }
                mutation_gen_.fetch_add(1, std::memory_order_release);
                return true;
            }
        }
    }

    const uint64_t total_file_bytes = sizeof(RawHeader) +
                                      static_cast<uint64_t>(tokens.size()) * sizeof(uint32_t) +
                                      static_cast<uint64_t>(payload.size());
    if (total_file_bytes > max_bytes_) {
        return false;
    }

    uint64_t free_b = 0;
    uint64_t reserve_b = 0;
    if (!check_runtime_disk_floor(cache_dir_, total_file_bytes, &free_b, &reserve_b)) {
        static std::atomic<bool> warned_kv_floor{false};
        if (!warned_kv_floor.exchange(true, std::memory_order_acq_rel)) {
            std::cerr << "[phollama] Disk Cache Alert: skipping persistent KV cache save in '"
                      << cache_dir_ << "' (free " << format_gib_human(free_b)
                      << " would drop below safety floor " << format_gib_human(reserve_b)
                      << "; adjust with `Phollama cache config --disk-reserve-gib`).\n";
        }
        return false;
    }

    RawHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.model_fingerprint = model_fingerprint_;
    hdr.n_tokens = static_cast<uint32_t>(tokens.size());
    hdr.flags = flags;
    hdr.payload_size = static_cast<uint64_t>(payload.size());
    {
        constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
        uint64_t cksum = fnv1a64_append(kFnvOffset, tokens.data(), tokens.size() * sizeof(uint32_t));
        hdr.checksum = fnv1a64_append(cksum, payload.data(), payload.size());
    }

    std::error_code ec;
    fs::create_directories(cache_dir_, ec);

    const fs::path final_path = fs::path(cache_dir_) / fname;
    std::ostringstream tmp_oss;
    tmp_oss << fname << ".tmp."
            << std::hash<std::thread::id>{}(std::this_thread::get_id()) << "."
            << steady_or_sys_now_ns();
    const fs::path tmp_path = fs::path(cache_dir_) / tmp_oss.str();

    std::FILE* fp = std::fopen(tmp_path.string().c_str(), "wb");
    if (!fp) {
        return false;
    }

    bool write_ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
                    (std::fwrite(tokens.data(), sizeof(uint32_t), tokens.size(), fp) == tokens.size()) &&
                    (std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size()) &&
                    (std::fflush(fp) == 0);
#if defined(__unix__) || defined(__APPLE__)
    if (write_ok) {
        ::fsync(fileno(fp));
    }
#endif
    if (std::fclose(fp) != 0) {
        write_ok = false;
    }

    if (!write_ok) {
        fs::remove(tmp_path, ec);
        return false;
    }

    fs::rename(tmp_path, final_path, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t now_ns = steady_or_sys_now_ns();
    for (size_t i = 0; i < all_files_.size(); ++i) {
        if (all_files_[i].filename == fname) {
            if (total_bytes_ >= all_files_[i].file_bytes) {
                total_bytes_ -= static_cast<size_t>(all_files_[i].file_bytes);
            } else {
                total_bytes_ = 0;
            }
            all_files_.erase(all_files_.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].filename == fname) {
            entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }

    {
        DiskKvEntryMeta meta;
        meta.filename = fname;
        meta.tokens = tokens;
        meta.file_bytes = total_file_bytes;
        meta.last_used_ns = now_ns;
        meta.is_hybrid_recurrent = is_hybrid_recurrent;
        meta.is_modular_chunk = is_modular;
        meta.is_kvzip_compressed = is_kvzip;
        entries_.push_back(std::move(meta));
    }
    if (is_modular) modular_names_.insert(fname);
    all_files_.push_back({fname, total_file_bytes, now_ns, true});
    total_bytes_ += static_cast<size_t>(total_file_bytes);

    evict_if_needed_locked(fname);
    mutation_gen_.fetch_add(1, std::memory_order_release);
    return true;
}

size_t KvDiskCache::entry_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

size_t KvDiskCache::total_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_bytes_;
}

std::vector<DiskKvEntryMeta> KvDiskCache::list_entries(size_t max_entries) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<DiskKvEntryMeta> out = entries_;
    std::sort(out.begin(), out.end(), [](const DiskKvEntryMeta& a, const DiskKvEntryMeta& b) {
        return a.last_used_ns > b.last_used_ns;
    });
    if (max_entries > 0 && out.size() > max_entries) {
        out.resize(max_entries);
    }
    return out;
}

namespace {
constexpr uint32_t kPhmtFooterMagic = 0x544D4850u; // 'PHMT' little-endian
constexpr size_t kPhmtFooterTailBytes = sizeof(uint64_t) * 2 + sizeof(uint32_t);
constexpr uint32_t kPhdfFooterMagic = 0x46444850u; // 'PHDF' little-endian
constexpr size_t kPhdfFooterTailBytes = sizeof(uint64_t) * 2 + sizeof(uint32_t);
} // namespace

std::vector<uint8_t> encode_disk_kv_with_dflash(const std::vector<uint8_t>& inner_payload,
                                                uint64_t dflash_kv_min_pos,
                                                const std::vector<uint8_t>& dflash_seq_blob) {
    const uint64_t df_bytes = static_cast<uint64_t>(dflash_seq_blob.size());
    std::vector<uint8_t> out;
    out.resize(inner_payload.size() + df_bytes + kPhdfFooterTailBytes);
    size_t off = 0;
    if (!inner_payload.empty()) {
        std::memcpy(out.data() + off, inner_payload.data(), inner_payload.size());
        off += inner_payload.size();
    }
    if (df_bytes > 0) {
        std::memcpy(out.data() + off, dflash_seq_blob.data(), static_cast<size_t>(df_bytes));
        off += static_cast<size_t>(df_bytes);
    }
    std::memcpy(out.data() + off, &dflash_kv_min_pos, sizeof(dflash_kv_min_pos));
    off += sizeof(dflash_kv_min_pos);
    std::memcpy(out.data() + off, &df_bytes, sizeof(df_bytes));
    off += sizeof(df_bytes);
    std::memcpy(out.data() + off, &kPhdfFooterMagic, sizeof(kPhdfFooterMagic));
    return out;
}

bool decode_disk_kv_with_dflash(const std::vector<uint8_t>& payload,
                                std::vector<uint8_t>& out_inner_payload,
                                uint64_t& out_dflash_kv_min_pos,
                                std::vector<uint8_t>& out_dflash_seq_blob,
                                bool& out_has_dflash) {
    out_has_dflash = false;
    out_dflash_kv_min_pos = 0;
    out_dflash_seq_blob.clear();
    if (payload.size() < kPhdfFooterTailBytes) {
        out_inner_payload = payload;
        return !payload.empty();
    }
    uint32_t magic = 0;
    std::memcpy(&magic, payload.data() + payload.size() - sizeof(uint32_t), sizeof(uint32_t));
    if (magic != kPhdfFooterMagic) {
        out_inner_payload = payload;
        return true;
    }
    uint64_t min_pos = 0;
    uint64_t df_bytes = 0;
    std::memcpy(&min_pos, payload.data() + payload.size() - kPhdfFooterTailBytes, sizeof(uint64_t));
    std::memcpy(&df_bytes, payload.data() + payload.size() - kPhdfFooterTailBytes + sizeof(uint64_t), sizeof(uint64_t));
    if (df_bytes > payload.size() - kPhdfFooterTailBytes) {
        return false;
    }
    const size_t inner_size = payload.size() - kPhdfFooterTailBytes - static_cast<size_t>(df_bytes);
    out_inner_payload.assign(payload.begin(), payload.begin() + static_cast<ptrdiff_t>(inner_size));
    out_dflash_seq_blob.assign(
        payload.begin() + static_cast<ptrdiff_t>(inner_size),
        payload.begin() + static_cast<ptrdiff_t>(inner_size + df_bytes));
    out_dflash_kv_min_pos = min_pos;
    out_has_dflash = true;
    return true;
}

std::vector<uint8_t> encode_disk_kv_with_mtp(const std::vector<uint8_t>& ctx_blob,
                                             const std::vector<float>& mtp_pending_h,
                                             const std::vector<uint8_t>& mtp_seq_blob) {
    const uint64_t pending_bytes = static_cast<uint64_t>(mtp_pending_h.size() * sizeof(float));
    const uint64_t mtp_blob_bytes = static_cast<uint64_t>(mtp_seq_blob.size());
    std::vector<uint8_t> out;
    out.resize(ctx_blob.size() + pending_bytes + mtp_blob_bytes + kPhmtFooterTailBytes);
    size_t off = 0;
    if (!ctx_blob.empty()) {
        std::memcpy(out.data() + off, ctx_blob.data(), ctx_blob.size());
        off += ctx_blob.size();
    }
    if (pending_bytes > 0) {
        std::memcpy(out.data() + off, mtp_pending_h.data(), static_cast<size_t>(pending_bytes));
        off += static_cast<size_t>(pending_bytes);
    }
    if (mtp_blob_bytes > 0) {
        std::memcpy(out.data() + off, mtp_seq_blob.data(), static_cast<size_t>(mtp_blob_bytes));
        off += static_cast<size_t>(mtp_blob_bytes);
    }
    std::memcpy(out.data() + off, &pending_bytes, sizeof(pending_bytes));
    off += sizeof(pending_bytes);
    std::memcpy(out.data() + off, &mtp_blob_bytes, sizeof(mtp_blob_bytes));
    off += sizeof(mtp_blob_bytes);
    std::memcpy(out.data() + off, &kPhmtFooterMagic, sizeof(kPhmtFooterMagic));
    return out;
}

bool decode_disk_kv_with_mtp(const std::vector<uint8_t>& payload,
                             std::vector<uint8_t>& out_ctx_blob,
                             std::vector<float>& out_mtp_pending_h,
                             std::vector<uint8_t>& out_mtp_seq_blob,
                             bool& out_has_mtp) {
    out_has_mtp = false;
    out_mtp_pending_h.clear();
    out_mtp_seq_blob.clear();
    if (payload.size() < kPhmtFooterTailBytes) {
        out_ctx_blob = payload;
        return !payload.empty();
    }
    uint32_t magic = 0;
    std::memcpy(&magic, payload.data() + payload.size() - sizeof(uint32_t), sizeof(uint32_t));
    if (magic != kPhmtFooterMagic) {
        out_ctx_blob = payload;
        return true;
    }
    uint64_t pending_bytes = 0;
    uint64_t mtp_blob_bytes = 0;
    std::memcpy(&pending_bytes, payload.data() + payload.size() - kPhmtFooterTailBytes, sizeof(uint64_t));
    std::memcpy(&mtp_blob_bytes, payload.data() + payload.size() - kPhmtFooterTailBytes + sizeof(uint64_t), sizeof(uint64_t));

    if ((pending_bytes % sizeof(float)) != 0 ||
        pending_bytes > payload.size() - kPhmtFooterTailBytes ||
        mtp_blob_bytes > payload.size() - kPhmtFooterTailBytes - pending_bytes) {
        return false;
    }
    const size_t ctx_size = payload.size() - kPhmtFooterTailBytes - static_cast<size_t>(pending_bytes) - static_cast<size_t>(mtp_blob_bytes);
    out_ctx_blob.assign(payload.begin(), payload.begin() + static_cast<ptrdiff_t>(ctx_size));
    out_mtp_pending_h.resize(static_cast<size_t>(pending_bytes / sizeof(float)));
    if (pending_bytes > 0) {
        std::memcpy(out_mtp_pending_h.data(), payload.data() + ctx_size, static_cast<size_t>(pending_bytes));
    }
    out_mtp_seq_blob.assign(
        payload.begin() + static_cast<ptrdiff_t>(ctx_size + pending_bytes),
        payload.begin() + static_cast<ptrdiff_t>(ctx_size + pending_bytes + mtp_blob_bytes));
    out_has_mtp = true;
    return true;
}

// ---------------------------------------------------------------------------
// F8: modular (non-prefix) KV chunks
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kPhcbFooterMagic = 0x42434850u; // 'PHCB' little-endian
constexpr size_t kPhcbFooterBytes = sizeof(uint32_t) + sizeof(uint16_t) + sizeof(uint16_t) + sizeof(uint32_t);
constexpr uint32_t kSeqStateMagic = 0xaf143cd8u;

inline uint64_t splitmix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::string modular_chunk_filename(uint64_t model_fingerprint, const uint32_t* toks, size_t len) {
    const uint64_t h = KvDiskCache::compute_tokens_hash(toks, len);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0')
        << std::setw(16) << model_fingerprint << "_mod_"
        << std::setw(16) << h << "_"
        << std::dec << len << ".kvcache";
    return oss.str();
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Squared L2 energy of one KV row (ggml types: 0 f32, 1 f16, 30 bf16, 8 q8_0, others byte-variance).
double row_energy(int32_t type, const uint8_t* p, size_t nbytes) {
    double e = 0.0;
    auto finite_sq = [&](float v) {
        if (std::isfinite(v)) e += static_cast<double>(v) * static_cast<double>(v);
    };
    if (type == 0) {
        for (size_t i = 0; i + 4 <= nbytes; i += 4) {
            float v;
            std::memcpy(&v, p + i, 4);
            finite_sq(v);
        }
    } else if (type == 1) {
        for (size_t i = 0; i + 2 <= nbytes; i += 2) {
            uint16_t h;
            std::memcpy(&h, p + i, 2);
            finite_sq(fp16_to_fp32(h));
        }
    } else if (type == 30) {
        for (size_t i = 0; i + 2 <= nbytes; i += 2) {
            uint16_t h;
            std::memcpy(&h, p + i, 2);
            const uint32_t bits = static_cast<uint32_t>(h) << 16;
            float v;
            std::memcpy(&v, &bits, 4);
            finite_sq(v);
        }
    } else if (type == 8) {
        for (size_t b = 0; b + 34 <= nbytes; b += 34) {
            uint16_t dh;
            std::memcpy(&dh, p + b, 2);
            const float d = fp16_to_fp32(dh);
            double s = 0.0;
            for (size_t j = 0; j < 32; ++j) {
                const int q = static_cast<int8_t>(p[b + 2 + j]);
                s += static_cast<double>(q) * static_cast<double>(q);
            }
            if (std::isfinite(d)) e += s * static_cast<double>(d) * static_cast<double>(d);
        }
    } else {
        for (size_t i = 0; i < nbytes; ++i) {
            const int c = static_cast<int>(p[i]) - 128;
            e += static_cast<double>(c * c);
        }
    }
    return e;
}

struct SeqBlob {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t cur = 0;
    bool ok = true;
    template <typename T>
    T rd() {
        T v{};
        if (!ok || cur + sizeof(T) > size) {
            ok = false;
            return v;
        }
        std::memcpy(&v, data + cur, sizeof(T));
        cur += sizeof(T);
        return v;
    }
    const uint8_t* skip(uint64_t n) {
        if (!ok || n > size - cur) {
            ok = false;
            return nullptr;
        }
        const uint8_t* p = data + cur;
        cur += static_cast<size_t>(n);
        return p;
    }
};

struct SeqCellMeta {
    int32_t pos = 0;
    uint8_t ext[12] = {0};
    int32_t seq_id = 0;
};

struct SeqKBlock {
    int32_t type = 0;
    uint64_t size_row = 0;
    const uint8_t* data = nullptr;
};

struct SeqVBlock {
    int32_t type = 0;
    bool trans = false;
    uint64_t size_row = 0;   // non-transposed
    uint32_t size_el = 0;    // transposed
    uint32_t n_embd_v = 0;   // transposed
    const uint8_t* data = nullptr;
};

struct SeqLayout {
    int32_t outer_seq_id = 0;
    uint32_t cell_count = 0;
    bool with_ext = false;
    std::vector<SeqCellMeta> meta;
    uint32_t v_trans = 0;
    uint32_t n_layer = 0;
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;
    std::vector<SeqKBlock> k;
    std::vector<SeqVBlock> v;
};

bool try_parse_seq_layout(const std::vector<uint8_t>& blob, bool with_ext, SeqLayout& L) {
    SeqBlob r;
    r.data = blob.data();
    r.size = blob.size();
    const uint32_t magic = r.rd<uint32_t>();
    if (!r.ok || magic != kSeqStateMagic) return false;
    L = SeqLayout{};
    L.with_ext = with_ext;
    L.outer_seq_id = r.rd<int32_t>();
    const uint32_t n_stream = r.rd<uint32_t>();
    L.cell_count = r.rd<uint32_t>();
    if (!r.ok || n_stream != 1u || L.cell_count == 0 || L.cell_count > (1u << 22)) return false;

    L.meta.resize(L.cell_count);
    for (uint32_t i = 0; i < L.cell_count; ++i) {
        SeqCellMeta& m = L.meta[i];
        m.pos = r.rd<int32_t>();
        const uint32_t n_seq_id = r.rd<uint32_t>();
        if (!r.ok || n_seq_id != 1u) return false;
        if (with_ext) {
            const uint8_t* e = r.skip(12);
            if (!e) return false;
            std::memcpy(m.ext, e, 12);
        }
        m.seq_id = r.rd<int32_t>();
        if (!r.ok || m.seq_id < 0) return false;
    }

    L.v_trans = r.rd<uint32_t>();
    L.n_layer = r.rd<uint32_t>();
    L.n_rot_k = r.rd<uint32_t>();
    L.n_rot_v = r.rd<uint32_t>();
    if (!r.ok || L.v_trans > 1u || L.n_layer == 0 || L.n_layer > 512u) return false;

    for (uint32_t l = 0; l < L.n_layer; ++l) {
        SeqKBlock kb;
        kb.type = r.rd<int32_t>();
        kb.size_row = r.rd<uint64_t>();
        if (!r.ok || kb.size_row == 0 || kb.size_row > (1ULL << 24)) return false;
        kb.data = r.skip(kb.size_row * static_cast<uint64_t>(L.cell_count));
        if (!kb.data) return false;
        L.k.push_back(kb);
    }
    while (r.cur < r.size && L.v.size() < L.n_layer) {
        SeqVBlock vb;
        vb.type = r.rd<int32_t>();
        vb.trans = (L.v_trans == 1u);
        if (!vb.trans) {
            vb.size_row = r.rd<uint64_t>();
            if (!r.ok || vb.size_row == 0 || vb.size_row > (1ULL << 24)) return false;
            vb.data = r.skip(vb.size_row * static_cast<uint64_t>(L.cell_count));
        } else {
            vb.size_el = r.rd<uint32_t>();
            vb.n_embd_v = r.rd<uint32_t>();
            if (!r.ok || vb.size_el == 0 || vb.size_el > 16 || vb.n_embd_v == 0 || vb.n_embd_v > (1u << 20)) return false;
            vb.data = r.skip(static_cast<uint64_t>(vb.n_embd_v) * L.cell_count * vb.size_el);
        }
        if (!vb.data) return false;
        L.v.push_back(vb);
    }
    return r.ok && r.cur == r.size;
}

template <typename T>
void put_raw(std::vector<uint8_t>& out, const T& v) {
    const size_t off = out.size();
    out.resize(off + sizeof(T));
    std::memcpy(out.data() + off, &v, sizeof(T));
}

void put_bytes(std::vector<uint8_t>& out, const uint8_t* p, size_t n) {
    if (n == 0) return;
    const size_t off = out.size();
    out.resize(off + n);
    std::memcpy(out.data() + off, p, n);
}

} // namespace

std::vector<TokenChunkSpan> segment_tokens_modular(const std::vector<uint32_t>& tokens,
                                                   const std::vector<uint32_t>& structural_break_tids,
                                                   size_t horizon,
                                                   size_t max_chunk_len) {
    std::vector<TokenChunkSpan> out;
    const size_t N = tokens.size();
    if (N == 0) return out;
    if (horizon == 0) horizon = 1;
    if (max_chunk_len < 64) max_chunk_len = 64;

    std::unordered_set<uint32_t> brk(structural_break_tids.begin(), structural_break_tids.end());
    std::vector<uint64_t> h(N);
    for (size_t i = 0; i < N; ++i) {
        uint64_t z = tokens[i];
        z = splitmix64(z ^ (static_cast<uint64_t>(i + 1 < N ? tokens[i + 1] : 0xFFFFFFFFu) << 17));
        z = splitmix64(z ^ (static_cast<uint64_t>(i + 2 < N ? tokens[i + 2] : 0xFFFFFFFFu) << 5));
        z = splitmix64(z ^ static_cast<uint64_t>(i + 3 < N ? tokens[i + 3] : 0xFFFFFFFFu));
        h[i] = z | 1ULL;
        if (i > 0 && brk.count(tokens[i - 1]) != 0) h[i] = 0;
    }

    std::vector<size_t> cuts;
    cuts.push_back(0);
    for (size_t i = horizon; i < N; ++i) {
        // A structural anchor (priority hash 0) wins every right window by definition (0 <= anything),
        // so its existence depends only on the left window. This keeps the last document of a prompt
        // cleanly separable from a short trailing question. Regular anchors still need a full window.
        const bool structural = (h[i] == 0);
        if (!structural && i + horizon >= N) continue;
        bool is_min = true;
        for (size_t j = i - horizon; j < i && is_min; ++j) {
            if (!(h[i] < h[j])) is_min = false;
        }
        if (!structural) {
            for (size_t j = i + 1; j <= i + horizon && is_min; ++j) {
                if (!(h[i] <= h[j])) is_min = false;
            }
        }
        if (is_min) cuts.push_back(i);
    }
    cuts.push_back(N);

    auto push_span = [&](size_t s, size_t e) {
        TokenChunkSpan sp;
        sp.start = s;
        sp.length = e - s;
        sp.hash = KvDiskCache::compute_tokens_hash(tokens.data() + s, e - s);
        out.push_back(sp);
    };
    for (size_t k = 0; k + 1 < cuts.size(); ++k) {
        size_t pos = cuts[k];
        const size_t e = cuts[k + 1];
        while (e - pos > max_chunk_len) {
            push_span(pos, pos + 256);
            pos += 256;
        }
        if (e > pos) push_span(pos, e);
    }
    return out;
}

bool slice_llama_seq_state_chunk(const std::vector<uint8_t>& full_seq_blob,
                                 uint32_t p_start,
                                 uint32_t p_end,
                                 std::vector<uint8_t>& out_chunk_blob,
                                 uint16_t* out_hkvd_offset,
                                 uint16_t* out_hkvd_len) {
    if (p_end <= p_start || full_seq_blob.size() < 16) return false;
    SeqLayout L;
    if (!try_parse_seq_layout(full_seq_blob, false, L) && !try_parse_seq_layout(full_seq_blob, true, L)) {
        return false;
    }

    std::vector<uint32_t> keep;
    for (uint32_t c = 0; c < L.cell_count; ++c) {
        const int32_t pos = L.meta[c].pos;
        if (pos >= 0 && static_cast<uint32_t>(pos) >= p_start && static_cast<uint32_t>(pos) < p_end) keep.push_back(c);
    }
    const size_t chunk_len = static_cast<size_t>(p_end - p_start);
    if (keep.size() != chunk_len) return false;
    std::sort(keep.begin(), keep.end(), [&](uint32_t a, uint32_t b) { return L.meta[a].pos < L.meta[b].pos; });
    for (size_t k = 0; k < chunk_len; ++k) {
        if (L.meta[keep[k]].pos != static_cast<int32_t>(p_start + k)) return false;
    }
    bool contiguous = true;
    for (size_t k = 1; k < chunk_len; ++k) {
        if (keep[k] != keep[k - 1] + 1) {
            contiguous = false;
            break;
        }
    }

    // HKVD window: contiguous span with the largest layer-0/1 KV energy.
    uint16_t hk_off = 0;
    uint16_t hk_len = 0;
    {
        std::vector<double> energy(chunk_len, 0.0);
        const size_t n_e = std::min<size_t>(2, L.k.size());
        for (size_t l = 0; l < n_e; ++l) {
            const SeqKBlock& kb = L.k[l];
            for (size_t k = 0; k < chunk_len; ++k) {
                energy[k] += row_energy(kb.type, kb.data + static_cast<size_t>(keep[k]) * kb.size_row,
                                        static_cast<size_t>(kb.size_row));
            }
        }
        for (size_t l = 0; l < std::min<size_t>(2, L.v.size()); ++l) {
            const SeqVBlock& vb = L.v[l];
            if (!vb.trans) {
                for (size_t k = 0; k < chunk_len; ++k) {
                    energy[k] += row_energy(vb.type, vb.data + static_cast<size_t>(keep[k]) * vb.size_row,
                                            static_cast<size_t>(vb.size_row));
                }
            } else if (vb.type == 0 || vb.type == 1 || vb.type == 30) {
                for (size_t k = 0; k < chunk_len; ++k) {
                    for (uint32_t j = 0; j < vb.n_embd_v; ++j) {
                        const size_t off = (static_cast<size_t>(j) * L.cell_count + keep[k]) * vb.size_el;
                        energy[k] += row_energy(vb.type, vb.data + off, vb.size_el);
                    }
                }
            }
        }
        const size_t W = std::clamp<size_t>(chunk_len / 16, 4, std::min<size_t>(24, chunk_len));
        if (chunk_len >= W && chunk_len > 0) {
            const size_t skip_front = std::min<size_t>(chunk_len / 4, chunk_len > W ? chunk_len - W : 0);
            double window = 0.0;
            for (size_t t = 0; t < W; ++t) window += energy[skip_front + t];
            double best = window;
            size_t best_off = skip_front;
            for (size_t off = skip_front + 1; off + W <= chunk_len; ++off) {
                window += energy[off + W - 1] - energy[off - 1];
                if (window > best) {
                    best = window;
                    best_off = off;
                }
            }
            hk_off = static_cast<uint16_t>(std::min<size_t>(best_off, 65535));
            hk_len = static_cast<uint16_t>(std::min<size_t>(W, 65535));
        }
    }

    std::vector<uint8_t> out;
    put_raw<uint32_t>(out, kSeqStateMagic);
    put_raw<int32_t>(out, L.outer_seq_id);
    put_raw<uint32_t>(out, 1u);
    put_raw<uint32_t>(out, static_cast<uint32_t>(chunk_len));
    for (size_t k = 0; k < chunk_len; ++k) {
        const SeqCellMeta& m = L.meta[keep[k]];
        put_raw<int32_t>(out, m.pos);
        put_raw<uint32_t>(out, 1u);
        if (L.with_ext) put_bytes(out, m.ext, 12);
        put_raw<int32_t>(out, m.seq_id);
    }
    put_raw<uint32_t>(out, L.v_trans);
    put_raw<uint32_t>(out, L.n_layer);
    put_raw<uint32_t>(out, L.n_rot_k);
    put_raw<uint32_t>(out, L.n_rot_v);
    for (const SeqKBlock& kb : L.k) {
        put_raw<int32_t>(out, kb.type);
        put_raw<uint64_t>(out, kb.size_row);
        if (contiguous) {
            put_bytes(out, kb.data + static_cast<size_t>(keep[0]) * kb.size_row, chunk_len * kb.size_row);
        } else {
            for (size_t k = 0; k < chunk_len; ++k) {
                put_bytes(out, kb.data + static_cast<size_t>(keep[k]) * kb.size_row, kb.size_row);
            }
        }
    }
    for (const SeqVBlock& vb : L.v) {
        put_raw<int32_t>(out, vb.type);
        if (!vb.trans) {
            put_raw<uint64_t>(out, vb.size_row);
            if (contiguous) {
                put_bytes(out, vb.data + static_cast<size_t>(keep[0]) * vb.size_row, chunk_len * vb.size_row);
            } else {
                for (size_t k = 0; k < chunk_len; ++k) {
                    put_bytes(out, vb.data + static_cast<size_t>(keep[k]) * vb.size_row, vb.size_row);
                }
            }
        } else {
            put_raw<uint32_t>(out, vb.size_el);
            put_raw<uint32_t>(out, vb.n_embd_v);
            for (uint32_t j = 0; j < vb.n_embd_v; ++j) {
                const uint8_t* col = vb.data + static_cast<size_t>(j) * L.cell_count * vb.size_el;
                if (contiguous) {
                    put_bytes(out, col + static_cast<size_t>(keep[0]) * vb.size_el, chunk_len * vb.size_el);
                } else {
                    for (size_t k = 0; k < chunk_len; ++k) {
                        put_bytes(out, col + static_cast<size_t>(keep[k]) * vb.size_el, vb.size_el);
                    }
                }
            }
        }
    }

    out_chunk_blob = std::move(out);
    if (out_hkvd_offset) *out_hkvd_offset = hk_off;
    if (out_hkvd_len) *out_hkvd_len = hk_len;
    return true;
}

std::vector<uint8_t> encode_modular_kv_chunk_blob(const std::vector<uint8_t>& chunk_seq_blob,
                                                  uint32_t orig_start_pos,
                                                  uint16_t hkvd_offset,
                                                  uint16_t hkvd_len) {
    std::vector<uint8_t> out;
    out.reserve(chunk_seq_blob.size() + kPhcbFooterBytes);
    out.insert(out.end(), chunk_seq_blob.begin(), chunk_seq_blob.end());
    put_raw<uint32_t>(out, orig_start_pos);
    put_raw<uint16_t>(out, hkvd_offset);
    put_raw<uint16_t>(out, hkvd_len);
    put_raw<uint32_t>(out, kPhcbFooterMagic);
    return out;
}

bool decode_modular_kv_chunk_blob(const std::vector<uint8_t>& payload,
                                  std::vector<uint8_t>& out_chunk_seq_blob,
                                  uint32_t& out_orig_start_pos,
                                  uint16_t& out_hkvd_offset,
                                  uint16_t& out_hkvd_len) {
    if (payload.size() <= kPhcbFooterBytes) return false;
    const uint8_t* tail = payload.data() + payload.size() - kPhcbFooterBytes;
    uint32_t orig = 0;
    uint16_t hoff = 0;
    uint16_t hlen = 0;
    uint32_t magic = 0;
    std::memcpy(&orig, tail, 4);
    std::memcpy(&hoff, tail + 4, 2);
    std::memcpy(&hlen, tail + 6, 2);
    std::memcpy(&magic, tail + 8, 4);
    if (magic != kPhcbFooterMagic) return false;
    out_chunk_seq_blob.assign(payload.begin(), payload.end() - static_cast<ptrdiff_t>(kPhcbFooterBytes));
    out_orig_start_pos = orig;
    out_hkvd_offset = hoff;
    out_hkvd_len = hlen;
    return true;
}

bool KvDiskCache::has_modular_chunk(const uint32_t* toks, size_t len) const {
    if (toks == nullptr || len == 0) return false;
    const std::string fname = modular_chunk_filename(model_fingerprint_, toks, len);
    std::lock_guard<std::mutex> lock(mutex_);
    return modular_names_.count(fname) > 0;
}

bool KvDiskCache::save_modular_chunk(const std::vector<uint32_t>& chunk_tokens,
                                     uint32_t orig_start_pos,
                                     uint16_t hkvd_offset,
                                     uint16_t hkvd_len,
                                     const std::vector<uint8_t>& chunk_seq_blob) {
    if (chunk_tokens.empty() || chunk_seq_blob.empty()) return false;
    const std::string fname = modular_chunk_filename(model_fingerprint_, chunk_tokens.data(), chunk_tokens.size());
    const std::vector<uint8_t> wrapped =
        encode_modular_kv_chunk_blob(chunk_seq_blob, orig_start_pos, hkvd_offset, hkvd_len);
    return save_with_flags(chunk_tokens, wrapped, kFlagModularChunk, fname);
}

bool KvDiskCache::load_modular_chunk(const uint32_t* toks,
                                     size_t len,
                                     uint32_t& out_orig_start_pos,
                                     uint16_t& out_hkvd_offset,
                                     uint16_t& out_hkvd_len,
                                     std::vector<uint8_t>& out_chunk_seq_blob) {
    if (!has_modular_chunk(toks, len)) return false;
    const std::string fname = modular_chunk_filename(model_fingerprint_, toks, len);
    std::vector<uint32_t> loaded_toks;
    std::vector<uint8_t> payload;
    if (!load_payload(fname, loaded_toks, payload)) return false;
    if (loaded_toks.size() != len || std::memcmp(loaded_toks.data(), toks, len * sizeof(uint32_t)) != 0) {
        return false;
    }
    return decode_modular_kv_chunk_blob(payload, out_chunk_seq_blob, out_orig_start_pos, out_hkvd_offset,
                                        out_hkvd_len);
}

ModularKvStore::ModularKvStore(size_t max_ram_bytes, KvDiskCache* disk)
    : max_ram_bytes_(max_ram_bytes), disk_(disk) {}

bool ModularKvStore::contains(const uint32_t* toks, size_t len) const {
    if (toks == nullptr || len == 0) return false;
    const uint64_t key = KvDiskCache::compute_tokens_hash(toks, len);
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            const auto& t = it->second->entry.tokens;
            if (t.size() == len && std::memcmp(t.data(), toks, len * sizeof(uint32_t)) == 0) return true;
        }
    }
    return disk_ != nullptr && disk_->has_modular_chunk(toks, len);
}

void ModularKvStore::evict_locked() {
    while (ram_bytes_ > max_ram_bytes_ && lru_.size() > 1) {
        Node& victim = lru_.back();
        const size_t b = victim.entry.tokens.size() * sizeof(uint32_t) + (victim.entry.blob ? victim.entry.blob->size() : 0);
        ram_bytes_ = (ram_bytes_ >= b) ? (ram_bytes_ - b) : 0;
        index_.erase(victim.key);
        lru_.pop_back();
    }
}

void ModularKvStore::put(const std::vector<uint32_t>& chunk_tokens,
                         uint32_t orig_start_pos,
                         uint16_t hkvd_offset,
                         uint16_t hkvd_len,
                         std::vector<uint8_t> chunk_seq_blob) {
    if (chunk_tokens.empty() || chunk_seq_blob.empty()) return;
    const uint64_t key = KvDiskCache::compute_tokens_hash(chunk_tokens);
    Node node;
    node.key = key;
    node.entry.tokens = chunk_tokens;
    node.entry.orig_start_pos = orig_start_pos;
    node.entry.hkvd_offset = hkvd_offset;
    node.entry.hkvd_len = hkvd_len;
    node.entry.blob = std::make_shared<const std::vector<uint8_t>>(std::move(chunk_seq_blob));
    const size_t bytes = node.entry.tokens.size() * sizeof(uint32_t) + node.entry.blob->size();
    if (bytes > max_ram_bytes_) return;

    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(key);
    if (it != index_.end()) {
        const size_t old_b = it->second->entry.tokens.size() * sizeof(uint32_t) +
                             (it->second->entry.blob ? it->second->entry.blob->size() : 0);
        ram_bytes_ = (ram_bytes_ >= old_b) ? (ram_bytes_ - old_b) : 0;
        lru_.erase(it->second);
        index_.erase(it);
    }
    lru_.push_front(std::move(node));
    index_[key] = lru_.begin();
    ram_bytes_ += bytes;
    evict_locked();
}

bool ModularKvStore::get(const uint32_t* toks, size_t len, Entry& out) {
    if (toks == nullptr || len == 0) return false;
    const uint64_t key = KvDiskCache::compute_tokens_hash(toks, len);
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            const auto& t = it->second->entry.tokens;
            if (t.size() == len && std::memcmp(t.data(), toks, len * sizeof(uint32_t)) == 0) {
                lru_.splice(lru_.begin(), lru_, it->second);
                out = it->second->entry;
                return true;
            }
        }
    }
    if (disk_ == nullptr) return false;
    uint32_t orig = 0;
    uint16_t hoff = 0;
    uint16_t hlen = 0;
    std::vector<uint8_t> blob;
    if (!disk_->load_modular_chunk(toks, len, orig, hoff, hlen, blob)) return false;
    std::vector<uint32_t> tvec(toks, toks + len);
    out.tokens = tvec;
    out.orig_start_pos = orig;
    out.hkvd_offset = hoff;
    out.hkvd_len = hlen;
    out.blob = std::make_shared<const std::vector<uint8_t>>(blob);
    put(tvec, orig, hoff, hlen, std::move(blob));
    return true;
}

void ModularKvStore::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    index_.clear();
    ram_bytes_ = 0;
}

size_t ModularKvStore::ram_entry_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_.size();
}

size_t ModularKvStore::ram_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ram_bytes_;
}

// ---------------------------------------------------------------------------
// F5: KVzip query-agnostic reconstruction KV cache compression
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kPhkzFooterMagic = 0x5A4B4850u; // 'PHKZ' little-endian
constexpr size_t kPhkzFooterBytes = sizeof(uint32_t) * 3;

void decode_kv_row_to_f32(int32_t type, const uint8_t* p, size_t nbytes, std::vector<float>& out) {
    out.clear();
    if (!p || nbytes == 0) return;
    if (type == 0) {
        const size_t n = nbytes / 4;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            float v = 0.0f;
            std::memcpy(&v, p + i * 4, 4);
            out[i] = std::isfinite(v) ? v : 0.0f;
        }
    } else if (type == 1) {
        const size_t n = nbytes / 2;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, p + i * 2, 2);
            const float v = fp16_to_fp32(h);
            out[i] = std::isfinite(v) ? v : 0.0f;
        }
    } else if (type == 30) {
        const size_t n = nbytes / 2;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, p + i * 2, 2);
            const uint32_t bits = static_cast<uint32_t>(h) << 16;
            float v = 0.0f;
            std::memcpy(&v, &bits, 4);
            out[i] = std::isfinite(v) ? v : 0.0f;
        }
    } else if (type == 8) {
        const size_t nb = nbytes / 34;
        out.reserve(nb * 32);
        for (size_t b = 0; b < nb; ++b) {
            uint16_t dh = 0;
            std::memcpy(&dh, p + b * 34, 2);
            const float d = fp16_to_fp32(dh);
            const float scale = std::isfinite(d) ? d : 0.0f;
            for (size_t j = 0; j < 32; ++j) {
                out.push_back(static_cast<float>(static_cast<int8_t>(p[b * 34 + 2 + j])) * scale);
            }
        }
    } else {
        out.resize(nbytes);
        for (size_t i = 0; i < nbytes; ++i) {
            out[i] = static_cast<float>(static_cast<int>(p[i]) - 128) / 128.0f;
        }
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

constexpr uint32_t kPhspMagic = 0x50534850u; // 'PHSP' little-endian
constexpr uint32_t kPhspVersion = 1u;

int64_t spill_now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

} // namespace

std::vector<uint8_t> encode_kvzip_footer(const std::vector<uint8_t>& compressed_blob,
                                         uint32_t logical_tokens,
                                         uint32_t physical_cells) {
    std::vector<uint8_t> out;
    out.reserve(compressed_blob.size() + kPhkzFooterBytes);
    out.insert(out.end(), compressed_blob.begin(), compressed_blob.end());
    put_raw<uint32_t>(out, logical_tokens);
    put_raw<uint32_t>(out, physical_cells);
    put_raw<uint32_t>(out, kPhkzFooterMagic);
    return out;
}

bool decode_kvzip_footer(const std::vector<uint8_t>& payload,
                         std::vector<uint8_t>& out_compressed_blob,
                         uint32_t& out_logical_tokens,
                         uint32_t& out_physical_cells,
                         bool& out_is_kvzip) {
    out_is_kvzip = false;
    out_logical_tokens = 0;
    out_physical_cells = 0;
    if (payload.size() <= kPhkzFooterBytes) {
        out_compressed_blob = payload;
        return !payload.empty();
    }
    const uint8_t* tail = payload.data() + payload.size() - kPhkzFooterBytes;
    uint32_t log_t = 0, phys_c = 0, magic = 0;
    std::memcpy(&log_t, tail, 4);
    std::memcpy(&phys_c, tail + 4, 4);
    std::memcpy(&magic, tail + 8, 4);
    if (magic != kPhkzFooterMagic) {
        out_compressed_blob = payload;
        return true;
    }
    if (phys_c == 0 || log_t == 0 || phys_c > log_t) {
        return false;
    }
    out_compressed_blob.assign(payload.begin(), payload.end() - static_cast<ptrdiff_t>(kPhkzFooterBytes));
    out_logical_tokens = log_t;
    out_physical_cells = phys_c;
    out_is_kvzip = true;
    return true;
}

bool score_kvzip_reconstruction_attention(
    const std::vector<uint8_t>& probe_seq_blob,
    uint32_t context_len,
    uint32_t instr_len,
    uint32_t recon_len,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    const std::vector<std::pair<uint32_t, std::vector<float>>>& captured_q_layers,
    std::vector<double>& io_context_scores,
    uint32_t chunk_start) {
    if (context_len == 0 || recon_len == 0 || n_head_q == 0 || n_head_kv == 0 ||
        (n_head_q % n_head_kv) != 0 || captured_q_layers.empty()) {
        return false;
    }
    SeqLayout L;
    if (!try_parse_seq_layout(probe_seq_blob, false, L) &&
        !try_parse_seq_layout(probe_seq_blob, true, L)) {
        return false;
    }

    const uint32_t total_needed = context_len + instr_len + recon_len;
    std::vector<int32_t> pos_to_cell(total_needed, -1);
    for (uint32_t c = 0; c < L.cell_count; ++c) {
        const int32_t p = L.meta[c].pos;
        if (p >= 0 && static_cast<uint32_t>(p) < total_needed) {
            pos_to_cell[static_cast<size_t>(p)] = static_cast<int32_t>(c);
        }
    }
    for (uint32_t i = 0; i < context_len; ++i) {
        if (pos_to_cell[i] < 0) return false;
    }

    if (io_context_scores.size() != context_len) {
        io_context_scores.assign(context_len, 0.0);
    }

    const uint32_t n_probe = instr_len + recon_len;
    const uint32_t gqa = n_head_q / n_head_kv;
    bool scored_any = false;
    std::vector<float> k_decoded;
    std::vector<float> logits;

    for (const auto& kv : captured_q_layers) {
        const uint32_t layer_id = kv.first;
        const std::vector<float>& q_buf = kv.second;
        if (layer_id >= L.k.size()) continue;
        if (q_buf.empty() || (q_buf.size() % (static_cast<size_t>(n_probe) * n_head_q)) != 0) {
            continue;
        }
        const size_t head_dim = q_buf.size() / (static_cast<size_t>(n_probe) * n_head_q);
        if (head_dim == 0) continue;
        const SeqKBlock& kb = L.k[layer_id];
        const size_t expected_k_elems = head_dim * n_head_kv;

        // Decode K rows for all valid positions [0, total_needed) once per layer.
        std::vector<float> k_all(static_cast<size_t>(total_needed) * expected_k_elems, 0.0f);
        std::vector<uint8_t> k_valid(total_needed, 0);
        bool k_ok = true;
        for (uint32_t p = 0; p < total_needed; ++p) {
            const int32_t c = pos_to_cell[p];
            if (c < 0) continue;
            decode_kv_row_to_f32(
                kb.type,
                kb.data + static_cast<size_t>(c) * kb.size_row,
                static_cast<size_t>(kb.size_row),
                k_decoded);
            if (k_decoded.size() < expected_k_elems) {
                k_ok = false;
                break;
            }
            std::memcpy(k_all.data() + static_cast<size_t>(p) * expected_k_elems,
                        k_decoded.data(),
                        expected_k_elems * sizeof(float));
            k_valid[p] = 1;
        }
        if (!k_ok) continue;

        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<double> layer_max(context_len, 0.0);
        logits.resize(total_needed);

        for (uint32_t m = instr_len; m < n_probe; ++m) {
            const uint32_t q_pos = context_len + m;
            if (q_pos >= total_needed) break;
            for (uint32_t hq = 0; hq < n_head_q; ++hq) {
                const uint32_t hkv = hq / gqa;
                const float* q_vec = q_buf.data() + (static_cast<size_t>(m) * n_head_q + hq) * head_dim;
                float z_max = -1e30f;
                for (uint32_t p = 0; p <= q_pos; ++p) {
                    if (!k_valid[p]) {
                        logits[p] = -1e30f;
                        continue;
                    }
                    const float* k_vec = k_all.data() +
                                         static_cast<size_t>(p) * expected_k_elems +
                                         static_cast<size_t>(hkv) * head_dim;
                    float dot = 0.0f;
                    for (size_t d = 0; d < head_dim; ++d) {
                        dot += q_vec[d] * k_vec[d];
                    }
                    const float z = dot * scale;
                    logits[p] = z;
                    if (z > z_max) z_max = z;
                }
                double denom = 0.0;
                for (uint32_t p = 0; p <= q_pos; ++p) {
                    if (!k_valid[p]) continue;
                    denom += std::exp(static_cast<double>(logits[p] - z_max));
                }
                if (denom <= 1e-30) continue;
                const double inv_denom = 1.0 / denom;
                const uint32_t target_idx = chunk_start + (m - instr_len) + 1u;
                const uint32_t causal_limit = std::min<uint32_t>(context_len, target_idx + 2u);
                for (uint32_t i = 0; i < causal_limit; ++i) {
                    const double a_i = std::exp(static_cast<double>(logits[i] - z_max)) * inv_denom;
                    if (a_i > layer_max[i]) layer_max[i] = a_i;
                }
            }
        }
        for (uint32_t i = 0; i < context_len; ++i) {
            io_context_scores[i] += layer_max[i];
        }
        scored_any = true;
    }
    return scored_any;
}

bool compress_llama_seq_state_kvzip(const std::vector<uint8_t>& full_seq_blob,
                                    uint32_t context_len,
                                    float retain_ratio,
                                    const std::vector<uint32_t>& protected_positions,
                                    std::vector<uint8_t>& out_compressed_blob,
                                    KvzipBlobStats* out_stats,
                                    uint32_t sink_tokens,
                                    uint32_t min_recent_tokens,
                                    const std::vector<double>* external_token_scores) {
    if (context_len == 0 || full_seq_blob.size() < 16) return false;
    SeqLayout L;
    if (!try_parse_seq_layout(full_seq_blob, false, L) && !try_parse_seq_layout(full_seq_blob, true, L)) {
        return false;
    }

    // Partition into context cells [0, context_len) and optional reconstruction-probe cells [context_len, inf).
    std::vector<uint32_t> ctx_cells;
    std::vector<uint32_t> probe_cells;
    ctx_cells.reserve(L.cell_count);
    for (uint32_t c = 0; c < L.cell_count; ++c) {
        const int32_t pos = L.meta[c].pos;
        if (pos < 0) continue;
        if (static_cast<uint32_t>(pos) < context_len) {
            ctx_cells.push_back(c);
        } else {
            probe_cells.push_back(c);
        }
    }
    if (ctx_cells.empty()) return false;

    std::sort(ctx_cells.begin(), ctx_cells.end(),
              [&](uint32_t a, uint32_t b) { return L.meta[a].pos < L.meta[b].pos; });
    // Reject duplicates or missing endpoints (pos == 0 and pos == context_len - 1 must exist).
    for (size_t i = 1; i < ctx_cells.size(); ++i) {
        if (L.meta[ctx_cells[i]].pos == L.meta[ctx_cells[i - 1]].pos) return false;
    }
    if (L.meta[ctx_cells.front()].pos != 0 ||
        static_cast<uint32_t>(L.meta[ctx_cells.back()].pos) != context_len - 1) {
        return false;
    }

    const size_t N = ctx_cells.size();
    const float clamped_ratio = std::clamp(retain_ratio, 0.05f, 1.0f);

    // Mandatory protection sets: attention sinks + recent tail + caller-specified anchors.
    std::vector<uint8_t> mandatory(N, 0);
    size_t mandatory_count = 0;
    auto mark_mandatory = [&](size_t idx) {
        if (idx < N && !mandatory[idx]) {
            mandatory[idx] = 1;
            ++mandatory_count;
        }
    };

    // Always protect prefix sink tokens.
    const uint32_t eff_sinks = std::min(sink_tokens, context_len);
    for (size_t i = 0; i < N; ++i) {
        if (static_cast<uint32_t>(L.meta[ctx_cells[i]].pos) < eff_sinks) {
            mark_mandatory(i);
        }
    }
    // Always protect recent tail window (strictly guarantees pos == context_len - 1 is kept).
    const uint32_t recent_win = std::clamp<uint32_t>(
        std::max<uint32_t>(min_recent_tokens, context_len / 12u), 1u, context_len);
    const uint32_t recent_start = context_len - recent_win;
    for (size_t i = 0; i < N; ++i) {
        if (static_cast<uint32_t>(L.meta[ctx_cells[i]].pos) >= recent_start) {
            mark_mandatory(i);
        }
    }

    const size_t raw_target = static_cast<size_t>(std::ceil(static_cast<double>(context_len) * clamped_ratio));
    const size_t budget_with_extra = std::max(raw_target, mandatory_count);

    // Caller-protected positions (turn boundaries), capped so they never starve factual content tokens.
    if (!protected_positions.empty()) {
        std::unordered_set<uint32_t> prot_set(protected_positions.begin(), protected_positions.end());
        const size_t max_prot_extra = std::max<size_t>(2u, raw_target / 10u);
        size_t prot_added = 0;
        for (size_t i = 0; i < N && mandatory_count < budget_with_extra && prot_added < max_prot_extra; ++i) {
            if (!mandatory[i] && prot_set.count(static_cast<uint32_t>(L.meta[ctx_cells[i]].pos)) != 0) {
                mark_mandatory(i);
                ++prot_added;
            }
        }
    }

    const size_t K = std::clamp(std::max(raw_target, mandatory_count), mandatory_count, N);

    // Representative mid-to-deep semantic/retrieval layers (skip Layer 0 when >= 4 layers exist).
    std::vector<size_t> rep_layers;
    if (L.n_layer >= 4) {
        const size_t cands[4] = {
            L.n_layer / 4,
            L.n_layer / 2,
            (3 * L.n_layer) / 4,
            std::min<size_t>(L.n_layer - 1, (7 * L.n_layer) / 8),
        };
        for (size_t c : cands) {
            if (rep_layers.empty() || rep_layers.back() != c) {
                rep_layers.push_back(c);
            }
        }
    } else if (L.n_layer > 0) {
        rep_layers.push_back(0);
        if (L.n_layer >= 3) rep_layers.push_back(L.n_layer / 2);
        if (L.n_layer >= 2) rep_layers.push_back(L.n_layer - 1);
    }

    std::vector<double> scores(N, 0.0);
    const bool use_ext_scores = (external_token_scores != nullptr && external_token_scores->size() == N);
    if (use_ext_scores) {
        scores = *external_token_scores;
    } else if (K < N && !rep_layers.empty()) {
        auto decode_v_cell = [&](const SeqVBlock& vb, uint32_t cell_idx, std::vector<float>& dst) -> bool {
            if (!vb.trans) {
                decode_kv_row_to_f32(
                    vb.type,
                    vb.data + static_cast<size_t>(cell_idx) * vb.size_row,
                    static_cast<size_t>(vb.size_row),
                    dst);
                return !dst.empty();
            }
            if (vb.type == 0 || vb.type == 1 || vb.type == 30) {
                const uint32_t step = std::max<uint32_t>(1u, vb.n_embd_v / 256u);
                const uint32_t d_use = (vb.n_embd_v + step - 1u) / step;
                dst.resize(d_use);
                for (uint32_t j = 0; j < d_use; ++j) {
                    const uint32_t col_idx = j * step;
                    const size_t off = (static_cast<size_t>(col_idx) * L.cell_count + cell_idx) * vb.size_el;
                    const uint8_t* p = vb.data + off;
                    float v = 0.0f;
                    if (vb.type == 0) {
                        std::memcpy(&v, p, 4);
                    } else if (vb.type == 1) {
                        uint16_t h = 0;
                        std::memcpy(&h, p, 2);
                        v = fp16_to_fp32(h);
                    } else {
                        uint16_t h = 0;
                        std::memcpy(&h, p, 2);
                        const uint32_t bits = static_cast<uint32_t>(h) << 16;
                        std::memcpy(&v, &bits, 4);
                    }
                    dst[j] = std::isfinite(v) ? v : 0.0f;
                }
                return !dst.empty();
            }
            return false;
        };

        std::vector<std::vector<float>> v_vecs(N);
        std::vector<std::vector<float>> probe_v(probe_cells.size());
        std::vector<std::vector<float>> k_vecs(N);

        for (size_t l : rep_layers) {
            const bool has_k = (l < L.k.size());
            const bool has_v = (l < L.v.size());
            double max_v_norm = 0.0;
            std::vector<double> v_norms(N, 0.0);
            bool v_decoded_ok = false;

            if (has_v) {
                const SeqVBlock& vb = L.v[l];
                v_decoded_ok = true;
                for (size_t i = 0; i < N; ++i) {
                    if (!decode_v_cell(vb, ctx_cells[i], v_vecs[i])) {
                        v_decoded_ok = false;
                        break;
                    }
                    double e = 0.0;
                    for (float x : v_vecs[i]) e += static_cast<double>(x) * static_cast<double>(x);
                    v_norms[i] = std::sqrt(e);
                    if (v_norms[i] > max_v_norm) max_v_norm = v_norms[i];
                }
                if (v_decoded_ok) {
                    for (size_t r = 0; r < probe_cells.size(); ++r) {
                        (void)decode_v_cell(vb, probe_cells[r], probe_v[r]);
                    }
                }
            }
            // Fallback to K vectors only if V cannot be decoded directly.
            if (!v_decoded_ok && has_k) {
                const SeqKBlock& kb = L.k[l];
                for (size_t i = 0; i < N; ++i) {
                    decode_kv_row_to_f32(
                        kb.type,
                        kb.data + static_cast<size_t>(ctx_cells[i]) * kb.size_row,
                        static_cast<size_t>(kb.size_row),
                        k_vecs[i]);
                }
            }

            // Compute RoPE-invariant K L2 norms (||R(p) k||_2 == ||k||_2) to bound rank-1 KV magnitude.
            double max_k_norm = 0.0;
            std::vector<double> k_norms(N, 0.0);
            if (has_k) {
                const SeqKBlock& kb = L.k[l];
                for (size_t i = 0; i < N; ++i) {
                    const double e = row_energy(
                        kb.type,
                        kb.data + static_cast<size_t>(ctx_cells[i]) * kb.size_row,
                        static_cast<size_t>(kb.size_row));
                    k_norms[i] = std::sqrt(e);
                    if (k_norms[i] > max_k_norm) max_k_norm = k_norms[i];
                }
            }
            const double inv_max_k = (max_k_norm > 1e-12) ? (1.0 / max_k_norm) : 1.0;

            // Compute document mean normalized Value vector (RoPE-free global centroid).
            std::vector<float> mean_v;
            if (v_decoded_ok && N > 0 && !v_vecs[0].empty()) {
                const size_t dim = v_vecs[0].size();
                mean_v.assign(dim, 0.0f);
                for (size_t i = 0; i < N; ++i) {
                    if (v_vecs[i].size() != dim || v_norms[i] <= 1e-12) continue;
                    const float inv_n = static_cast<float>(1.0 / v_norms[i]);
                    for (size_t d = 0; d < dim; ++d) {
                        mean_v[d] += v_vecs[i][d] * inv_n;
                    }
                }
                const float inv_cnt = 1.0f / static_cast<float>(N);
                for (float& x : mean_v) x *= inv_cnt;
            }
            const double inv_max_v = (max_v_norm > 1e-12) ? (1.0 / max_v_norm) : 0.0;

            for (size_t i = 0; i < N; ++i) {
                if (mandatory[i]) continue;
                if (v_decoded_ok) {
                    const double norm_v = v_norms[i] * inv_max_v;
                    const double norm_k = has_k ? (k_norms[i] * inv_max_k) : 1.0;
                    const double kv_rank1 = norm_k * norm_v;
                    const double global_rarity = mean_v.empty()
                                                     ? 0.0
                                                     : (1.0 - std::max(0.0, cosine_sim(v_vecs[i], mean_v)));
                    if (!probe_v.empty() && !probe_v[0].empty()) {
                        double recon_salience = 0.0;
                        for (size_t r = 0; r < probe_v.size(); ++r) {
                            const double cs = std::max(0.0, cosine_sim(v_vecs[i], probe_v[r]));
                            if (cs > recon_salience) recon_salience = cs;
                        }
                        scores[i] += 0.45 * kv_rank1 + 0.35 * global_rarity +
                                     0.10 * norm_v + 0.10 * recon_salience;
                    } else {
                        scores[i] += 0.50 * kv_rank1 + 0.40 * global_rarity +
                                     0.10 * norm_v;
                    }
                } else if (has_k) {
                    double max_nbr_sim = 0.0;
                    const size_t lo = (i > 3) ? (i - 3) : 0;
                    const size_t hi = std::min(N, i + 4);
                    for (size_t j = lo; j < hi; ++j) {
                        if (j == i) continue;
                        const double cs = std::max(0.0, cosine_sim(k_vecs[i], k_vecs[j]));
                        if (cs > max_nbr_sim) max_nbr_sim = cs;
                    }
                    scores[i] += (1.0 - max_nbr_sim);
                }
            }
        }
    }

    std::vector<uint32_t> keep;
    if (use_ext_scores) {
        // Atomic entity span scores preserve exact span rank across every sub-token.
        const std::vector<double>& attn_sm = scores;
        keep.reserve(K);
        std::vector<size_t> cands;
        cands.reserve(N - mandatory_count);
        for (size_t i = 0; i < N; ++i) {
            if (mandatory[i]) {
                keep.push_back(ctx_cells[i]);
            } else {
                cands.push_back(i);
            }
        }
        const size_t extra = (K > keep.size()) ? (K - keep.size()) : 0;
        if (extra > 0 && extra < cands.size()) {
            std::nth_element(
                cands.begin(),
                cands.begin() + static_cast<ptrdiff_t>(extra),
                cands.end(),
                [&](size_t a, size_t b) {
                    if (attn_sm[a] != attn_sm[b]) return attn_sm[a] > attn_sm[b];
                    return a < b;
                });
            cands.resize(extra);
        }
        for (size_t i = 0; i < std::min(extra, cands.size()); ++i) {
            keep.push_back(ctx_cells[cands[i]]);
        }
    } else {
        // Fallback salience scoring (for synthetic blobs without live Qcur reconstruction probe).
        std::vector<double> smoothed(N, 0.0);
        for (size_t i = 0; i < N; ++i) {
            if (mandatory[i]) {
                smoothed[i] = scores[i];
                continue;
            }
            double nb1 = 0.0, nb2 = 0.0;
            if (i > 0) nb1 = std::max(nb1, scores[i - 1]);
            if (i + 1 < N) nb1 = std::max(nb1, scores[i + 1]);
            if (i > 1) nb2 = std::max(nb2, scores[i - 2]);
            if (i + 2 < N) nb2 = std::max(nb2, scores[i + 2]);
            smoothed[i] = 0.65 * scores[i] + 0.25 * nb1 + 0.10 * nb2;
        }

        double doc_sum_smoothed = 0.0;
        size_t doc_cnt_smoothed = 0;
        for (size_t i = 0; i < N; ++i) {
            if (!mandatory[i]) {
                doc_sum_smoothed += smoothed[i];
                ++doc_cnt_smoothed;
            }
        }
        const double doc_mean_smoothed =
            (doc_cnt_smoothed > 0) ? (doc_sum_smoothed / static_cast<double>(doc_cnt_smoothed)) : 0.0;

        std::vector<uint8_t> kept = mandatory;
        size_t kept_count = mandatory_count;
        const size_t span_w = (N >= 160) ? 6u : ((N >= 64) ? 4u : 2u);
        while (kept_count < K) {
            size_t best_s = N;
            size_t best_w = 0;
            size_t best_run_hi = N;
            double best_mean = 0.0;
            double best_score = -1e300;
            size_t i = 0;
            while (i < N) {
                if (kept[i]) {
                    ++i;
                    continue;
                }
                const size_t run_lo = i;
                while (i < N && !kept[i]) {
                    ++i;
                }
                const size_t run_hi = i;
                const size_t w = std::min({span_w, run_hi - run_lo, K - kept_count});
                if (w == 0) continue;
                for (size_t s = run_lo; s + w <= run_hi; ++s) {
                    double sum_s = 0.0;
                    double max_s = -1e300;
                    for (size_t j = s; j < s + w; ++j) {
                        const double v = smoothed[j];
                        sum_s += v;
                        if (v > max_s) max_s = v;
                    }
                    const double mean_s = sum_s / static_cast<double>(w);
                    const double sc = 0.35 * max_s + 0.65 * mean_s;
                    if (sc > best_score) {
                        best_score = sc;
                        best_s = s;
                        best_w = w;
                        best_run_hi = run_hi;
                        best_mean = mean_s;
                    }
                }
            }
            if (best_s >= N || best_w == 0) break;
            for (size_t j = best_s; j < best_s + best_w; ++j) {
                kept[j] = 1;
                ++kept_count;
            }
            const double cont_thresh = std::max(doc_mean_smoothed, 0.60 * best_mean);
            size_t cur_end = best_s + best_w;
            size_t ext = 0;
            while (ext < 3u && cur_end < best_run_hi && kept_count < K && !kept[cur_end] &&
                   smoothed[cur_end] >= cont_thresh) {
                kept[cur_end] = 1;
                ++kept_count;
                ++cur_end;
                ++ext;
            }
        }
        keep.reserve(kept_count);
        for (size_t i = 0; i < N; ++i) {
            if (kept[i] != 0) {
                keep.push_back(ctx_cells[i]);
            }
        }
    }
    std::sort(keep.begin(), keep.end(),
              [&](uint32_t a, uint32_t b) { return L.meta[a].pos < L.meta[b].pos; });

    const size_t kept_len = keep.size();
    if (kept_len == 0) return false;

    std::vector<uint8_t> out;
    put_raw<uint32_t>(out, kSeqStateMagic);
    put_raw<int32_t>(out, L.outer_seq_id);
    put_raw<uint32_t>(out, 1u);
    put_raw<uint32_t>(out, static_cast<uint32_t>(kept_len));
    for (size_t k = 0; k < kept_len; ++k) {
        const SeqCellMeta& m = L.meta[keep[k]];
        put_raw<int32_t>(out, m.pos);
        put_raw<uint32_t>(out, 1u);
        if (L.with_ext) put_bytes(out, m.ext, 12);
        put_raw<int32_t>(out, m.seq_id);
    }
    put_raw<uint32_t>(out, L.v_trans);
    put_raw<uint32_t>(out, L.n_layer);
    put_raw<uint32_t>(out, L.n_rot_k);
    put_raw<uint32_t>(out, L.n_rot_v);
    for (const SeqKBlock& kb : L.k) {
        put_raw<int32_t>(out, kb.type);
        put_raw<uint64_t>(out, kb.size_row);
        for (size_t k = 0; k < kept_len; ++k) {
            put_bytes(out, kb.data + static_cast<size_t>(keep[k]) * kb.size_row, static_cast<size_t>(kb.size_row));
        }
    }
    for (const SeqVBlock& vb : L.v) {
        put_raw<int32_t>(out, vb.type);
        if (!vb.trans) {
            put_raw<uint64_t>(out, vb.size_row);
            for (size_t k = 0; k < kept_len; ++k) {
                put_bytes(out, vb.data + static_cast<size_t>(keep[k]) * vb.size_row, static_cast<size_t>(vb.size_row));
            }
        } else {
            put_raw<uint32_t>(out, vb.size_el);
            put_raw<uint32_t>(out, vb.n_embd_v);
            for (uint32_t j = 0; j < vb.n_embd_v; ++j) {
                const uint8_t* col = vb.data + static_cast<size_t>(j) * L.cell_count * vb.size_el;
                for (size_t k = 0; k < kept_len; ++k) {
                    put_bytes(out, col + static_cast<size_t>(keep[k]) * vb.size_el, vb.size_el);
                }
            }
        }
    }

    if (out_stats) {
        out_stats->original_cells = static_cast<uint32_t>(N);
        out_stats->kept_cells = static_cast<uint32_t>(kept_len);
        out_stats->bytes_before = full_seq_blob.size();
        out_stats->bytes_after = out.size();
    }
    out_compressed_blob = std::move(out);
    return true;
}

// ---------------------------------------------------------------------------
// Phase 3: Reversible KVzip (F5 extension) + 2-level hierarchical box recall
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kPhvkFooterMagic = 0x4B564850u; // 'PHVK' little-endian
constexpr size_t kPhvkFooterBytes = sizeof(uint32_t) * 3;

void encode_f32_to_kv_row(int32_t type, const float* src, size_t n, uint8_t* dst, size_t row_bytes) {
    std::memset(dst, 0, row_bytes);
    if (type == 0) {
        const size_t cnt = std::min(n, row_bytes / 4u);
        std::memcpy(dst, src, cnt * sizeof(float));
    } else if (type == 1) {
        const size_t cnt = std::min(n, row_bytes / 2u);
        for (size_t i = 0; i < cnt; ++i) {
            const uint16_t h = vkv_f32_to_f16(src[i]);
            std::memcpy(dst + i * 2u, &h, 2u);
        }
    } else if (type == 30) {
        const size_t cnt = std::min(n, row_bytes / 2u);
        for (size_t i = 0; i < cnt; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &src[i], 4u);
            const uint16_t bf = static_cast<uint16_t>(bits >> 16);
            std::memcpy(dst + i * 2u, &bf, 2u);
        }
    } else if (type == 8) {
        vkv_quantize_q8_0(src, n, dst);
    } else if (type == 2) {
        vkv_quantize_q4_0(src, n, dst);
    }
}

} // namespace

std::vector<uint8_t> encode_kvzip_vkv_footer(const std::vector<uint8_t>& payload,
                                             uint32_t vkv_seq_id,
                                             uint32_t cold_blocks) {
    std::vector<uint8_t> out;
    out.reserve(payload.size() + kPhvkFooterBytes);
    out.insert(out.end(), payload.begin(), payload.end());
    put_raw<uint32_t>(out, vkv_seq_id);
    put_raw<uint32_t>(out, cold_blocks);
    put_raw<uint32_t>(out, kPhvkFooterMagic);
    return out;
}

bool decode_kvzip_vkv_footer(const std::vector<uint8_t>& payload,
                             std::vector<uint8_t>& out_inner_payload,
                             uint32_t& out_vkv_seq_id,
                             uint32_t& out_cold_blocks,
                             bool& out_has_vkv) {
    out_has_vkv = false;
    out_vkv_seq_id = 0;
    out_cold_blocks = 0;
    if (payload.size() <= kPhvkFooterBytes) {
        out_inner_payload = payload;
        return !payload.empty();
    }
    const uint8_t* tail = payload.data() + payload.size() - kPhvkFooterBytes;
    uint32_t seq_id = 0, cblks = 0, magic = 0;
    std::memcpy(&seq_id, tail, 4);
    std::memcpy(&cblks, tail + 4, 4);
    std::memcpy(&magic, tail + 8, 4);
    if (magic != kPhvkFooterMagic) {
        out_inner_payload = payload;
        return true;
    }
    out_inner_payload.assign(payload.begin(), payload.end() - static_cast<ptrdiff_t>(kPhvkFooterBytes));
    out_vkv_seq_id = seq_id;
    out_cold_blocks = cblks;
    out_has_vkv = true;
    return true;
}

bool compress_llama_seq_state_kvzip_tiered(const std::vector<uint8_t>& full_seq_blob,
                                           uint32_t context_len,
                                           float retain_ratio,
                                           const std::vector<uint32_t>& protected_positions,
                                           std::vector<uint8_t>& out_compressed_blob,
                                           NvmeKvStore* cold_store,
                                           uint32_t vkv_seq_id,
                                           KvzipBlobStats* out_stats,
                                           uint32_t sink_tokens,
                                           uint32_t min_recent_tokens,
                                           const std::vector<double>* external_token_scores) {
    if (!compress_llama_seq_state_kvzip(full_seq_blob, context_len, retain_ratio,
                                        protected_positions, out_compressed_blob,
                                        out_stats, sink_tokens, min_recent_tokens,
                                        external_token_scores)) {
        return false;
    }
    if (!cold_store || !cold_store->is_open() ||
        cold_store->config().index_kind != VkvIndexKind::HierarchicalBox) {
        return true;
    }

    SeqLayout full_L, comp_L;
    if ((!try_parse_seq_layout(full_seq_blob, false, full_L) && !try_parse_seq_layout(full_seq_blob, true, full_L)) ||
        (!try_parse_seq_layout(out_compressed_blob, false, comp_L) && !try_parse_seq_layout(out_compressed_blob, true, comp_L))) {
        return true;
    }
    if (full_L.v_trans != 0) {
        // Non-transposed rows only for tiered demotion.
        return true;
    }

    std::unordered_set<int32_t> kept_pos;
    kept_pos.reserve(comp_L.cell_count);
    for (uint32_t c = 0; c < comp_L.cell_count; ++c) {
        kept_pos.insert(comp_L.meta[c].pos);
    }

    std::vector<uint32_t> evicted_cells;
    for (uint32_t c = 0; c < full_L.cell_count; ++c) {
        const int32_t pos = full_L.meta[c].pos;
        if (pos >= 0 && static_cast<uint32_t>(pos) < context_len && kept_pos.count(pos) == 0) {
            evicted_cells.push_back(c);
        }
    }
    if (evicted_cells.empty()) return true;

    std::sort(evicted_cells.begin(), evicted_cells.end(),
              [&](uint32_t a, uint32_t b) { return full_L.meta[a].pos < full_L.meta[b].pos; });

    const auto& vcfg = cold_store->config();
    const uint32_t B = vcfg.block_tokens;
    const uint32_t G = vcfg.n_head_kv;
    const uint32_t DK = vcfg.head_dim_k;
    const uint32_t DV = vcfg.head_dim_v;
    const uint32_t n_layers = std::min<uint32_t>(full_L.n_layer, vcfg.n_layers);

    cold_store->drop_sequence(vkv_seq_id);

    std::vector<float> k_blk(static_cast<size_t>(G) * B * DK, 0.0f);
    std::vector<float> v_blk(static_cast<size_t>(G) * B * DV, 0.0f);
    std::vector<int32_t> p_blk(B, -1);
    std::vector<float> row_k, row_v;

    uint32_t demoted_blocks = 0;
    for (uint32_t il = 0; il < n_layers; ++il) {
        const SeqKBlock& kb = full_L.k[il];
        const SeqVBlock& vb = full_L.v[il];
        for (size_t base = 0; base < evicted_cells.size(); base += B) {
            const uint32_t n_val = static_cast<uint32_t>(std::min<size_t>(B, evicted_cells.size() - base));
            std::fill(k_blk.begin(), k_blk.end(), 0.0f);
            std::fill(v_blk.begin(), v_blk.end(), 0.0f);
            std::fill(p_blk.begin(), p_blk.end(), -1);
            const int32_t start_pos = full_L.meta[evicted_cells[base]].pos;

            for (uint32_t t = 0; t < n_val; ++t) {
                const uint32_t cell = evicted_cells[base + t];
                p_blk[t] = full_L.meta[cell].pos;
                decode_kv_row_to_f32(kb.type, kb.data + static_cast<size_t>(cell) * kb.size_row,
                                     static_cast<size_t>(kb.size_row), row_k);
                decode_kv_row_to_f32(vb.type, vb.data + static_cast<size_t>(cell) * vb.size_row,
                                     static_cast<size_t>(vb.size_row), row_v);
                for (uint32_t g = 0; g < G; ++g) {
                    const size_t k_src_off = static_cast<size_t>(g) * DK;
                    if (k_src_off + DK <= row_k.size()) {
                        std::memcpy(k_blk.data() + (static_cast<size_t>(g) * B + t) * DK,
                                    row_k.data() + k_src_off, DK * sizeof(float));
                    }
                    const size_t v_src_off = static_cast<size_t>(g) * DV;
                    if (v_src_off + DV <= row_v.size()) {
                        std::memcpy(v_blk.data() + (static_cast<size_t>(g) * B + t) * DV,
                                    row_v.data() + v_src_off, DV * sizeof(float));
                    }
                }
            }
            if (cold_store->append_block_f32(vkv_seq_id, il, start_pos, n_val,
                                             k_blk.data(), v_blk.data(), nullptr, p_blk.data(), nullptr)) {
                ++demoted_blocks;
            }
        }
    }

    if (out_stats) {
        out_stats->demoted_cells = static_cast<uint32_t>(evicted_cells.size());
        out_stats->demoted_blocks = demoted_blocks;
    }
    return true;
}

bool recall_cold_kv_blocks_for_query(const std::vector<uint8_t>& compressed_blob,
                                     NvmeKvStore& cold_store,
                                     uint32_t vkv_seq_id,
                                     const std::vector<VkvQueryGroup>& queries,
                                     uint32_t top_superboxes,
                                     uint32_t top_leaf_boxes,
                                     uint32_t max_recalled_cells,
                                     std::vector<uint8_t>& out_merged_blob,
                                     KvzipRecallStats* out_stats) {
    const auto t0 = std::chrono::steady_clock::now();
    out_merged_blob = compressed_blob;
    if (queries.empty() || max_recalled_cells == 0 || !cold_store.is_open() ||
        cold_store.config().index_kind != VkvIndexKind::HierarchicalBox) {
        return true;
    }

    SeqLayout comp_L;
    if ((!try_parse_seq_layout(compressed_blob, false, comp_L) &&
         !try_parse_seq_layout(compressed_blob, true, comp_L)) ||
        comp_L.v_trans != 0) {
        return false;
    }
    const auto& vcfg = cold_store.config();
    const uint32_t B = vcfg.block_tokens;
    const uint32_t G = vcfg.n_head_kv;
    const uint32_t DK = vcfg.head_dim_k;
    const uint32_t DV = vcfg.head_dim_v;
    const uint32_t n_layers = comp_L.n_layer;

    std::unordered_set<int32_t> existing_pos;
    existing_pos.reserve(comp_L.cell_count);
    for (uint32_t c = 0; c < comp_L.cell_count; ++c) existing_pos.insert(comp_L.meta[c].pos);

    // Stage 1 & 2: Collect top candidate leaf blocks per query and score exact dot products.
    // Because llama_state_seq stores aligned cell positions across all layers, score candidate
    // positions by their best dot product across all supplied query groups, then expand [-1..+1].
    std::unordered_map<int32_t, float> pos_score;
    uint32_t total_cand_blocks = 0;

    for (const auto& qg : queries) {
        if (qg.n_q == 0 || qg.layer >= n_layers || qg.kv_group >= G ||
            qg.q_vecs.size() < static_cast<size_t>(qg.n_q) * DK) {
            continue;
        }
        std::vector<uint64_t> cand_pids;
        if (!cold_store.query_hierarchical_box(vkv_seq_id, qg.layer, qg.kv_group,
                                               qg.q_vecs.data(), qg.n_q,
                                               top_superboxes, top_leaf_boxes, cand_pids)) {
            continue;
        }
        total_cand_blocks += static_cast<uint32_t>(cand_pids.size());
        if (cand_pids.empty()) continue;

        std::vector<VkvDecodedBlock> decoded;
        if (!cold_store.read_blocks_f32(cand_pids, decoded)) continue;

        for (const auto& blk : decoded) {
            for (uint32_t t = 0; t < blk.n_valid; ++t) {
                const int32_t pos = (t < blk.token_pos.size()) ? blk.token_pos[t] : (blk.start_pos + static_cast<int32_t>(t));
                if (pos < 0) continue;
                const float* kv = blk.k_f32.data() + (static_cast<size_t>(qg.kv_group) * B + t) * DK;
                float best_dot = -1e30f;
                for (uint32_t qi = 0; qi < qg.n_q; ++qi) {
                    const float* qv = qg.q_vecs.data() + static_cast<size_t>(qi) * DK;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < DK; ++d) dot += qv[d] * kv[d];
                    if (dot > best_dot) best_dot = dot;
                }
                auto it = pos_score.find(pos);
                if (it == pos_score.end() || best_dot > it->second) {
                    pos_score[pos] = best_dot;
                }
            }
        }
    }

    if (pos_score.empty()) {
        if (out_stats) {
            out_stats->candidate_blocks = total_cand_blocks;
            out_stats->elapsed_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        }
        return true;
    }

    // Rank scored positions and expand [-1..+1] neighbors for multi-token value spans.
    std::vector<std::pair<float, int32_t>> ranked;
    ranked.reserve(pos_score.size());
    for (const auto& kv : pos_score) ranked.emplace_back(kv.second, kv.first);
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::unordered_set<int32_t> want_pos;
    uint32_t skipped_dup = 0;
    for (const auto& sc_p : ranked) {
        if (want_pos.size() >= max_recalled_cells) break;
        for (int32_t dp = -1; dp <= 1 && want_pos.size() < max_recalled_cells; ++dp) {
            const int32_t p = sc_p.second + dp;
            if (p < 0) continue;
            if (existing_pos.count(p) != 0) {
                ++skipped_dup;
                continue;
            }
            want_pos.insert(p);
        }
    }
    if (want_pos.empty()) {
        if (out_stats) {
            out_stats->candidate_blocks = total_cand_blocks;
            out_stats->skipped_duplicate_pos = skipped_dup;
            out_stats->elapsed_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        }
        return true;
    }

    // Fetch exact K/V rows for wanted positions across all layers from cold_store.
    std::vector<int32_t> recall_pos_sorted(want_pos.begin(), want_pos.end());
    std::sort(recall_pos_sorted.begin(), recall_pos_sorted.end());
    std::unordered_map<int32_t, size_t> pos_to_ridx;
    for (size_t i = 0; i < recall_pos_sorted.size(); ++i) pos_to_ridx[recall_pos_sorted[i]] = i;

    const size_t n_rec = recall_pos_sorted.size();
    std::vector<std::vector<uint8_t>> rec_k_bytes(n_layers);
    std::vector<std::vector<uint8_t>> rec_v_bytes(n_layers);
    std::vector<float> tmp_k(static_cast<size_t>(G) * DK);
    std::vector<float> tmp_v(static_cast<size_t>(G) * DV);

    for (uint32_t il = 0; il < n_layers; ++il) {
        const SeqKBlock& kb = comp_L.k[il];
        const SeqVBlock& vb = comp_L.v[il];
        rec_k_bytes[il].assign(n_rec * static_cast<size_t>(kb.size_row), 0);
        rec_v_bytes[il].assign(n_rec * static_cast<size_t>(vb.size_row), 0);

        const auto layer_pids = cold_store.sequence_physical_blocks(vkv_seq_id, il);
        std::vector<uint64_t> need_pids;
        for (uint64_t pid : layer_pids) {
            VkvBlockMeta meta;
            if (!cold_store.get_block_meta(pid, meta)) continue;
            bool hit = false;
            for (int32_t tp : meta.token_pos) {
                if (want_pos.count(tp) != 0) { hit = true; break; }
            }
            if (hit) need_pids.push_back(pid);
        }
        std::vector<VkvDecodedBlock> decoded;
        if (!cold_store.read_blocks_f32(need_pids, decoded)) continue;
        for (const auto& blk : decoded) {
            for (uint32_t t = 0; t < blk.n_valid; ++t) {
                const int32_t tp = (t < blk.token_pos.size()) ? blk.token_pos[t] : (blk.start_pos + static_cast<int32_t>(t));
                auto pit = pos_to_ridx.find(tp);
                if (pit == pos_to_ridx.end()) continue;
                const size_t ridx = pit->second;
                for (uint32_t g = 0; g < G; ++g) {
                    std::memcpy(tmp_k.data() + static_cast<size_t>(g) * DK,
                                blk.k_f32.data() + (static_cast<size_t>(g) * B + t) * DK,
                                DK * sizeof(float));
                    std::memcpy(tmp_v.data() + static_cast<size_t>(g) * DV,
                                blk.v_f32.data() + (static_cast<size_t>(g) * B + t) * DV,
                                DV * sizeof(float));
                }
                encode_f32_to_kv_row(kb.type, tmp_k.data(), tmp_k.size(),
                                     rec_k_bytes[il].data() + ridx * static_cast<size_t>(kb.size_row),
                                     static_cast<size_t>(kb.size_row));
                encode_f32_to_kv_row(vb.type, tmp_v.data(), tmp_v.size(),
                                     rec_v_bytes[il].data() + ridx * static_cast<size_t>(vb.size_row),
                                     static_cast<size_t>(vb.size_row));
            }
        }
    }

    // Merge existing compressed cells + recalled cold cells sorted strictly by pos (Invariant I1).
    struct MergeRef {
        int32_t pos = 0;
        bool from_recall = false;
        size_t idx = 0;
    };
    std::vector<MergeRef> merged;
    merged.reserve(comp_L.cell_count + n_rec);
    for (uint32_t c = 0; c < comp_L.cell_count; ++c) merged.push_back({comp_L.meta[c].pos, false, c});
    for (size_t i = 0; i < n_rec; ++i) merged.push_back({recall_pos_sorted[i], true, i});
    std::sort(merged.begin(), merged.end(), [](const MergeRef& a, const MergeRef& b) {
        return a.pos < b.pos;
    });

    std::vector<uint8_t> out;
    put_raw<uint32_t>(out, kSeqStateMagic);
    put_raw<int32_t>(out, comp_L.outer_seq_id);
    put_raw<uint32_t>(out, 1u);
    put_raw<uint32_t>(out, static_cast<uint32_t>(merged.size()));
    for (const auto& mref : merged) {
        put_raw<int32_t>(out, mref.pos);
        put_raw<uint32_t>(out, 1u);
        if (comp_L.with_ext) {
            if (!mref.from_recall) {
                put_bytes(out, comp_L.meta[mref.idx].ext, 12);
            } else {
                const uint8_t z[12] = {};
                put_bytes(out, z, 12);
            }
        }
        put_raw<int32_t>(out, comp_L.outer_seq_id);
    }
    put_raw<uint32_t>(out, comp_L.v_trans);
    put_raw<uint32_t>(out, comp_L.n_layer);
    put_raw<uint32_t>(out, comp_L.n_rot_k);
    put_raw<uint32_t>(out, comp_L.n_rot_v);
    for (uint32_t il = 0; il < n_layers; ++il) {
        const SeqKBlock& kb = comp_L.k[il];
        put_raw<int32_t>(out, kb.type);
        put_raw<uint64_t>(out, kb.size_row);
        for (const auto& mref : merged) {
            const uint8_t* src = mref.from_recall
                                     ? (rec_k_bytes[il].data() + mref.idx * static_cast<size_t>(kb.size_row))
                                     : (kb.data + mref.idx * static_cast<size_t>(kb.size_row));
            put_bytes(out, src, static_cast<size_t>(kb.size_row));
        }
    }
    for (uint32_t il = 0; il < n_layers; ++il) {
        const SeqVBlock& vb = comp_L.v[il];
        put_raw<int32_t>(out, vb.type);
        put_raw<uint64_t>(out, vb.size_row);
        for (const auto& mref : merged) {
            const uint8_t* src = mref.from_recall
                                     ? (rec_v_bytes[il].data() + mref.idx * static_cast<size_t>(vb.size_row))
                                     : (vb.data + mref.idx * static_cast<size_t>(vb.size_row));
            put_bytes(out, src, static_cast<size_t>(vb.size_row));
        }
    }

    out_merged_blob = std::move(out);
    if (out_stats) {
        out_stats->candidate_blocks = total_cand_blocks;
        out_stats->recalled_cells = static_cast<uint32_t>(n_rec);
        out_stats->skipped_duplicate_pos = skipped_dup;
        out_stats->elapsed_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return true;
}

// ---------------------------------------------------------------------------
// Active long-context KV / session spill store ('PHSP' v1).
// ---------------------------------------------------------------------------

KvSpillStore::KvSpillStore(std::string dir, uint64_t model_fingerprint, size_t max_bytes)
    : dir_(std::move(dir)), model_fingerprint_(model_fingerprint), max_bytes_(max_bytes) {
    if (!dir_.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        scan_dir();
    }
}

void KvSpillStore::scan_dir() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    total_bytes_ = 0;
    if (dir_.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(dir_, ec)) return;
    for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
        if (ec || !de.is_regular_file()) continue;
        if (de.path().extension() != ".kvspill") continue;
        std::ifstream ifs(de.path(), std::ios::binary);
        if (!ifs) continue;
        uint32_t magic = 0, ver = 0, flags = 0;
        uint64_t fp = 0, thash = 0, ntok = 0, blen = 0;
        ifs.read(reinterpret_cast<char*>(&magic), 4);
        ifs.read(reinterpret_cast<char*>(&ver), 4);
        ifs.read(reinterpret_cast<char*>(&flags), 4);
        ifs.read(reinterpret_cast<char*>(&fp), 8);
        ifs.read(reinterpret_cast<char*>(&thash), 8);
        ifs.read(reinterpret_cast<char*>(&ntok), 8);
        ifs.read(reinterpret_cast<char*>(&blen), 8);
        (void)flags;
        (void)blen;
        if (!ifs || magic != kPhspMagic || ver != kPhspVersion || fp != model_fingerprint_) continue;
        if (ntok == 0 || ntok > 1048576ULL) continue;
        SpillMeta m;
        m.filename = de.path().filename().string();
        m.token_hash = thash;
        m.tokens.resize(static_cast<size_t>(ntok));
        if (!ifs.read(reinterpret_cast<char*>(m.tokens.data()), static_cast<std::streamsize>(ntok * sizeof(uint32_t)))) {
            continue;
        }
        m.file_bytes = static_cast<uint64_t>(de.file_size(ec));
        m.last_used_ns = spill_now_ns();
        total_bytes_ += static_cast<size_t>(m.file_bytes);
        entries_.push_back(std::move(m));
    }
}

void KvSpillStore::evict_if_needed_locked(const std::string& protect_name) {
    if (max_bytes_ == 0) return;
    while (total_bytes_ > max_bytes_ && !entries_.empty()) {
        size_t victim = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].filename == protect_name) continue;
            if (victim == entries_.size() || entries_[i].last_used_ns < entries_[victim].last_used_ns) {
                victim = i;
            }
        }
        if (victim == entries_.size()) break;
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(dir_) / entries_[victim].filename, ec);
        const size_t fb = static_cast<size_t>(entries_[victim].file_bytes);
        total_bytes_ = (total_bytes_ >= fb) ? (total_bytes_ - fb) : 0;
        entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
    }
}

bool KvSpillStore::save_session(const std::vector<uint32_t>& tokens,
                                const std::vector<uint8_t>& blob,
                                bool is_hybrid_recurrent) {
    if (dir_.empty() || tokens.empty() || blob.empty()) return false;
    const uint64_t thash = KvDiskCache::compute_tokens_hash(tokens);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "spill_%016llx_%016llx_%zu.kvspill",
                  static_cast<unsigned long long>(model_fingerprint_),
                  static_cast<unsigned long long>(thash),
                  tokens.size());
    std::filesystem::path final_path = std::filesystem::path(dir_) / fname;
    std::filesystem::path tmp_path = final_path.string() + ".tmp";

    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        uint32_t magic = kPhspMagic;
        uint32_t ver = kPhspVersion;
        uint32_t flags = is_hybrid_recurrent ? 1u : 0u;
        uint64_t fp = model_fingerprint_;
        uint64_t ntok = tokens.size();
        uint64_t blen = blob.size();
        ofs.write(reinterpret_cast<const char*>(&magic), 4);
        ofs.write(reinterpret_cast<const char*>(&ver), 4);
        ofs.write(reinterpret_cast<const char*>(&flags), 4);
        ofs.write(reinterpret_cast<const char*>(&fp), 8);
        ofs.write(reinterpret_cast<const char*>(&thash), 8);
        ofs.write(reinterpret_cast<const char*>(&ntok), 8);
        ofs.write(reinterpret_cast<const char*>(&blen), 8);
        ofs.write(reinterpret_cast<const char*>(tokens.data()), static_cast<std::streamsize>(ntok * sizeof(uint32_t)));
        ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blen));
        ofs.flush();
        if (!ofs) return false;
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(final_path, ec));
    bool updated = false;
    for (auto& e : entries_) {
        if (e.filename == fname) {
            total_bytes_ = (total_bytes_ >= e.file_bytes) ? (total_bytes_ - static_cast<size_t>(e.file_bytes)) : 0;
            e.file_bytes = fsz;
            e.last_used_ns = spill_now_ns();
            total_bytes_ += static_cast<size_t>(fsz);
            updated = true;
            break;
        }
    }
    if (!updated) {
        SpillMeta m;
        m.filename = fname;
        m.token_hash = thash;
        m.tokens = tokens;
        m.file_bytes = fsz;
        m.last_used_ns = spill_now_ns();
        total_bytes_ += static_cast<size_t>(fsz);
        entries_.push_back(std::move(m));
    }
    evict_if_needed_locked(fname);
    return true;
}

bool KvSpillStore::find_best_match(const std::vector<uint32_t>& prompt,
                                   size_t min_tokens,
                                   SpillMeta& out_meta,
                                   size_t& out_lcp) const {
    out_lcp = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    bool found = false;
    for (const auto& e : entries_) {
        const size_t lim = std::min(prompt.size(), e.tokens.size());
        size_t lcp = 0;
        while (lcp < lim && prompt[lcp] == e.tokens[lcp]) ++lcp;
        if (lcp >= min_tokens && lcp > out_lcp) {
            out_lcp = lcp;
            out_meta = e;
            found = true;
        }
    }
    return found;
}

bool KvSpillStore::load_session(const std::string& filename,
                                std::vector<uint32_t>& out_tokens,
                                std::vector<uint8_t>& out_blob,
                                bool& out_is_hybrid) {
    out_tokens.clear();
    out_blob.clear();
    out_is_hybrid = false;
    if (filename.empty() || filename.find('/') != std::string::npos || filename.find("..") != std::string::npos) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::ifstream ifs(std::filesystem::path(dir_) / filename, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0, ver = 0, flags = 0;
    uint64_t fp = 0, thash = 0, ntok = 0, blen = 0;
    ifs.read(reinterpret_cast<char*>(&magic), 4);
    ifs.read(reinterpret_cast<char*>(&ver), 4);
    ifs.read(reinterpret_cast<char*>(&flags), 4);
    ifs.read(reinterpret_cast<char*>(&fp), 8);
    ifs.read(reinterpret_cast<char*>(&thash), 8);
    ifs.read(reinterpret_cast<char*>(&ntok), 8);
    ifs.read(reinterpret_cast<char*>(&blen), 8);
    (void)thash;
    if (!ifs || magic != kPhspMagic || ver != kPhspVersion || fp != model_fingerprint_) return false;
    out_is_hybrid = (flags & 1u) != 0;
    out_tokens.resize(static_cast<size_t>(ntok));
    if (ntok > 0 && !ifs.read(reinterpret_cast<char*>(out_tokens.data()), static_cast<std::streamsize>(ntok * sizeof(uint32_t)))) {
        return false;
    }
    out_blob.resize(static_cast<size_t>(blen));
    if (blen > 0 && !ifs.read(reinterpret_cast<char*>(out_blob.data()), static_cast<std::streamsize>(blen))) {
        return false;
    }
    for (auto& e : entries_) {
        if (e.filename == filename) {
            e.last_used_ns = spill_now_ns();
            break;
        }
    }
    return true;
}

size_t KvSpillStore::entry_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

size_t KvSpillStore::total_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_bytes_;
}

void KvSpillStore::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    for (const auto& e : entries_) {
        std::filesystem::remove(std::filesystem::path(dir_) / e.filename, ec);
    }
    entries_.clear();
    total_bytes_ = 0;
}

} // namespace phollama
