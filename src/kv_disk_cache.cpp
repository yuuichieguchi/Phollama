#include "phollama/kv_disk_cache.hpp"
#include "phollama/disk_cache_guard.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace phollama {
namespace {

constexpr char kMagic[8] = {'P', 'H', 'K', 'V', '0', '0', '0', '1'};
constexpr uint32_t kFlagHybridRecurrent = 1u << 0;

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

uint64_t KvDiskCache::compute_tokens_hash(const std::vector<uint32_t>& tokens) {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    return fnv1a64_append(kFnvOffset, tokens.data(), tokens.size() * sizeof(uint32_t));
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
            meta.tokens.resize(hdr.n_tokens);
            if (std::fread(meta.tokens.data(), sizeof(uint32_t), hdr.n_tokens, fp) == hdr.n_tokens) {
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
        if (e.tokens.empty()) {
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
        if (e.tokens.size() == tokens.size() && e.tokens == tokens) {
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
    const std::string fname = oss.str();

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
    hdr.flags = is_hybrid_recurrent ? kFlagHybridRecurrent : 0u;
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

    entries_.push_back({fname, tokens, total_file_bytes, now_ns, is_hybrid_recurrent});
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
} // namespace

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

} // namespace phollama
