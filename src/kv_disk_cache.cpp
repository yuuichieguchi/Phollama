#include "phollama/kv_disk_cache.hpp"
#include "phollama/disk_cache_guard.hpp"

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

bool KvDiskCache::save_with_flags(const std::vector<uint32_t>& tokens,
                                  const std::vector<uint8_t>& payload,
                                  uint32_t flags,
                                  const std::string& fname) {
    if (tokens.empty() || payload.empty() || max_bytes_ == 0) {
        return false;
    }
    const bool is_hybrid_recurrent = (flags & kFlagHybridRecurrent) != 0;
    const bool is_modular = (flags & kFlagModularChunk) != 0;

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
// Active long-context KV / session spill store ('PHSP' v1).
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kPhspMagic = 0x50534850u; // 'PHSP' little-endian
constexpr uint32_t kPhspVersion = 1u;

int64_t spill_now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

} // namespace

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
