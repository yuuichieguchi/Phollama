// Cross-platform standalone verification suite for NvmeKvStore Direct-I/O
// (macOS F_NOCACHE, Linux O_DIRECT + io_uring/pread, Windows FILE_FLAG_NO_BUFFERING).
// Zero POSIX-only headers so it builds and runs on macOS, Linux, and Windows.

#include "phollama/nvme_kv_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

static fs::path path_from_utf8(const std::string& s) {
#if defined(_WIN32)
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring w(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), needed);
    return fs::path(w);
#else
    return fs::path(s);
#endif
}

static std::string utf8_from_path(const fs::path& p) {
#if defined(_WIN32)
    const std::wstring w = p.wstring();
    if (w.empty()) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                                           nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                        out.data(), needed, nullptr, nullptr);
    return out;
#else
    return p.string();
#endif
}

static void verify_file_magics(const std::string& blk_path, const std::string& idx_path) {
    std::ifstream bifs(path_from_utf8(blk_path), std::ios::binary);
    CHECK(bifs.good());
    char magic[8] = {};
    bifs.read(magic, 8);
    CHECK(std::memcmp(magic, "PHKB0001", 8) == 0);

    std::ifstream iifs(path_from_utf8(idx_path), std::ios::binary);
    CHECK(iifs.good());
    std::memset(magic, 0, sizeof(magic));
    iifs.read(magic, 8);
    CHECK(std::memcmp(magic, "PHKI0001", 8) == 0);
}

static bool probe_fs_direct_io(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path p = dir / ".vkv_dio_probe";
    bool ok = false;
#if defined(_WIN32)
    HANDLE h = CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0,
                           nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING,
                           nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        phollama::VkvAlignedBuffer buf;
        if (buf.resize_zero(phollama::kVkvDirectIoAlign)) {
            OVERLAPPED ov{};
            DWORD put = 0;
            ok = WriteFile(h, buf.data(), static_cast<DWORD>(phollama::kVkvDirectIoAlign), &put, &ov) &&
                 put == static_cast<DWORD>(phollama::kVkvDirectIoAlign);
        }
        CloseHandle(h);
    }
#elif defined(__APPLE__)
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) {
        ok = (::fcntl(fd, F_NOCACHE, 1) == 0);
        ::close(fd);
    }
#elif defined(__linux__) && defined(O_DIRECT)
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0600);
    if (fd >= 0) {
        phollama::VkvAlignedBuffer buf;
        if (buf.resize_zero(phollama::kVkvDirectIoAlign)) {
            const ssize_t w = ::pwrite(fd, buf.data(), phollama::kVkvDirectIoAlign, 0);
            ok = (w == static_cast<ssize_t>(phollama::kVkvDirectIoAlign));
        }
        ::close(fd);
    }
#endif
    fs::remove(p, ec);
    return ok;
}

int main() {
    std::cout << "[test_nvme_vkv] starting cross-platform Direct-I/O suite\n";

    // 1. VkvAlignedBuffer invariants.
    for (size_t sz : {0u, 1u, 17u, 4095u, 4096u, 4097u, 12288u, 65536u}) {
        phollama::VkvAlignedBuffer buf;
        CHECK(buf.resize_zero(sz));
        CHECK(buf.size() == sz);
        if (sz > 0) {
            CHECK(buf.data() != nullptr);
            CHECK((reinterpret_cast<uintptr_t>(buf.data()) % phollama::kVkvDirectIoAlign) == 0u);
            CHECK((buf.capacity() % phollama::kVkvDirectIoAlign) == 0u);
            CHECK(buf.capacity() >= sz);
            for (size_t i = 0; i < buf.capacity(); ++i) {
                CHECK(buf.data()[i] == 0u);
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
    std::cout << "  [VkvAlignedBuffer] PASS\n";

    // Create isolated temporary directory.
#if defined(_WIN32)
    const fs::path base = fs::temp_directory_path() / ("phollama_vkv_test_" + std::to_string(GetCurrentProcessId()));
#else
    const fs::path base = fs::temp_directory_path() / ("phollama_vkv_test_" + std::to_string(::getpid()));
#endif
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    const bool fs_supports_dio = probe_fs_direct_io(base);
    std::cout << "  [Probe] dir=" << utf8_from_path(base)
              << " direct_io_supported=" << (fs_supports_dio ? "yes" : "no") << "\n";

    const uint64_t fp = 0x1122334455667788ULL;
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kHeadKv = 2u;
    constexpr uint32_t kDim = 64u;
    constexpr uint32_t kBlockToks = 4u;
    constexpr size_t kElems = static_cast<size_t>(kBlockToks) * kHeadKv * kDim;

    // 2. All 3 quant modes in QsaPooledKey mode.
    for (auto qt : {phollama::VkvQuantType::Hq4_0, phollama::VkvQuantType::Q8_0, phollama::VkvQuantType::AsymQ8K_Q4V}) {
        const fs::path qdir = base / (std::string("qsa_") + phollama::vkv_quant_name(qt));
        fs::create_directories(qdir, ec);

        phollama::VkvStoreConfig cfg;
        cfg.dir = utf8_from_path(qdir);
        cfg.model_fingerprint = fp;
        cfg.max_bytes = 128ULL << 20;
        cfg.n_layers = kLayers;
        cfg.n_head_kv = kHeadKv;
        cfg.head_dim_k = kDim;
        cfg.head_dim_v = kDim;
        cfg.block_tokens = kBlockToks;
        cfg.idx_dim = kDim;
        cfg.quant = qt;
        cfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        cfg.persistent = true;
        cfg.check_disk_guard = false;
        cfg.io_queue_depth = 8;

        std::vector<uint64_t> all_pids;
        std::vector<std::vector<float>> k_written;
        std::vector<std::vector<float>> v_written;

        {
            phollama::NvmeKvStore store(cfg);
            std::string err;
            CHECK(store.open(&err));
            CHECK(store.is_direct_io_active() == store.stats().direct_io_active);
#if defined(__APPLE__)
            CHECK(store.is_direct_io_active());
#else
            if (fs_supports_dio) {
                CHECK(store.is_direct_io_active());
            }
#endif
            verify_file_magics(store.blk_path(), store.idx_path());

            std::vector<float> idx_vec(kDim, 0.25f);
            for (uint32_t layer = 0; layer < kLayers; ++layer) {
                for (uint32_t b = 0; b < 16u; ++b) {
                    const float base_v = static_cast<float>(layer * 100u + b) * 0.03f;
                    std::vector<float> kf(kElems, base_v);
                    std::vector<float> vf(kElems, -base_v - 0.1f);
                    for (size_t t = 0; t < kElems; ++t) {
                        kf[t] += static_cast<float>(t % 7u) * 0.01f;
                        vf[t] -= static_cast<float>(t % 5u) * 0.01f;
                    }
                    uint64_t pid = 0;
                    CHECK(store.append_block_f32(
                        0u, layer, static_cast<int32_t>(b * kBlockToks), kBlockToks,
                        kf.data(), vf.data(), idx_vec.data(), nullptr, &pid));
                    all_pids.push_back(pid);
                    k_written.push_back(std::move(kf));
                    v_written.push_back(std::move(vf));
                }
            }

            std::vector<uint64_t> pick;
            for (size_t i = 0; i < all_pids.size(); i += 2u) pick.push_back(all_pids[i]);
            std::vector<phollama::VkvRawBlock> raw_out;
            CHECK(store.read_blocks_raw(pick, raw_out));
            CHECK(raw_out.size() == pick.size());

            std::vector<phollama::VkvDecodedBlock> f32_out;
            CHECK(store.read_blocks_f32(pick, f32_out));
            CHECK(f32_out.size() == pick.size());

            std::unordered_map<uint64_t, size_t> pid_to_idx;
            for (size_t i = 0; i < all_pids.size(); ++i) pid_to_idx[all_pids[i]] = i;

            const float tol = (qt == phollama::VkvQuantType::Q8_0) ? 0.05f : 0.25f;
            for (const auto& db : f32_out) {
                const size_t oi = pid_to_idx.at(db.physical_id);
                float max_err = 0.0f;
                for (size_t j = 0; j < kElems; ++j) {
                    max_err = std::max(max_err, std::fabs(db.k_f32[j] - k_written[oi][j]));
                    max_err = std::max(max_err, std::fabs(db.v_f32[j] - v_written[oi][j]));
                }
                CHECK(max_err < tol);
            }

            // CoW fork, truncate, drop.
            CHECK(store.fork_sequence(0u, 1u));
            store.truncate_sequence(1u, 15);
            CHECK(store.sequence_block_count(0u, 0u) == 16u);
            CHECK(store.sequence_block_count(1u, 0u) == 4u);
            store.drop_sequence(1u);
            CHECK(store.sequence_block_count(0u, 0u) == 16u);
            store.close();
        }

        // Reopen persistent manifest (had_manifest == true).
        {
            phollama::NvmeKvStore reopened(cfg);
            std::string err;
            CHECK(reopened.open(&err));
            CHECK(reopened.is_direct_io_active() == reopened.stats().direct_io_active);
#if defined(__APPLE__)
            CHECK(reopened.is_direct_io_active());
#else
            if (fs_supports_dio) {
                CHECK(reopened.is_direct_io_active());
            }
#endif
            CHECK(reopened.sequence_block_count(0u, 0u) == 16u);
            CHECK(reopened.sequence_block_count(0u, 1u) == 16u);
            reopened.clear_all();
            CHECK(reopened.stats().active_bytes == 0u);
            CHECK(fs::file_size(path_from_utf8(reopened.blk_path())) == 4096u);
            CHECK(fs::file_size(path_from_utf8(reopened.idx_path())) == 4096u);

            std::vector<float> zk(kElems, 0.1f), zv(kElems, -0.1f), zi(kDim, 0.2f);
            uint64_t pid = 0;
            CHECK(reopened.append_block_f32(0u, 0u, 0, kBlockToks, zk.data(), zv.data(), zi.data(), nullptr, &pid));
            reopened.close();
        }

        // Incompatible manifest reset.
        {
            phollama::VkvStoreConfig bad_cfg = cfg;
            bad_cfg.quant = (qt == phollama::VkvQuantType::Q8_0) ? phollama::VkvQuantType::Hq4_0
                                                                 : phollama::VkvQuantType::Q8_0;
            phollama::NvmeKvStore reset_store(bad_cfg);
            std::string err;
            CHECK(reset_store.open(&err));
            CHECK(reset_store.sequence_block_count(0u, 0u) == 0u);
            verify_file_magics(reset_store.blk_path(), reset_store.idx_path());
            reset_store.drop_sequence(0u);
            CHECK(fs::file_size(path_from_utf8(reset_store.blk_path())) == 4096u);
            CHECK(fs::file_size(path_from_utf8(reset_store.idx_path())) == 4096u);
            reset_store.close();
        }
    }
    std::cout << "  [QsaAllQuants+Manifest] PASS\n";

    // 3. Explicit 8 disjoint runs (gap = 7 > 5) exercising io_uring / dispatch_apply_f / thread pool.
    {
        const fs::path mdir = base / "multi_run";
        fs::create_directories(mdir, ec);
        phollama::VkvStoreConfig mcfg;
        mcfg.dir = utf8_from_path(mdir);
        mcfg.model_fingerprint = fp ^ 0xABCDEFULL;
        mcfg.max_bytes = 128ULL << 20;
        mcfg.n_layers = 1;
        mcfg.n_head_kv = kHeadKv;
        mcfg.head_dim_k = kDim;
        mcfg.head_dim_v = kDim;
        mcfg.block_tokens = kBlockToks;
        mcfg.idx_dim = kDim;
        mcfg.quant = phollama::VkvQuantType::Q8_0;
        mcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        mcfg.persistent = false;
        mcfg.check_disk_guard = false;
        mcfg.io_queue_depth = 8;

        phollama::NvmeKvStore store(mcfg);
        std::string err;
        CHECK(store.open(&err));
        std::vector<uint64_t> pids;
        std::vector<std::vector<float>> k_ref;
        std::vector<float> zi(kDim, 0.3f);
        for (uint32_t b = 0; b < 64u; ++b) {
            std::vector<float> kf(kElems, static_cast<float>(b) * 0.125f);
            std::vector<float> vf(kElems, -static_cast<float>(b) * 0.125f);
            uint64_t pid = 0;
            CHECK(store.append_block_f32(0u, 0u, static_cast<int32_t>(b * kBlockToks), kBlockToks,
                                         kf.data(), vf.data(), zi.data(), nullptr, &pid));
            pids.push_back(pid);
            k_ref.push_back(std::move(kf));
        }

        std::vector<uint64_t> disjoint;
        for (size_t i = 0; i < 64u; i += 8u) disjoint.push_back(pids[i]);
        std::vector<phollama::VkvDecodedBlock> out;
        CHECK(store.read_blocks_f32(disjoint, out));
        CHECK(out.size() == 8u);
        CHECK(store.stats().pread_ops == 8u);
        for (size_t i = 0; i < 8u; ++i) {
            CHECK(out[i].physical_id == pids[i * 8u]);
            for (size_t j = 0; j < kElems; ++j) {
                CHECK(std::fabs(out[i].k_f32[j] - k_ref[i * 8u][j]) < 0.05f);
            }
        }
        store.drop_sequence(0u);
        CHECK(fs::file_size(path_from_utf8(store.blk_path())) == 4096u);
        CHECK(fs::file_size(path_from_utf8(store.idx_path())) == 4096u);
        const std::string bp = store.blk_path();
        store.close();
        CHECK(!fs::exists(path_from_utf8(bp), ec));
    }
    std::cout << "  [MultiRunDisjointRead+Truncate+Unlink] PASS\n";

    // 4. HierarchicalBox mode.
    {
        const fs::path bdir = base / "hbox";
        fs::create_directories(bdir, ec);
        phollama::VkvStoreConfig bcfg;
        bcfg.dir = utf8_from_path(bdir);
        bcfg.model_fingerprint = fp ^ 0x9999ULL;
        bcfg.max_bytes = 64ULL << 20;
        bcfg.n_layers = 1;
        bcfg.n_head_kv = 1;
        bcfg.head_dim_k = kDim;
        bcfg.head_dim_v = kDim;
        bcfg.block_tokens = 16;
        bcfg.superbox_fanout = 4;
        bcfg.quant = phollama::VkvQuantType::Hq4_0;
        bcfg.index_kind = phollama::VkvIndexKind::HierarchicalBox;
        bcfg.persistent = false;
        bcfg.check_disk_guard = false;

        phollama::NvmeKvStore store(bcfg);
        std::string err;
        CHECK(store.open(&err));
        constexpr size_t kBoxElems = 16u * kDim;
        for (uint32_t b = 0; b < 8u; ++b) {
            std::vector<float> kf(kBoxElems, (b == 5u) ? 4.0f : 0.01f);
            std::vector<float> vf(kBoxElems, static_cast<float>(b) * 0.1f);
            uint64_t pid = 0;
            CHECK(store.append_block_f32(0u, 0u, static_cast<int32_t>(b * 16u), 16u,
                                         kf.data(), vf.data(), nullptr, nullptr, &pid));
        }
        std::vector<float> q(kDim, 1.0f);
        std::vector<uint64_t> found;
        CHECK(store.query_hierarchical_box(0u, 0u, 0u, q.data(), 1u, 2u, 2u, found));
        CHECK(!found.empty());
        store.close();
    }
    std::cout << "  [HierarchicalBox] PASS\n";

    // 5. Non-ASCII / Unicode directory path test (UTF-8 "vkv_日本語_directio_test").
    {
        const std::string uni_name = "vkv_\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e_directio_test";
        const fs::path udir = base / path_from_utf8(uni_name);
        phollama::VkvStoreConfig ucfg;
        ucfg.dir = utf8_from_path(udir);
        ucfg.model_fingerprint = fp ^ 0x55AAULL;
        ucfg.max_bytes = 64ULL << 20;
        ucfg.n_layers = 1;
        ucfg.n_head_kv = kHeadKv;
        ucfg.head_dim_k = kDim;
        ucfg.head_dim_v = kDim;
        ucfg.block_tokens = kBlockToks;
        ucfg.idx_dim = kDim;
        ucfg.quant = phollama::VkvQuantType::Hq4_0;
        ucfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        ucfg.persistent = true;
        ucfg.check_disk_guard = false;

        std::vector<float> kf(kElems, 0.35f), vf(kElems, -0.35f), zi(kDim, 0.25f);
        uint64_t pid = 0;
        {
            phollama::NvmeKvStore ustore(ucfg);
            std::string err;
            CHECK(ustore.open(&err));
            verify_file_magics(ustore.blk_path(), ustore.idx_path());
            CHECK(ustore.append_block_f32(0u, 0u, 0, kBlockToks, kf.data(), vf.data(), zi.data(), nullptr, &pid));
            ustore.close();
        }
        {
            phollama::NvmeKvStore ustore2(ucfg);
            std::string err;
            CHECK(ustore2.open(&err));
            std::vector<phollama::VkvDecodedBlock> out;
            CHECK(ustore2.read_blocks_f32({pid}, out));
            CHECK(out.size() == 1u);
            ustore2.clear_all();
            CHECK(fs::file_size(path_from_utf8(ustore2.blk_path())) == 4096u);
            ustore2.close();
        }
        // Orphan cleanup inside Unicode directory removes unlocked persistent files + stale file.
        const fs::path stale = udir / "vkv_deadbeef00000009.kvman";
        {
            std::ofstream ofs(stale, std::ios::binary | std::ios::trunc);
            ofs << "stale";
        }
        CHECK(phollama::NvmeKvStore::cleanup_orphaned_files(ucfg.dir) == 4u);
        CHECK(!fs::exists(stale, ec));
    }
    std::cout << "  [UnicodePath+OrphanCleanup] PASS\n";

    fs::remove_all(base, ec);
    std::cout << "[test_nvme_vkv] ALL PASS\n";
    return 0;
}
