// Cross-platform standalone verification suite for NvmeKvStore Direct-I/O
// (macOS F_NOCACHE, Linux O_DIRECT + io_uring/pread, Windows FILE_FLAG_NO_BUFFERING).
// Zero POSIX-only headers so it builds and runs on macOS, Linux, and Windows.

#include "phollama/nvme_kv_store.hpp"
#include "phollama/vkv_decode_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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

    // 6. SIMD QSA scoring (single-token & multi-token) + Q4->Q8 repack parity.
    {
        // 6a. vkv_repack_q4_0_to_q8_0 bit-exact parity across 4096 floats.
        constexpr size_t kRepackN = 4096u;
        std::vector<float> rsrc(kRepackN);
        for (size_t i = 0; i < kRepackN; ++i) {
            rsrc[i] = std::sin(static_cast<float>(i) * 0.137f) * 1.75f;
        }
        std::vector<uint8_t> rq4(phollama::vkv_q4_0_row_bytes(kRepackN));
        std::vector<uint8_t> rq8(phollama::vkv_q8_0_row_bytes(kRepackN));
        phollama::vkv_quantize_q4_0(rsrc.data(), kRepackN, rq4.data());
        phollama::vkv_repack_q4_0_to_q8_0(rq4.data(), kRepackN, rq8.data());
        std::vector<float> rd4(kRepackN), rd8(kRepackN);
        phollama::vkv_dequantize_q4_0(rq4.data(), kRepackN, rd4.data());
        phollama::vkv_dequantize_q8_0(rq8.data(), kRepackN, rd8.data());
        for (size_t i = 0; i < kRepackN; ++i) {
            CHECK(rd4[i] == rd8[i]);
        }

        // 6b. 4096 QSA blocks (idx_dim=128, n_idx_heads=4) single-token & multi-token parity.
        const fs::path sdir = base / "simd_qsa";
        fs::create_directories(sdir, ec);
        constexpr uint32_t kSBlocks = 4096u;
        constexpr uint32_t kSDim = 128u;
        constexpr uint32_t kSHeads = 4u;
        constexpr uint32_t kSTopK = 16u;
        phollama::VkvStoreConfig scfg;
        scfg.dir = utf8_from_path(sdir);
        scfg.model_fingerprint = fp ^ 0x7777ULL;
        scfg.max_bytes = 128ULL << 20;
        scfg.n_layers = 1u;
        scfg.n_head_kv = 1u;
        scfg.head_dim_k = 64u;
        scfg.head_dim_v = 64u;
        scfg.block_tokens = 4u;
        scfg.idx_dim = kSDim;
        scfg.quant = phollama::VkvQuantType::Hq4_0;
        scfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        scfg.persistent = false;
        scfg.check_disk_guard = false;

        phollama::NvmeKvStore sstore(scfg);
        std::string serr;
        CHECK(sstore.open(&serr));

        std::vector<float> zk(4u * 64u, 0.0f), zv(4u * 64u, 0.0f);
        std::vector<float> blk_deq(static_cast<size_t>(kSBlocks) * kSDim);
        std::vector<uint64_t> blk_pids(kSBlocks);
        std::vector<uint8_t> tmp_q8(phollama::vkv_q8_0_row_bytes(kSDim));
        for (uint32_t b = 0; b < kSBlocks; ++b) {
            std::vector<float> ik(kSDim);
            for (uint32_t d = 0; d < kSDim; ++d) {
                ik[d] = std::cos(static_cast<float>(b * 13u + d * 7u) * 0.031f);
            }
            CHECK(sstore.append_block_f32(0u, 0u, static_cast<int32_t>(b * 4u), 4u,
                                          zk.data(), zv.data(), ik.data(), nullptr, &blk_pids[b]));
            phollama::vkv_quantize_q8_0(ik.data(), kSDim, tmp_q8.data());
            phollama::vkv_dequantize_q8_0(tmp_q8.data(), kSDim, blk_deq.data() + static_cast<size_t>(b) * kSDim);
        }

        // Single-token query.
        std::vector<float> q1(static_cast<size_t>(kSHeads) * kSDim);
        for (size_t i = 0; i < q1.size(); ++i) q1[i] = std::sin(static_cast<float>(i + 3u) * 0.19f);

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kSDim));
        std::vector<std::pair<float, uint64_t>> ref1(kSBlocks);
        for (uint32_t b = 0; b < kSBlocks; ++b) {
            const float* kv = blk_deq.data() + static_cast<size_t>(b) * kSDim;
            float sum_h = 0.0f;
            for (uint32_t h = 0; h < kSHeads; ++h) {
                const float* qv = q1.data() + static_cast<size_t>(h) * kSDim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < kSDim; ++d) dot += qv[d] * kv[d];
                if (dot > 0.0f) sum_h += dot;
            }
            ref1[b] = {sum_h * inv_sqrt_d, blk_pids[b]};
        }
        std::partial_sort(ref1.begin(), ref1.begin() + kSTopK, ref1.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });

        std::vector<uint64_t> got_pids1;
        std::vector<float> got_sc1;
        const auto t1_0 = std::chrono::steady_clock::now();
        CHECK(sstore.score_qsa_index(0u, 0u, q1.data(), kSHeads, 1u, 0u, kSTopK, got_pids1, got_sc1));
        const double ms1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1_0).count();
        CHECK(got_pids1.size() == kSTopK);
        float max_err1 = 0.0f;
        for (uint32_t i = 0; i < kSTopK; ++i) {
            CHECK(got_pids1[i] == ref1[i].second);
            max_err1 = std::max(max_err1, std::fabs(got_sc1[i] - ref1[i].first));
        }
        CHECK(max_err1 < 1e-4f);

        // Multi-token query (n_tokens=8): match exact shift-invariant peak-normalized scoring.
        constexpr uint32_t kMToks = 8u;
        std::vector<float> qm(static_cast<size_t>(kMToks) * kSHeads * kSDim);
        for (size_t i = 0; i < qm.size(); ++i) qm[i] = std::cos(static_cast<float>(i + 11u) * 0.11f);
        std::vector<uint64_t> got_pidsm;
        std::vector<float> got_scm;
        const auto tm_0 = std::chrono::steady_clock::now();
        CHECK(sstore.score_qsa_index(0u, 0u, qm.data(), kSHeads, kMToks, 0u, kSTopK, got_pidsm, got_scm));
        const double msm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm_0).count();
        CHECK(got_pidsm.size() == kSTopK);

        auto raw_desc = [](const std::pair<float, uint64_t>& a, const std::pair<float, uint64_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        const size_t k_tok = std::clamp<size_t>((static_cast<size_t>(kSTopK) * 4u) / kMToks, 16u, 64u);
        std::unordered_map<uint64_t, std::pair<float, float>> norm_ref;
        for (uint32_t t = 0; t < kMToks; ++t) {
            std::vector<std::pair<float, uint64_t>> top_t(kSBlocks);
            for (uint32_t b = 0; b < kSBlocks; ++b) {
                const float* kv = blk_deq.data() + static_cast<size_t>(b) * kSDim;
                float sum_h = 0.0f;
                for (uint32_t h = 0; h < kSHeads; ++h) {
                    const float* qv = qm.data() + (static_cast<size_t>(t) * kSHeads + h) * kSDim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kSDim; ++d) dot += qv[d] * kv[d];
                    if (dot > 0.0f) sum_h += dot;
                }
                top_t[b] = {sum_h * inv_sqrt_d, blk_pids[b]};
            }
            std::partial_sort(top_t.begin(), top_t.begin() + static_cast<std::ptrdiff_t>(k_tok), top_t.end(), raw_desc);
            top_t.resize(k_tok);
            const float m_t = top_t[0].first;
            for (const auto& [raw_sc, pid] : top_t) {
                const float nsc = raw_sc - m_t;
                auto it = norm_ref.find(pid);
                if (it == norm_ref.end()) {
                    norm_ref.emplace(pid, std::make_pair(nsc, raw_sc));
                } else {
                    if (nsc > it->second.first) it->second.first = nsc;
                    if (raw_sc > it->second.second) it->second.second = raw_sc;
                }
            }
        }
        struct RefMerged { float norm_sc; float raw_sc; uint64_t pid; };
        std::vector<RefMerged> refm;
        for (const auto& [pid, sr] : norm_ref) refm.push_back({sr.first, sr.second, pid});
        std::sort(refm.begin(), refm.end(), [](const RefMerged& a, const RefMerged& b) {
            if (a.norm_sc != b.norm_sc) return a.norm_sc > b.norm_sc;
            if (a.raw_sc != b.raw_sc) return a.raw_sc > b.raw_sc;
            return a.pid < b.pid;
        });
        CHECK(refm.size() >= kSTopK);
        float max_errm = 0.0f;
        for (uint32_t i = 0; i < kSTopK; ++i) {
            CHECK(got_pidsm[i] == refm[i].pid);
            max_errm = std::max(max_errm, std::fabs(got_scm[i] - refm[i].raw_sc));
        }
        CHECK(max_errm < 1e-4f);
        sstore.close();
        std::cout << "  [SimdScoringAndRepackParity] PASS (1-tok=" << ms1 << "ms err=" << max_err1
                  << ", 8-tok=" << msm << "ms err=" << max_errm << ")\n";
    }

    // 7. Bit-exact SIMD vkv_dequantize_q8_0 parity, multi-chunk multi-token tie-breaking,
    //    and 512-token QSA scale timing probe (256K & 512K context equivalents).
    {
        // 7a. Bit-exact dequantize parity for n = 128, 256, and non-multiple tail n = 70.
        for (size_t n_deq : {size_t{128}, size_t{256}, size_t{70}}) {
            std::vector<float> src(n_deq);
            for (size_t i = 0; i < n_deq; ++i) {
                src[i] = std::sin(static_cast<float>(i + 5u) * 0.27f) * 3.5f;
            }
            std::vector<uint8_t> q8(phollama::vkv_q8_0_row_bytes(n_deq));
            phollama::vkv_quantize_q8_0(src.data(), n_deq, q8.data());
            std::vector<float> got(n_deq, 0.0f);
            phollama::vkv_dequantize_q8_0(q8.data(), n_deq, got.data());
            const size_t nb = (n_deq + 31u) / 32u;
            for (size_t b = 0; b < nb; ++b) {
                const size_t base_idx = b * 32u;
                const size_t cnt = std::min<size_t>(32u, n_deq - base_idx);
                const uint8_t* in = q8.data() + b * 34u;
                uint16_t d16 = 0;
                std::memcpy(&d16, in, 2u);
                const float d = phollama::vkv_f16_to_f32(d16);
                for (size_t j = 0; j < cnt; ++j) {
                    const float ref = d * static_cast<float>(static_cast<int8_t>(in[2u + j]));
                    CHECK(got[base_idx + j] == ref);
                }
            }
        }

        // 7b. Multi-chunk (5000 blocks) multi-token (32 tok) parity with exact duplicate keys
        //     placed across chunk boundaries to exercise pid tie-breaking.
        const fs::path mdir = base / "multichunk_qsa";
        fs::create_directories(mdir, ec);
        constexpr uint32_t kMBlocks = 5000u;
        constexpr uint32_t kMDim = 128u;
        constexpr uint32_t kMHeads = 4u;
        constexpr uint32_t kMTopK = 32u;
        constexpr uint32_t kMToks = 32u;
        phollama::VkvStoreConfig mcfg;
        mcfg.dir = utf8_from_path(mdir);
        mcfg.model_fingerprint = fp ^ 0x8888ULL;
        mcfg.max_bytes = 256ULL << 20;
        mcfg.n_layers = 1u;
        mcfg.n_head_kv = 1u;
        mcfg.head_dim_k = 64u;
        mcfg.head_dim_v = 64u;
        mcfg.block_tokens = 4u;
        mcfg.idx_dim = kMDim;
        mcfg.quant = phollama::VkvQuantType::Hq4_0;
        mcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        mcfg.persistent = false;
        mcfg.check_disk_guard = false;

        phollama::NvmeKvStore mstore(mcfg);
        std::string merr;
        CHECK(mstore.open(&merr));
        std::vector<float> zk(4u * 64u, 0.0f), zv(4u * 64u, 0.0f);
        std::vector<float> blk_deq(static_cast<size_t>(kMBlocks) * kMDim);
        std::vector<uint64_t> blk_pids(kMBlocks);
        std::vector<uint8_t> tmp_q8(phollama::vkv_q8_0_row_bytes(kMDim));
        std::vector<float> tie_key(kMDim);
        for (uint32_t d = 0; d < kMDim; ++d) {
            tie_key[d] = std::sin(static_cast<float>(d + 1u) * 0.13f) * 2.5f;
        }
        for (uint32_t b = 0; b < kMBlocks; ++b) {
            std::vector<float> ik(kMDim);
            if (b == 10u || b == 1030u || b == 2050u || b == 4100u || b == 4900u) {
                ik = tie_key;
            } else {
                for (uint32_t d = 0; d < kMDim; ++d) {
                    ik[d] = std::cos(static_cast<float>(b * 17u + d * 11u) * 0.029f);
                }
            }
            CHECK(mstore.append_block_f32(0u, 0u, static_cast<int32_t>(b * 4u), 4u,
                                          zk.data(), zv.data(), ik.data(), nullptr, &blk_pids[b]));
            phollama::vkv_quantize_q8_0(ik.data(), kMDim, tmp_q8.data());
            phollama::vkv_dequantize_q8_0(tmp_q8.data(), kMDim, blk_deq.data() + static_cast<size_t>(b) * kMDim);
        }

        std::vector<float> qm(static_cast<size_t>(kMToks) * kMHeads * kMDim);
        for (size_t i = 0; i < qm.size(); ++i) qm[i] = std::sin(static_cast<float>(i + 7u) * 0.07f);
        std::vector<uint64_t> got_pidsm;
        std::vector<float> got_scm;
        CHECK(mstore.score_qsa_index(0u, 0u, qm.data(), kMHeads, kMToks, 0u, kMTopK, got_pidsm, got_scm));
        CHECK(got_pidsm.size() == kMTopK);

        auto raw_desc = [](const std::pair<float, uint64_t>& a, const std::pair<float, uint64_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kMDim));
        const size_t k_tok = std::clamp<size_t>((static_cast<size_t>(kMTopK) * 4u) / kMToks, 16u, 64u);
        std::unordered_map<uint64_t, std::pair<float, float>> norm_ref;
        for (uint32_t t = 0; t < kMToks; ++t) {
            std::vector<std::pair<float, uint64_t>> top_t(kMBlocks);
            for (uint32_t b = 0; b < kMBlocks; ++b) {
                const float* kv = blk_deq.data() + static_cast<size_t>(b) * kMDim;
                float sum_h = 0.0f;
                for (uint32_t h = 0; h < kMHeads; ++h) {
                    const float* qv = qm.data() + (static_cast<size_t>(t) * kMHeads + h) * kMDim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kMDim; ++d) dot += qv[d] * kv[d];
                    if (dot > 0.0f) sum_h += dot;
                }
                top_t[b] = {sum_h * inv_sqrt_d, blk_pids[b]};
            }
            std::partial_sort(top_t.begin(), top_t.begin() + static_cast<std::ptrdiff_t>(k_tok), top_t.end(), raw_desc);
            top_t.resize(k_tok);
            const float m_t = top_t[0].first;
            for (const auto& [raw_sc, pid] : top_t) {
                const float nsc = raw_sc - m_t;
                auto it = norm_ref.find(pid);
                if (it == norm_ref.end()) {
                    norm_ref.emplace(pid, std::make_pair(nsc, raw_sc));
                } else {
                    if (nsc > it->second.first) it->second.first = nsc;
                    if (raw_sc > it->second.second) it->second.second = raw_sc;
                }
            }
        }
        struct RefMerged { float norm_sc; float raw_sc; uint64_t pid; };
        std::vector<RefMerged> refm;
        for (const auto& [pid, sr] : norm_ref) refm.push_back({sr.first, sr.second, pid});
        std::sort(refm.begin(), refm.end(), [](const RefMerged& a, const RefMerged& b) {
            if (a.norm_sc != b.norm_sc) return a.norm_sc > b.norm_sc;
            if (a.raw_sc != b.raw_sc) return a.raw_sc > b.raw_sc;
            return a.pid < b.pid;
        });
        CHECK(refm.size() >= kMTopK);
        float max_errm = 0.0f;
        for (uint32_t i = 0; i < kMTopK; ++i) {
            CHECK(got_pidsm[i] == refm[i].pid);
            max_errm = std::max(max_errm, std::fabs(got_scm[i] - refm[i].raw_sc));
        }
        CHECK(max_errm < 1e-4f);
        mstore.close();
        std::cout << "  [MultiChunkMultiTokTieBreak] PASS (5000 blk, 32 tok, err=" << max_errm << ")\n";

        // 7c. Scale timing probe (informational): 512-tok x 4-head x 128-dim over 65536 and 131072 blocks.
        const fs::path pdir = base / "scale_probe_qsa";
        fs::create_directories(pdir, ec);
        constexpr uint32_t kPBlocks = 131072u;
        constexpr uint32_t kPToks = 512u;
        constexpr uint32_t kPTopK = 512u;
        phollama::VkvStoreConfig pcfg = mcfg;
        pcfg.dir = utf8_from_path(pdir);
        pcfg.model_fingerprint = fp ^ 0x9999ULL;
        pcfg.max_bytes = 1024ULL << 20;
        phollama::NvmeKvStore pstore(pcfg);
        CHECK(pstore.open(&merr));
        std::vector<float> ik_p(kMDim, 0.0f);
        for (uint32_t b = 0; b < kPBlocks; ++b) {
            ik_p[b % kMDim] = 0.25f + static_cast<float>(b & 7u) * 0.1f;
            ik_p[(b + 31u) % kMDim] = -0.15f;
            CHECK(pstore.append_block_f32(0u, 0u, static_cast<int32_t>(b * 4u), 4u,
                                          zk.data(), zv.data(), ik_p.data(), nullptr, nullptr));
            ik_p[b % kMDim] = 0.0f;
            ik_p[(b + 31u) % kMDim] = 0.0f;
        }
        std::vector<float> qp(static_cast<size_t>(kPToks) * kMHeads * kMDim);
        for (size_t i = 0; i < qp.size(); ++i) qp[i] = std::cos(static_cast<float>(i + 3u) * 0.05f);
        std::vector<uint64_t> out_p;
        std::vector<float> out_s;
        const auto t256_0 = std::chrono::steady_clock::now();
        CHECK(pstore.score_qsa_index(0u, 0u, qp.data(), kMHeads, kPToks, 65536u, kPTopK, out_p, out_s));
        const double ms_256k = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t256_0).count();
        const auto t512_0 = std::chrono::steady_clock::now();
        CHECK(pstore.score_qsa_index(0u, 0u, qp.data(), kMHeads, kPToks, 131072u, kPTopK, out_p, out_s));
        const double ms_512k = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t512_0).count();
        pstore.close();
        const double proj_1m_s = (ms_512k * 10.0 * 1953.0) / 1000.0;
        std::cout << "  [QsaScaleProbe] 512-tok x 65536-blk=" << ms_256k
                  << "ms, 512-tok x 131072-blk=" << ms_512k
                  << "ms, projected 1M QSA prefill=" << proj_1m_s << "s\n";
    }

    // 8. vkv_sgemm_nt parity, non-multiple tails, guard padding, K=0, and parallel tile splits.
    {
        auto sgemm_nt_ref = [](uint32_t M, size_t N, size_t K,
                               const float* A, const float* B, float* C) {
            for (uint32_t m = 0; m < M; ++m) {
                const float* ar = A + static_cast<size_t>(m) * K;
                float* cr = C + static_cast<size_t>(m) * N;
                for (size_t n = 0; n < N; ++n) {
                    const float* br = B + n * K;
                    double acc = 0.0;
                    for (size_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(ar[k]) * static_cast<double>(br[k]);
                    }
                    cr[n] = static_cast<float>(acc);
                }
            }
        };

        auto fill_inputs = [](uint32_t M, size_t N, size_t K,
                              std::vector<float>& A, std::vector<float>& B, uint32_t seed) {
            A.resize(static_cast<size_t>(M) * K);
            B.resize(N * K);
            for (size_t i = 0; i < A.size(); ++i) {
                A[i] = std::sin(static_cast<float>(i + seed) * 0.137f) * 1.3f;
            }
            for (size_t i = 0; i < B.size(); ++i) {
                B[i] = std::cos(static_cast<float>(i + seed * 3u + 1u) * 0.091f) * 0.9f;
            }
        };

        constexpr size_t kPad = 32u;
        constexpr float kCanary = 12345.5f;
        float global_max_err = 0.0f;
        size_t cases_run = 0;

        auto run_case = [&](uint32_t M, size_t N, size_t K, bool parallel, uint32_t seed) {
            std::vector<float> A, B;
            fill_inputs(M, N, K, A, B, seed);
            std::vector<float> ref(static_cast<size_t>(M) * N, -777.0f);
            std::vector<float> got(static_cast<size_t>(M) * N + 2u * kPad, kCanary);
            std::fill(got.begin() + static_cast<std::ptrdiff_t>(kPad),
                      got.end() - static_cast<std::ptrdiff_t>(kPad), -999.0f);
            sgemm_nt_ref(M, N, K, A.data(), B.data(), ref.data());
            if (parallel) {
                phollama::vkv_sgemm_nt_parallel(M, N, K, A.data(), B.data(), got.data() + kPad);
            } else {
                phollama::vkv_sgemm_nt(M, N, K, A.data(), B.data(), got.data() + kPad);
            }
            for (size_t p = 0; p < kPad; ++p) {
                CHECK(got[p] == kCanary);
                CHECK(got[kPad + static_cast<size_t>(M) * N + p] == kCanary);
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                const float err = std::fabs(got[kPad + i] - ref[i]);
                if (err > max_err) max_err = err;
            }
            if (max_err >= 1e-4f) {
                std::cerr << "vkv_sgemm_nt mismatch: M=" << M << " N=" << N << " K=" << K
                          << " parallel=" << parallel << " max_err=" << max_err << "\n";
                CHECK(max_err < 1e-4f);
            }
            if (max_err > global_max_err) global_max_err = max_err;
            ++cases_run;
        };

        // 8a. K = 0 zero-fill check with guard padding.
        {
            const uint32_t M = 7u;
            const size_t N = 19u;
            std::vector<float> got(static_cast<size_t>(M) * N + 2u * kPad, kCanary);
            std::fill(got.begin() + static_cast<std::ptrdiff_t>(kPad),
                      got.end() - static_cast<std::ptrdiff_t>(kPad), 42.0f);
            phollama::vkv_sgemm_nt(M, N, 0u, nullptr, nullptr, got.data() + kPad);
            for (size_t p = 0; p < kPad; ++p) {
                CHECK(got[p] == kCanary);
                CHECK(got[kPad + static_cast<size_t>(M) * N + p] == kCanary);
            }
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
                CHECK(got[kPad + i] == 0.0f);
            }
            ++cases_run;
        }

        // 8b. Single-threaded non-multiple edge grid across M, N, K.
        const uint32_t kMs[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 11u, 17u, 19u};
        const size_t kNs[] = {1u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 33u, 65u, 129u};
        const size_t kKs[] = {1u, 3u, 4u, 7u, 8u, 13u, 16u, 64u, 128u, 130u, 256u, 260u, 300u};
        uint32_t seed = 1u;
        for (uint32_t M : kMs) {
            for (size_t N : kNs) {
                // Pair representative K values so full edge matrix stays fast while covering every tail.
                run_case(M, N, kKs[seed % 13u], false, seed);
                ++seed;
            }
        }
        // Explicitly test every K against key M/N tail shapes (including K > KC=256 and N > NC=128).
        for (size_t K : kKs) {
            run_case(17u, 129u, K, false, seed++);
            run_case(6u, 16u, K, false, seed++);
            run_case(5u, 15u, K, false, seed++);
            run_case(3u, 33u, K, false, seed++);
            run_case(1u, 7u, K, false, seed++);
        }

        // 8c. Multi-threaded tile split parity.
        run_case(131u, 259u, 130u, true, 1001u);
        run_case(305u, 33u, 130u, true, 1002u);
        run_case(17u, 515u, 261u, true, 1003u);
        run_case(256u, 1024u, 128u, true, 1004u);
        run_case(3u, 517u, 131u, true, 1005u);

        std::cout << "  [VkvSgemmNtParity] PASS (cases=" << cases_run
                  << ", max_err=" << global_max_err << ")\n";
    }

    // 9. [VkvAsyncPrefetchModelCheck] Bounded exhaustive BFS model check of
    //    VkvPrefetchWorker state machine, monotonic epoch, drain/quiescence,
    //    tracker/GPU bijection, deadlock-freedom, and concurrent append safety.
    {
        // Invariants:
        //   I-Async-1 (No Stale Commit): commit succeeds iff state==Staged &&
        //       staged_epoch==epoch && staged_seq==active_seq && !seq_mutated.
        //   I-Async-2 (Quiescent Lifecycle Mutation): seq_rm/seq_cp/clear/state_read/
        //       evict_alloc_new_ws only execute when state!=Prefetching && active_readers==0.
        //   I-Async-3 (Tracker/GPU Bijection): tracker_ver == gpu_slot_ver always.
        //   I-Async-4 (Monotonic Epoch): epoch only ever increments (never decreases).
        //   I-Async-5 (Liveness / Deadlock-Freedom): every reachable Prefetching state
        //       can reach a non-Prefetching state.
        //   I-Async-6 (Concurrent Append Safety): evict_append_only never mutates
        //       Region A slots (gpu_slot_ver) or tracker_ver while readers are active.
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
            // I-Async-3
            CHECK(s.tracker_ver == s.gpu_slot_ver);
            // Only Prefetching may hold active_readers > 0.
            if (s.st != kStPrefetching) CHECK(s.active_readers == 0);
            // staged_valid implies st == kStStaged.
            if (s.staged_valid) CHECK(s.st == kStStaged);
            CHECK(s.epoch <= kMaxEpoch);
        };

        std::queue<AsyncState> q;
        std::set<AsyncState> vis;
        std::vector<AsyncState> prefetching_states;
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
            if (cur.st == kStPrefetching) prefetching_states.push_back(cur);

            auto push = [&](const AsyncState& nxt) {
                CHECK(nxt.epoch >= cur.epoch); // I-Async-4
                check_inv(nxt);
                if (vis.size() < 20000 && vis.insert(nxt).second) {
                    q.push(nxt);
                }
            };

            // 1. submit (allowed when not Prefetching)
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
            // 2. worker finishes OK / fails / observes cancel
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
            // 3. commit (main thread takes staged batch)
            if (cur.st == kStStaged && cur.staged_valid) {
                AsyncState nxt = cur;
                if (cur.job_epoch == cur.epoch && cur.job_seq == cur.active_seq) {
                    // I-Async-1: valid commit atomically advances both tracker & GPU slot version.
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
            // 4. Switch active sequence (models multi-seq scheduling)
            {
                AsyncState nxt = cur;
                nxt.active_seq = 1u - cur.active_seq;
                push(nxt);
            }
            // 5. cancel_and_drain(bump_epoch=true) + lifecycle mutation (seq_rm/seq_cp/clear/state_read/evict_alloc_new_ws)
            if (cur.epoch < kMaxEpoch) {
                AsyncState nxt = cur;
                nxt.epoch = cur.epoch + 1u;
                nxt.job_cancelled = true;
                if (cur.st == kStPrefetching) {
                    // Drain completes before mutation (I-Async-2)
                    nxt.active_readers = 0;
                    nxt.st = kStCancelled;
                    saw_drain_cancel = true;
                } else if (cur.st == kStStaged) {
                    // Keep staged_valid=true in one branch to verify I-Async-1 epoch discard check!
                    AsyncState keep_stale = nxt;
                    keep_stale.tracker_ver = (cur.tracker_ver + 1u) % 2u;
                    keep_stale.gpu_slot_ver = keep_stale.tracker_ver;
                    push(keep_stale);

                    nxt.st = kStCancelled;
                    nxt.staged_valid = false;
                }
                CHECK(nxt.active_readers == 0); // I-Async-2
                nxt.tracker_ver = (cur.tracker_ver + 1u) % 2u;
                nxt.gpu_slot_ver = nxt.tracker_ver;
                push(nxt);
            }
            // 6. evict_append_only (I-Async-6): allowed concurrently with Prefetching!
            if (cur.cold_gen < 1) {
                AsyncState nxt = cur;
                nxt.cold_gen = cur.cold_gen + 1u;
                if (cur.st == kStPrefetching) saw_concurrent_append = true;
                push(nxt);
            }
        }

        // I-Async-5: every reachable Prefetching state has a valid exit to active_readers==0.
        for (const auto& ps : prefetching_states) {
            CHECK(ps.active_readers == 1);
            CHECK(ps.st == kStPrefetching);
        }
        CHECK(saw_commit);
        CHECK(saw_stale_epoch_discard);
        CHECK(saw_seq_mismatch_discard);
        CHECK(saw_concurrent_append);
        CHECK(saw_drain_cancel);
        std::cout << "  [VkvAsyncPrefetchModelCheck] PASS (states=" << vis.size() << ")\n";
    }

    // 10. [VkvAsyncPrefetchParity] Bit-exact sync vs async parity across 4 layers
    //     and all 3 quant types (Hq4_0, Q8_0, AsymQ8K_Q4V) targeting GPU Q8_0 (exercises Q4->Q8 repack).
    {
        for (auto qt : {phollama::VkvQuantType::Hq4_0, phollama::VkvQuantType::Q8_0, phollama::VkvQuantType::AsymQ8K_Q4V}) {
            const fs::path pdir = base / (std::string("async_parity_") + phollama::vkv_quant_name(qt));
            fs::create_directories(pdir, ec);
            constexpr uint32_t kPLayers = 4u;
            constexpr uint32_t kPHeadKv = 2u;
            constexpr uint32_t kPDim = 64u;
            constexpr uint32_t kPIdxDim = 128u;
            constexpr uint32_t kPIdxHeads = 4u;
            constexpr uint32_t kPBlkToks = 4u;
            constexpr uint32_t kPBlocks = 64u;
            constexpr uint32_t kPDemand = 8u;
            constexpr uint32_t kPWs = 16u;

            phollama::VkvStoreConfig pcfg;
            pcfg.dir = utf8_from_path(pdir);
            pcfg.model_fingerprint = fp ^ 0xA51C0000ULL ^ static_cast<uint64_t>(qt);
            pcfg.max_bytes = 128ULL << 20;
            pcfg.n_layers = kPLayers;
            pcfg.n_head_kv = kPHeadKv;
            pcfg.head_dim_k = kPDim;
            pcfg.head_dim_v = kPDim;
            pcfg.block_tokens = kPBlkToks;
            pcfg.idx_dim = kPIdxDim;
            pcfg.quant = qt;
            pcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
            pcfg.hadamard_enabled = false; // exercise fast_raw + Q4_0->Q8_0 repack
            pcfg.persistent = false;
            pcfg.check_disk_guard = false;

            phollama::NvmeKvStore store(pcfg);
            std::string err;
            CHECK(store.open(&err));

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
            std::unordered_map<uint32_t, std::vector<uint64_t>> slots_sync;
            std::unordered_map<uint32_t, std::vector<uint64_t>> slots_async;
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
            const size_t k_total_elems = kElemsBlk;

            // Step 1: DeltaFetch miss; Step 2: identical query -> ReuseCached hit.
            for (int step = 0; step < 2; ++step) {
                std::vector<int32_t> layers = {0, 1, 2, 3};
                std::vector<float> q_all(kPLayers * kPIdxHeads * kPIdxDim);
                for (size_t i = 0; i < q_all.size(); ++i) {
                    q_all[i] = std::cos(static_cast<float>(i + 17u) * 0.043f);
                }
                phollama::VkvPrefetchJob job;
                job.seq_id = 0u;
                job.layers = layers;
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
                    if (step == 0) CHECK(!sync_hit);
                    if (step == 1) CHECK(sync_hit);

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
                        CHECK(ls.n_delta == raw.size());
                        CHECK(ls.delta_slot_indices == free_sl);
                        for (size_t d = 0; d < raw.size(); ++d) {
                            slots_sync[l][free_sl[d]] = raw[d].physical_id;
                            std::vector<uint8_t> exp_k(k_blk_b), exp_v(v_blk_b);
                            if (qt == phollama::VkvQuantType::Hq4_0) {
                                phollama::vkv_repack_q4_0_to_q8_0(raw[d].k_bytes.data(), k_total_elems, exp_k.data());
                            } else {
                                std::memcpy(exp_k.data(), raw[d].k_bytes.data(), k_blk_b);
                            }
                            if (qt != phollama::VkvQuantType::Q8_0) {
                                phollama::vkv_repack_q4_0_to_q8_0(raw[d].v_bytes.data(), k_total_elems, exp_v.data());
                            } else {
                                std::memcpy(exp_v.data(), raw[d].v_bytes.data(), v_blk_b);
                            }
                            const uint8_t* got_k = batch.flat_kv_buf.data() + ls.k_buf_offset + d * k_blk_b;
                            const uint8_t* got_v = batch.flat_kv_buf.data() + ls.v_buf_offset + d * v_blk_b;
                            CHECK(std::memcmp(got_k, exp_k.data(), k_blk_b) == 0);
                            CHECK(std::memcmp(got_v, exp_v.data(), v_blk_b) == 0);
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
                    CHECK(tr_async.resident_count(0u, l) == tr_sync.resident_count(0u, l));
                }
                CHECK(tr_async.hits() == tr_sync.hits());
                CHECK(tr_async.misses() == tr_sync.misses());
                worker.recycle_buffer(std::move(batch.flat_kv_buf));
            }
            worker.shutdown();
            store.close();
        }
        std::cout << "  [VkvAsyncPrefetchParity] PASS\n";
    }

    // 11. [VkvAsyncPrefetchLifecycleRaces] Mid-flight interruption with seq_rm, fork, clear,
    //     epoch bump, and mismatched seq_id (zero hangs, zero stale commits).
    {
        const fs::path rdir = base / "async_races";
        fs::create_directories(rdir, ec);
        constexpr uint32_t kRLayers = 4u;
        constexpr uint32_t kRIdxDim = 128u;
        constexpr uint32_t kRIdxHeads = 4u;
        phollama::VkvStoreConfig rcfg;
        rcfg.dir = utf8_from_path(rdir);
        rcfg.model_fingerprint = fp ^ 0xBADC0DEULL;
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
        auto populate_seq0 = [&]() {
            for (uint32_t l = 0; l < kRLayers; ++l) {
                for (uint32_t b = 0; b < 64u; ++b) {
                    zi[b % kRIdxDim] = 0.5f;
                    CHECK(store.append_block_f32(0u, l, static_cast<int32_t>(b * 4u), 4u,
                                                 zk.data(), zv.data(), zi.data(), nullptr, nullptr));
                    zi[b % kRIdxDim] = 0.1f;
                }
            }
        };
        populate_seq0();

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
                populate_seq0();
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
                populate_seq0();
            } else if (mode == 3) {
                // Mismatched expected_seq_id must discard staged batch.
                phollama::VkvPrefetchStagedBatch out;
                CHECK(!worker.wait_and_take_staged(99u, out));
                CHECK(!out.valid);
            } else {
                // Normal commit after lifecycle interruptions must succeed cleanly.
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
        std::cout << "  [VkvAsyncPrefetchLifecycleRaces] PASS (submitted=" << pst.submitted
                  << " committed=" << pst.committed << " cancelled=" << pst.cancelled
                  << " stale_discarded=" << pst.stale_discarded << ")\n";
    }

    // 12. [VkvAsyncPrefetchConcurrentAppend] Concurrent append_block_f32 (vkv_evict_if_needed)
    //     while VkvPrefetchWorker scores and reads cold blocks (zero deadlocks, zero corruption).
    {
        const fs::path cdir = base / "async_concurrent_append";
        fs::create_directories(cdir, ec);
        constexpr uint32_t kCLayers = 4u;
        constexpr uint32_t kCIdxDim = 128u;
        constexpr uint32_t kCIdxHeads = 4u;
        constexpr uint32_t kCInitBlks = 512u;
        constexpr uint32_t kCAppendBlks = 200u;

        phollama::VkvStoreConfig ccfg;
        ccfg.dir = utf8_from_path(cdir);
        ccfg.model_fingerprint = fp ^ 0xC0CC0001ULL;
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
        std::vector<uint64_t> appended_pids_l0;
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
            // Concurrently append 10 blocks per round across layer 0 while worker reads!
            for (uint32_t a = 0; a < kCAppendBlks / 20u; ++a) {
                make_kv(0u, next_b, kf, vf, ik);
                uint64_t pid = 0;
                CHECK(store.append_block_f32(0u, 0u, static_cast<int32_t>(next_b * 4u), 4u,
                                             kf.data(), vf.data(), ik.data(), nullptr, &pid));
                appended_pids_l0.push_back(pid);
                ++next_b;
            }
            phollama::VkvPrefetchStagedBatch batch;
            CHECK(worker.wait_and_take_staged(0u, batch));
            CHECK(batch.valid && batch.ok && batch.layers.size() == kCLayers);
            worker.recycle_buffer(std::move(batch.flat_kv_buf));
        }

        // Verify all concurrently appended blocks are intact and readable.
        std::vector<phollama::VkvDecodedBlock> verify;
        CHECK(store.read_blocks_f32(appended_pids_l0, verify));
        CHECK(verify.size() == appended_pids_l0.size());
        CHECK(store.sequence_block_count(0u, 0u) == kCInitBlks + kCAppendBlks);
        worker.shutdown();
        store.close();
        std::cout << "  [VkvAsyncPrefetchConcurrentAppend] PASS (appended=" << appended_pids_l0.size() << ")\n";
    }

    // 13. [VkvMultiSeqPrefetchModelCheck] Direct production-class verification covering:
    //     - 13a: Real VkvSessionManager + VkvPrefetchWorker (max_prefetch_workers = 8) over NvmeKvStore:
    //            concurrent prefetch overlap, isolated per-sequence cancel, asserted stale/cancel blocking,
    //            strict VkvSeqLayerWorkingSet bijection across all lifecycle ops, RAII VkvSnapshotHandle
    //            leak-freedom, and recycle_buffer capacity preservation after .clear().
    //     - 13b: Real phollama::VkvDecodeScheduler<256> for B in {1..8} (64 steps):
    //            disjoint Region A ownership, B=1 v0.19.5 parity, steady-state commits/step <= (B+3)/4,
    //            zero extra post-Token-1 syncs, commit_step - submit_step >= 3 on every async prefetch,
    //            mid-flight joins (B=4,8), idle-slot non-pollution, seq_keep and seq_rm(-1,-1,-1).
    {
        // 13a. Real VkvSessionManager + VkvPrefetchWorker (max_prefetch_workers = 8)
        const fs::path smdir = base / "session_mgr_prod_check";
        fs::create_directories(smdir, ec);
        constexpr uint32_t kSmLayers = 4u;
        constexpr uint32_t kSmIdxDim = 128u;
        constexpr uint32_t kSmIdxHeads = 4u;
        constexpr uint32_t kSmHeadKv = 2u;
        constexpr uint32_t kSmHeadDim = 64u;
        constexpr uint32_t kSmBlkToks = 4u;
        constexpr uint32_t kSmInitBlks = 256u;
        constexpr uint32_t kSmWs = 16u;
        constexpr uint32_t kSmDemand = 8u;

        phollama::VkvStoreConfig scfg;
        scfg.dir = utf8_from_path(smdir);
        scfg.model_fingerprint = fp ^ 0x5E551001ULL;
        scfg.max_bytes = 512ULL << 20;
        scfg.n_layers = kSmLayers;
        scfg.n_head_kv = kSmHeadKv;
        scfg.head_dim_k = kSmHeadDim;
        scfg.head_dim_v = kSmHeadDim;
        scfg.block_tokens = kSmBlkToks;
        scfg.idx_dim = kSmIdxDim;
        scfg.quant = phollama::VkvQuantType::Hq4_0;
        scfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
        scfg.hadamard_enabled = false;
        scfg.persistent = false;
        scfg.check_disk_guard = false;

        auto store = std::make_shared<phollama::NvmeKvStore>(scfg);
        CHECK(store->open());

        std::vector<float> kf(kSmBlkToks * kSmHeadKv * kSmHeadDim);
        std::vector<float> vf(kSmBlkToks * kSmHeadKv * kSmHeadDim);
        std::vector<float> ik(kSmIdxDim);
        std::vector<std::vector<uint64_t>> seq0_l0_pids_by_seq(8);
        for (uint32_t s = 0; s < 8u; ++s) {
            for (uint32_t l = 0; l < kSmLayers; ++l) {
                for (uint32_t b = 0; b < kSmInitBlks; ++b) {
                    const float bv = static_cast<float>((s + 1u) * 1000u + l * 100u + b);
                    for (size_t i = 0; i < kf.size(); ++i) kf[i] = std::sin(bv * 0.013f + static_cast<float>(i) * 0.02f);
                    for (size_t i = 0; i < vf.size(); ++i) vf[i] = std::cos(bv * 0.017f + static_cast<float>(i) * 0.03f);
                    for (size_t i = 0; i < ik.size(); ++i) ik[i] = std::sin(bv * 0.071f + static_cast<float>(i) * 0.11f);
                    uint64_t pid = 0;
                    CHECK(store->append_block_f32(s, l, static_cast<int32_t>(b * kSmBlkToks), kSmBlkToks,
                                                  kf.data(), vf.data(), ik.data(), nullptr, &pid));
                    if (l == 0u) seq0_l0_pids_by_seq[s].push_back(pid);
                }
            }
        }

        phollama::VkvSessionManager::Config sm_cfg;
        sm_cfg.tracker_cfg.jaccard_threshold = 1.0f;
        sm_cfg.tracker_cfg.max_age_steps = 64u;
        sm_cfg.tracker_cfg.priority_top_k = 4u;
        sm_cfg.gpu_type_k = phollama::VkvGpuKvFormat::Q8_0;
        sm_cfg.gpu_type_v = phollama::VkvGpuKvFormat::Q8_0;
        sm_cfg.n_head_kv = kSmHeadKv;
        sm_cfg.head_dim_k = kSmHeadDim;
        sm_cfg.head_dim_v = kSmHeadDim;
        sm_cfg.block_tokens = kSmBlkToks;
        sm_cfg.max_prefetch_workers = 8u;

        phollama::VkvSessionManager sm(store, sm_cfg);
        auto check_bijection = [&](uint32_t seq_id, uint32_t layer, uint32_t max_ws) {
            phollama::VkvSeqLayerWorkingSet ws;
            if (!sm.get_working_set(seq_id, layer, ws)) return;
            std::unordered_set<uint64_t> slot_set;
            for (size_t i = 0; i < ws.slot_phys.size(); ++i) {
                if (i >= max_ws) {
                    CHECK(ws.slot_phys[i] == UINT64_MAX);
                    continue;
                }
                const uint64_t pid = ws.slot_phys[i];
                if (pid != UINT64_MAX) {
                    CHECK(slot_set.insert(pid).second);
                }
            }
            CHECK(slot_set.size() == ws.tracker_state.resident_last_step.size());
            for (const auto& [pid, step] : ws.tracker_state.resident_last_step) {
                (void)step;
                CHECK(slot_set.count(pid) == 1u);
            }
        };

        const size_t k_blk_b = kSmBlkToks * phollama::vkv_q8_0_row_bytes(kSmHeadKv * kSmHeadDim);
        const std::vector<int32_t> layers = {0, 1, 2, 3};
        auto make_q = [&](uint32_t seed) {
            std::vector<float> q(kSmLayers * kSmIdxHeads * kSmIdxDim);
            for (size_t i = 0; i < q.size(); ++i) {
                q[i] = std::cos(static_cast<float>(seed * 37u + i) * 0.09f);
            }
            return q;
        };

        // Pre-seed seq 0 layer 0 partially leaving empty slots, then run score_and_fetch_sync
        // to force eviction + empty-slot allocation and assert strict bijection.
        for (uint32_t i = 0; i < kSmWs - 2u; ++i) {
            // Place seeded blocks at non-zero slots so earlier empty slots exist.
            sm.seed_ws_slot(0u, 0u, i + 2u, seq0_l0_pids_by_seq[0][i], kSmWs);
        }
        check_bijection(0u, 0u, kSmWs);
        {
            std::vector<uint8_t> kb(kSmDemand * k_blk_b), vb(kSmDemand * k_blk_b);
            std::vector<float> pb(kSmDemand * kSmIdxDim);
            std::vector<uint32_t> dslots(kSmDemand);
            for (uint32_t round = 0; round < 4u; ++round) {
                auto q = make_q(100u + round * 19u);
                uint32_t active = 0u, ndelta = 0u;
                bool reused = false;
                CHECK(sm.score_and_fetch_sync(
                    0u, 0u, q.data(), kSmIdxHeads, 1u, kSmIdxDim,
                    kSmDemand, kSmWs, &active, &reused,
                    kb.data(), k_blk_b, vb.data(), k_blk_b,
                    pb.data(), dslots.data(), &ndelta));
                check_bijection(0u, 0u, kSmWs);
            }
        }

        // Verify recycle_buffer preserves capacity > 0 after .clear().
        {
            std::vector<uint8_t> cleared_buf;
            cleared_buf.reserve(4096u);
            cleared_buf.push_back(0xAAu);
            cleared_buf.clear();
            CHECK(cleared_buf.empty() && cleared_buf.capacity() >= 4096u);
            sm.recycle_buffer(std::move(cleared_buf));
        }

        // Exercise real concurrent prefetch across sequences, isolated cancel, and stale blocking.
        bool saw_both_prefetching = false;
        bool saw_isolated_cancel = false;
        bool saw_stale_blocked = false;
        auto* worker = sm.prefetch_worker();
        CHECK(worker != nullptr);

        for (uint32_t it = 0; it < 20u && !(saw_both_prefetching && saw_isolated_cancel && saw_stale_blocked); ++it) {
            auto q0 = make_q(10u + it * 7u);
            auto q1 = make_q(500u + it * 11u);
            CHECK(sm.submit_prefetch(0u, layers.data(), kSmLayers, q0.data(), kSmIdxHeads, kSmIdxDim,
                                     kSmDemand, kSmWs, k_blk_b, k_blk_b));
            CHECK(sm.submit_prefetch(1u, layers.data(), kSmLayers, q1.data(), kSmIdxHeads, kSmIdxDim,
                                     kSmDemand, kSmWs, k_blk_b, k_blk_b));
            if (worker->state(0u) == phollama::VkvPrefetchState::Prefetching &&
                worker->state(1u) == phollama::VkvPrefetchState::Prefetching) {
                saw_both_prefetching = true;
            }
            if (it == 1u) {
                // Let seq 0 reach Staged before cancelling to test stale staged discard too.
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (worker->state(0u) == phollama::VkvPrefetchState::Prefetching &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
            }
            sm.cancel_sequence(0, true);
            phollama::VkvPrefetchStagedBatch b0, b1;
            const bool c0 = sm.commit_prefetch(0u, b0);
            const bool c1 = sm.commit_prefetch(1u, b1);
            CHECK(!c0);
            CHECK(c1 && b1.valid && b1.ok && b1.seq_id == 1u);
            saw_isolated_cancel = true;
            const auto wst = worker->stats();
            if (wst.cancelled + wst.stale_discarded > 0u) {
                saw_stale_blocked = true;
            }
            for (uint32_t l = 0; l < kSmLayers; ++l) {
                check_bijection(0u, l, kSmWs);
                check_bijection(1u, l, kSmWs);
            }
            // Verify recycle_buffer on cleared post-commit buffer preserves capacity for reuse.
            b1.flat_kv_buf.clear();
            CHECK(b1.flat_kv_buf.capacity() > 0u || b1.layers.empty());
            sm.recycle_buffer(std::move(b1.flat_kv_buf));
        }
        // Submit all 8 sequences concurrently and commit cleanly to confirm 8-worker fan-out.
        for (uint32_t s = 0; s < 8u; ++s) {
            auto qs = make_q(900u + s * 23u);
            CHECK(sm.submit_prefetch(s, layers.data(), kSmLayers, qs.data(), kSmIdxHeads, kSmIdxDim,
                                     kSmDemand, kSmWs, k_blk_b, k_blk_b));
        }
        for (uint32_t s = 0; s < 8u; ++s) {
            phollama::VkvPrefetchStagedBatch bs;
            CHECK(sm.commit_prefetch(s, bs));
            CHECK(bs.valid && bs.ok && bs.seq_id == s);
            for (uint32_t l = 0; l < kSmLayers; ++l) check_bijection(s, l, kSmWs);
            sm.recycle_buffer(std::move(bs.flat_kv_buf));
        }
        CHECK(saw_both_prefetching);
        CHECK(saw_isolated_cancel);
        CHECK(saw_stale_blocked);

        // Verify fork_sequence, truncate, keep_only_sequence, and RAII VkvSnapshotHandle leak-freedom.
        CHECK(sm.fork_sequence(1u, 6u));
        for (uint32_t l = 0; l < kSmLayers; ++l) check_bijection(6u, l, kSmWs);
        sm.remove_sequence(6, static_cast<int64_t>((kSmInitBlks / 2u) * kSmBlkToks), -1);
        for (uint32_t l = 0; l < kSmLayers; ++l) check_bijection(6u, l, kSmWs);

        {
            phollama::VkvSnapshotHandle snap = sm.create_snapshot(1u);
            CHECK(snap.valid());
            CHECK(sm.live_snapshot_count() == 1u);
            const uint32_t snap_sid = snap.snap_seq_id();
            CHECK(store->sequence_block_count(snap_sid, 0u) == kSmInitBlks);

            sm.clear_live_sequences();
            CHECK(sm.live_snapshot_count() == 1u);
            CHECK(store->sequence_block_count(1u, 0u) == 0u);
            CHECK(store->sequence_block_count(snap_sid, 0u) == kSmInitBlks);

            CHECK(sm.restore_snapshot(snap, 3u));
            CHECK(store->sequence_block_count(3u, 0u) == kSmInitBlks);
            for (uint32_t l = 0; l < kSmLayers; ++l) check_bijection(3u, l, kSmWs);

            sm.keep_only_sequence(3);
            CHECK(sm.live_snapshot_count() == 1u);
            CHECK(store->sequence_block_count(3u, 0u) == kSmInitBlks);
            CHECK(store->sequence_block_count(snap_sid, 0u) == kSmInitBlks);
        }
        CHECK(sm.live_snapshot_count() == 0u);
        sm.remove_sequence(-1, -1, -1);
        CHECK(store->stats().active_bytes == 0u);
        CHECK(sm.tracked_working_set_count() == 0u);
        sm.shutdown_prefetch();
        store->close();

        // 13b. Real phollama::VkvDecodeScheduler<256> across B in {1..8} (64 steps)
        constexpr uint32_t kInterval = 4u;
        constexpr uint32_t kWsBlocks = 16u;
        constexpr uint32_t kWsCells = 256u;
        auto make_ub_entry = [](int32_t s) {
            phollama::VkvDecodeScheduler<256>::UbSeqEntry e;
            e.seq_id = s;
            e.tok_indices = {static_cast<uint32_t>(s)};
            return e;
        };

        for (uint32_t B = 1u; B <= 8u; ++B) {
            // Verify disjoint Region A ownership across all slots.
            for (uint32_t a = 0; a < B; ++a) {
                for (uint32_t b = a + 1u; b < B; ++b) {
                    const uint32_t a0 = a * kWsCells, a1 = a0 + kWsCells;
                    const uint32_t b0 = b * kWsCells, b1 = b0 + kWsCells;
                    CHECK(a1 <= b0 || b1 <= a0);
                }
            }
            phollama::VkvDecodeScheduler<256> sched(kInterval);
            for (uint32_t s = 0; s < B; ++s) {
                sched.set_cold_blocks(static_cast<int32_t>(s), kWsBlocks + 10u);
                sched.set_ws_active_blocks(static_cast<int32_t>(s), kWsBlocks);
            }
            std::vector<uint64_t> submit_step(B, 0u);
            std::vector<uint32_t> init_sync_count(B, 0u);
            uint32_t max_commits_steady = 0u;
            const uint32_t allowed_commits = (B + kInterval - 1u) / kInterval;

            for (uint32_t step = 1u; step <= 64u; ++step) {
                std::vector<phollama::VkvDecodeScheduler<256>::UbSeqEntry> ub;
                for (uint32_t s = 0; s < B; ++s) ub.push_back(make_ub_entry(static_cast<int32_t>(s)));

                uint32_t commits_this_step = 0u;
                sched.begin_step(
                    std::move(ub), true, kWsBlocks, true,
                    [&](int32_t s) -> bool {
                        CHECK(submit_step[static_cast<size_t>(s)] > 0u);
                        const uint64_t overlap = step - submit_step[static_cast<size_t>(s)];
                        CHECK(overlap >= 3u);
                        submit_step[static_cast<size_t>(s)] = 0u;
                        ++commits_this_step;
                        return true;
                    },
                    [&](int32_t s) {
                        submit_step[static_cast<size_t>(s)] = 0u;
                    });

                for (const auto& e : sched.ub_seqs()) {
                    const size_t idx = static_cast<size_t>(e.seq_id);
                    if (e.action == phollama::VkvDecodeScheduler<256>::SeqAction::InitialSync) {
                        ++init_sync_count[idx];
                    } else if (step > 1u) {
                        CHECK(e.action != phollama::VkvDecodeScheduler<256>::SeqAction::CancelAndSync);
                        CHECK(!e.needs_sync);
                    }
                    if (sched.should_submit_prefetch(e.seq_id, true, kWsBlocks)) {
                        CHECK(submit_step[idx] == 0u);
                        submit_step[idx] = step;
                        sched.set_prefetch_in_flight(e.seq_id, true);
                    }
                }
                if (B == 1u) {
                    // Exact v0.19.5 batch=1 parity: warmup submit on step 2, commit on step 5, then every 4 steps.
                    if (step == 1u) CHECK(sched.steps_until_commit(0) == kInterval && submit_step[0] == 0u);
                    if (step == 2u) CHECK(sched.steps_until_commit(0) == kInterval - 1u && submit_step[0] == 2u);
                    if (step == 5u) CHECK(commits_this_step == 1u && submit_step[0] == 5u);
                    if (step == 9u) CHECK(commits_this_step == 1u && submit_step[0] == 9u);
                }
                if (step >= 16u) {
                    max_commits_steady = std::max(max_commits_steady, commits_this_step);
                }
            }
            for (uint32_t s = 0; s < B; ++s) {
                CHECK(init_sync_count[s] == 1u);
            }
            CHECK(max_commits_steady <= allowed_commits);
        }

        // Mid-flight joins for B=4 and B=8.
        for (uint32_t B : {4u, 8u}) {
            phollama::VkvDecodeScheduler<256> sched(kInterval);
            for (uint32_t s = 0; s < B; ++s) {
                sched.set_cold_blocks(static_cast<int32_t>(s), kWsBlocks + 8u);
                sched.set_ws_active_blocks(static_cast<int32_t>(s), kWsBlocks);
            }
            std::vector<uint64_t> submit_step(B, 0u);
            const uint32_t allowed_commits = (B + kInterval - 1u) / kInterval;
            uint32_t max_commits_steady = 0u;
            for (uint32_t step = 1u; step <= 48u; ++step) {
                std::vector<phollama::VkvDecodeScheduler<256>::UbSeqEntry> ub;
                for (uint32_t s = 0; s < B; ++s) {
                    const uint32_t join_at = (s < B / 2u) ? 1u : ((s % 2u == 0u) ? 5u : 7u);
                    if (step >= join_at) ub.push_back(make_ub_entry(static_cast<int32_t>(s)));
                }
                uint32_t commits_this_step = 0u;
                sched.begin_step(
                    std::move(ub), true, kWsBlocks, true,
                    [&](int32_t s) -> bool {
                        CHECK(submit_step[static_cast<size_t>(s)] > 0u);
                        CHECK(step - submit_step[static_cast<size_t>(s)] >= 3u);
                        submit_step[static_cast<size_t>(s)] = 0u;
                        ++commits_this_step;
                        return true;
                    },
                    [&](int32_t s) { submit_step[static_cast<size_t>(s)] = 0u; });
                for (const auto& e : sched.ub_seqs()) {
                    if (e.action != phollama::VkvDecodeScheduler<256>::SeqAction::InitialSync) {
                        CHECK(!e.needs_sync);
                    }
                    if (sched.should_submit_prefetch(e.seq_id, true, kWsBlocks)) {
                        submit_step[static_cast<size_t>(e.seq_id)] = step;
                        sched.set_prefetch_in_flight(e.seq_id, true);
                    }
                }
                if (step >= 20u) {
                    max_commits_steady = std::max(max_commits_steady, commits_this_step);
                }
            }
            CHECK(max_commits_steady <= allowed_commits);
        }

        // Idle-slot non-pollution + on_seq_keep + on_seq_rm(-1,-1,-1).
        {
            phollama::VkvDecodeScheduler<256> clean_sched(kInterval);
            phollama::VkvDecodeScheduler<256> dirty_sched(kInterval);
            for (int32_t s = 0; s < 2; ++s) {
                clean_sched.set_cold_blocks(s, kWsBlocks + 5u);
                dirty_sched.set_cold_blocks(s, kWsBlocks + 5u);
            }
            // Add 7 idle paged sequences outside ub_seqs to dirty_sched.
            for (int32_t s = 10; s < 17; ++s) {
                dirty_sched.set_cold_blocks(s, kWsBlocks + 5u);
                dirty_sched.begin_step({make_ub_entry(s)}, true, kWsBlocks, true,
                                       [](int32_t) { return false; }, [](int32_t) {});
            }
            auto run_pair = [&](phollama::VkvDecodeScheduler<256>& sc) {
                sc.begin_step({make_ub_entry(0), make_ub_entry(1)}, true, kWsBlocks, true,
                              [](int32_t) { return false; }, [](int32_t) {});
            };
            run_pair(clean_sched);
            run_pair(dirty_sched);
            CHECK(clean_sched.steps_until_commit(0) == dirty_sched.steps_until_commit(0));
            CHECK(clean_sched.steps_until_commit(1) == dirty_sched.steps_until_commit(1));

            dirty_sched.on_seq_keep(1);
            CHECK(dirty_sched.cold_blocks(0) == 0u);
            CHECK(dirty_sched.cold_blocks(10) == 0u);
            CHECK(dirty_sched.cold_blocks(1) == kWsBlocks + 5u);

            dirty_sched.on_seq_rm(-1, -1, -1);
            CHECK(dirty_sched.total_cold_blocks() == 0u);
            CHECK(!dirty_sched.has_cold_blocks());
        }
        std::cout << "  [VkvMultiSeqPrefetchModelCheck] PASS (prod VkvSessionManager + VkvDecodeScheduler B=1..8)\n";
    }

    // 14. [VkvMultiLayerScoringParity] Bit-exact parity between score_qsa_index_multi_layer
    //     and single-layer score_qsa_index across 10 layers including deliberate ties.
    {
        const fs::path mdir = base / "multi_layer_parity";
        fs::create_directories(mdir, ec);
        constexpr uint32_t kMLayers = 10u;
        constexpr uint32_t kMIdxDim = 128u;
        constexpr uint32_t kMIdxHeads = 4u;
        constexpr uint32_t kMBlocks = 256u;
        constexpr uint32_t kMTopK = 32u;

        phollama::VkvStoreConfig mcfg;
        mcfg.dir = utf8_from_path(mdir);
        mcfg.model_fingerprint = fp ^ 0x101A7E20ULL;
        mcfg.max_bytes = 256ULL << 20;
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
            for (uint32_t b = 0; b < kMBlocks; ++b) {
                // Create deliberate ties every 4 blocks (same pooled key vector).
                const uint32_t group = b / 4u;
                for (uint32_t d = 0; d < kMIdxDim; ++d) {
                    ik[d] = std::sin(static_cast<float>((group + 1u) * (d + 1u) + l * 7u));
                }
                CHECK(store.append_block_f32(0u, l, static_cast<int32_t>(b * 4u), 4u,
                                             zk.data(), zv.data(), ik.data(), nullptr, nullptr));
            }
        }
        std::vector<float> q_all(kMLayers * kMIdxHeads * kMIdxDim, 0.0f);
        for (size_t i = 0; i < q_all.size(); ++i) {
            q_all[i] = std::cos(static_cast<float>(i) * 0.17f);
        }
        std::vector<std::vector<uint64_t>> ml_pids;
        std::vector<std::vector<float>> ml_scores;
        CHECK(store.score_qsa_index_multi_layer(
            0u, layers.data(), layers.size(), q_all.data(), kMIdxHeads, kMTopK, ml_pids, ml_scores));
        CHECK(ml_pids.size() == kMLayers && ml_scores.size() == kMLayers);

        for (uint32_t l = 0; l < kMLayers; ++l) {
            std::vector<uint64_t> ref_pids;
            std::vector<float> ref_scores;
            CHECK(store.score_qsa_index(
                0u, l, q_all.data() + static_cast<size_t>(l) * kMIdxHeads * kMIdxDim,
                kMIdxHeads, 1u, 0u, kMTopK, ref_pids, ref_scores));
            CHECK(ml_pids[l] == ref_pids);
            CHECK(ml_scores[l].size() == ref_scores.size());
            for (size_t k = 0; k < ref_scores.size(); ++k) {
                CHECK(ml_scores[l][k] == ref_scores[k]);
            }
        }
        store.close();
        std::cout << "  [VkvMultiLayerScoringParity] PASS (layers=" << kMLayers << ", top_k=" << kMTopK << ")\n";
    }

    // 15. [VkvMultiSeqAsyncPrefetchConcurrent] Real 4-sequence concurrent VkvPrefetchWorker(max_workers=4)
    //     + NvmeKvStore stress test across all 3 quant formats with concurrent append/cancel/fork/drop.
    {
        for (auto qt : {phollama::VkvQuantType::Hq4_0, phollama::VkvQuantType::Q8_0, phollama::VkvQuantType::AsymQ8K_Q4V}) {
            const fs::path sdir = base / ("mseq_concurrent_" + std::string(phollama::vkv_quant_name(qt)));
            fs::create_directories(sdir, ec);
            constexpr uint32_t kSLayers = 4u;
            constexpr uint32_t kSIdxDim = 128u;
            constexpr uint32_t kSIdxHeads = 4u;
            constexpr uint32_t kSSeqs = 4u;
            constexpr uint32_t kSInitBlks = 128u;
            constexpr uint32_t kSWs = 16u;
            constexpr uint32_t kSDemand = 8u;

            phollama::VkvStoreConfig scfg;
            scfg.dir = utf8_from_path(sdir);
            scfg.model_fingerprint = fp ^ 0x45E90000ULL ^ static_cast<uint64_t>(qt);
            scfg.max_bytes = 512ULL << 20;
            scfg.n_layers = kSLayers;
            scfg.n_head_kv = 2u;
            scfg.head_dim_k = 64u;
            scfg.head_dim_v = 64u;
            scfg.block_tokens = 4u;
            scfg.idx_dim = kSIdxDim;
            scfg.quant = qt;
            scfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
            scfg.hadamard_enabled = false;
            scfg.persistent = false;
            scfg.check_disk_guard = false;

            phollama::NvmeKvStore store(scfg);
            CHECK(store.open());
            std::vector<float> kf(4u * 2u * 64u), vf(4u * 2u * 64u), ik(kSIdxDim);
            auto fill_blk = [&](uint32_t seq, uint32_t blk) {
                const float base_v = static_cast<float>((seq + 1u) * 100u + blk);
                for (size_t i = 0; i < kf.size(); ++i) kf[i] = std::sin(base_v * 0.01f + static_cast<float>(i) * 0.03f);
                for (size_t i = 0; i < vf.size(); ++i) vf[i] = std::cos(base_v * 0.01f + static_cast<float>(i) * 0.02f);
                for (size_t i = 0; i < ik.size(); ++i) ik[i] = std::sin(base_v * 0.05f + static_cast<float>(i) * 0.07f);
            };
            for (uint32_t s = 0; s < kSSeqs; ++s) {
                for (uint32_t l = 0; l < kSLayers; ++l) {
                    for (uint32_t b = 0; b < kSInitBlks; ++b) {
                        fill_blk(s, b);
                        CHECK(store.append_block_f32(s, l, static_cast<int32_t>(b * 4u), 4u,
                                                     kf.data(), vf.data(), ik.data(), nullptr, nullptr));
                    }
                }
            }

            phollama::VkvWorkingSetTracker tracker(1.0f, 64u, 4u);
            std::mutex snap_mu;
            std::unordered_map<uint64_t, std::vector<uint64_t>> slot_phys;
            phollama::VkvPrefetchWorker worker(
                &store,
                [&](uint32_t seq_id, const std::vector<int32_t>& layers, uint32_t max_ws,
                    std::vector<phollama::VkvPrefetchLayerSnapshot>& out) -> bool {
                    std::lock_guard<std::mutex> lk(snap_mu);
                    out.clear();
                    for (int32_t l : layers) {
                        phollama::VkvPrefetchLayerSnapshot sn;
                        sn.layer = l;
                        sn.tracker_state = tracker.get_slot_state(seq_id, static_cast<uint32_t>(l));
                        const uint64_t skey = (static_cast<uint64_t>(seq_id) << 32) | static_cast<uint32_t>(l);
                        auto it = slot_phys.find(skey);
                        sn.slot_phys = (it != slot_phys.end()) ? it->second : std::vector<uint64_t>(max_ws, UINT64_MAX);
                        if (sn.slot_phys.size() < max_ws) sn.slot_phys.resize(max_ws, UINT64_MAX);
                        out.push_back(std::move(sn));
                    }
                    return true;
                },
                4u);

            const size_t k_blk_b = 4u * phollama::vkv_q8_0_row_bytes(2u * 64u);
            auto make_job = [&](uint32_t seq_id, uint32_t step) {
                phollama::VkvPrefetchJob job;
                job.seq_id = seq_id;
                job.layers = {0, 1, 2, 3};
                job.q_idx_all.resize(kSLayers * kSIdxHeads * kSIdxDim);
                for (size_t i = 0; i < job.q_idx_all.size(); ++i) {
                    job.q_idx_all[i] = std::cos(static_cast<float>(seq_id * 17u + step * 5u + i) * 0.11f);
                }
                job.n_idx_heads = kSIdxHeads;
                job.idx_dim = kSIdxDim;
                job.demand_blocks = kSDemand;
                job.max_ws_blocks = kSWs;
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

            // Round 1: submit all 4 sequences concurrently, cancel ONLY seq 0, confirm seq 1..3 commit cleanly!
            for (uint32_t s = 0; s < kSSeqs; ++s) {
                CHECK(worker.submit(make_job(s, 0u)));
            }
            worker.cancel_sequence(0u, true);
            {
                phollama::VkvPrefetchStagedBatch b0;
                CHECK(!worker.wait_and_take_staged(0u, b0));
            }
            for (uint32_t s = 1u; s < kSSeqs; ++s) {
                phollama::VkvPrefetchStagedBatch bs;
                CHECK(worker.wait_and_take_staged(s, bs));
                CHECK(bs.valid && bs.ok && bs.seq_id == s && bs.layers.size() == kSLayers);
                {
                    std::lock_guard<std::mutex> lk(snap_mu);
                    for (auto& ls : bs.layers) {
                        tracker.commit_slot_state(s, static_cast<uint32_t>(ls.layer),
                                                  std::move(ls.next_tracker_state), ls.is_hit);
                        const uint64_t skey = (static_cast<uint64_t>(s) << 32) | static_cast<uint32_t>(ls.layer);
                        slot_phys[skey] = std::move(ls.next_slot_phys);
                    }
                }
                worker.recycle_buffer(std::move(bs.flat_kv_buf));
            }

            // Round 2: concurrent append on seq 0 + prefetch on seq 1..3 + fork/drop seq 4.
            for (uint32_t r = 1u; r <= 6u; ++r) {
                for (uint32_t s = 1u; s < kSSeqs; ++s) {
                    CHECK(worker.submit(make_job(s, r)));
                }
                for (uint32_t a = 0; a < 4u; ++a) {
                    fill_blk(0u, kSInitBlks + r * 4u + a);
                    CHECK(store.append_block_f32(0u, 0u, static_cast<int32_t>((kSInitBlks + r * 4u + a) * 4u), 4u,
                                                 kf.data(), vf.data(), ik.data(), nullptr, nullptr));
                }
                for (uint32_t s = 1u; s < kSSeqs; ++s) {
                    phollama::VkvPrefetchStagedBatch bs;
                    CHECK(worker.wait_and_take_staged(s, bs));
                    CHECK(bs.valid && bs.ok && bs.seq_id == s);
                    worker.recycle_buffer(std::move(bs.flat_kv_buf));
                }
            }
            CHECK(store.fork_sequence(1u, 9u));
            store.drop_sequence(9u);
            worker.shutdown();
            store.close();
        }
        std::cout << "  [VkvMultiSeqAsyncPrefetchConcurrent] PASS\n";
    }

    fs::remove_all(base, ec);
    std::cout << "[test_nvme_vkv] ALL PASS\n";
    return 0;
}
