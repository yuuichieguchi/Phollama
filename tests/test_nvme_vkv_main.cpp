// Cross-platform standalone verification suite for NvmeKvStore Direct-I/O
// (macOS F_NOCACHE, Linux O_DIRECT + io_uring/pread, Windows FILE_FLAG_NO_BUFFERING).
// Zero POSIX-only headers so it builds and runs on macOS, Linux, and Windows.

#include "phollama/nvme_kv_store.hpp"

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

    fs::remove_all(base, ec);
    std::cout << "[test_nvme_vkv] ALL PASS\n";
    return 0;
}
