#include "phollama/nvme_kv_store.hpp"
#include "phollama/disk_cache_guard.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <malloc.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__) && defined(PHOLLAMA_HAS_IO_URING)
#include <liburing.h>
#endif

#if defined(PHOLLAMA_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

namespace phollama {

static size_t vkv_hw_physical_cores() {
    static const size_t s_hw_cores = []() -> size_t {
#if defined(__APPLE__)
        int32_t p_cores = 0;
        size_t sz = sizeof(p_cores);
        if (::sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, nullptr, 0) == 0 && p_cores > 0) {
            return std::clamp<size_t>(static_cast<size_t>(p_cores), 2u, 32u);
        }
        int32_t phys = 0;
        sz = sizeof(phys);
        if (::sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
            return std::clamp<size_t>(static_cast<size_t>(phys), 2u, 32u);
        }
#elif defined(__linux__)
        std::set<std::pair<int, int>> cores;
        std::error_code ec;
        const std::filesystem::path cpu_root("/sys/devices/system/cpu");
        if (std::filesystem::exists(cpu_root, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(cpu_root, ec)) {
                const std::string name = entry.path().filename().string();
                if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
                    !std::isdigit(static_cast<unsigned char>(name[3]))) {
                    continue;
                }
                std::ifstream pkg_f(entry.path() / "topology/physical_package_id");
                std::ifstream core_f(entry.path() / "topology/core_id");
                int pkg = -1, cid = -1;
                if ((pkg_f >> pkg) && (core_f >> cid) && pkg >= 0 && cid >= 0) {
                    cores.emplace(pkg, cid);
                }
            }
        }
        if (!cores.empty()) {
            return std::clamp<size_t>(cores.size(), 2u, 32u);
        }
#elif defined(_WIN32)
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len > 0) {
            std::vector<uint8_t> buf(len);
            if (GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                    &len)) {
                size_t count = 0;
                size_t off = 0;
                while (off + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= len) {
                    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                    if (info->Size == 0) break;
                    if (info->Relationship == RelationProcessorCore) ++count;
                    off += info->Size;
                }
                if (count > 0) {
                    return std::clamp<size_t>(count, 2u, 32u);
                }
            }
        }
#endif
        const unsigned hc = std::thread::hardware_concurrency();
        return std::clamp<size_t>(hc == 0 ? 4u : static_cast<size_t>(hc), 2u, 32u);
    }();
    return s_hw_cores;
}

static size_t vkv_detect_physical_cores() {
    if (const char* ev = std::getenv("PHOLLAMA_VKV_THREADS"); ev && *ev != '\0') {
        const long v = std::strtol(ev, nullptr, 10);
        if (v >= 1 && v <= 64) {
            return static_cast<size_t>(v);
        }
    }
    return vkv_hw_physical_cores();
}

// Scoped active-caller budget divider for bounded cross-OS CPU compute parallelism.
// A single active caller receives the full thread budget with zero mutex contention.
// K overlapping callers partition the budget so concurrent slices stay bounded.
struct VkvBudgetGuard {
    std::atomic<size_t>& counter;
    size_t granted = 1u;

    VkvBudgetGuard(std::atomic<size_t>& c, size_t total_budget) : counter(c) {
        const size_t active = counter.fetch_add(1u, std::memory_order_relaxed) + 1u;
        granted = std::max<size_t>(1u, total_budget / active);
    }
    ~VkvBudgetGuard() {
        counter.fetch_sub(1u, std::memory_order_relaxed);
    }
    VkvBudgetGuard(const VkvBudgetGuard&) = delete;
    VkvBudgetGuard& operator=(const VkvBudgetGuard&) = delete;
};

static std::atomic<size_t> g_vkv_active_cpu_jobs{0};
static std::atomic<size_t> g_vkv_active_io_jobs{0};

// Multi-caller work-sharing persistent worker pool (no call_mu_ serialization).
// Multiple VkvPrefetchWorker threads may submit concurrent TaskGroups simultaneously;
// persistent pool threads claim tasks lock-free via atomic indices while callers also help.
class VkvWorkerPool {
public:
    explicit VkvWorkerPool(size_t max_threads = 0) {
        if (max_threads == 0) {
            max_threads = vkv_detect_physical_cores();
        }
        max_threads_ = std::max<size_t>(1u, max_threads);
    }

    ~VkvWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    VkvWorkerPool(const VkvWorkerPool&) = delete;
    VkvWorkerPool& operator=(const VkvWorkerPool&) = delete;

    size_t max_threads() const { return max_threads_; }

    void parallel_for(size_t n_tasks, const std::function<void(size_t)>& fn, size_t max_concurrency = 0u) {
        if (n_tasks == 0u) return;
        const size_t eff_conc = (max_concurrency > 0u)
                                    ? std::min(max_concurrency, max_threads_)
                                    : max_threads_;
        if (n_tasks == 1u || eff_conc <= 1u) {
            for (size_t i = 0; i < n_tasks; ++i) fn(i);
            return;
        }

        auto group = std::make_shared<TaskGroup>();
        group->fn = &fn;
        group->total_tasks = n_tasks;
        group->max_helpers = std::min(n_tasks, eff_conc) - 1u;

        {
            std::lock_guard<std::mutex> lk(mu_);
            ensure_started_locked(std::min(n_tasks, max_threads_));
            if (workers_.empty()) {
                for (size_t i = 0; i < n_tasks; ++i) fn(i);
                return;
            }
            groups_.push_back(group);
        }
        if (group->max_helpers >= workers_.size()) {
            cv_work_.notify_all();
        } else {
            for (size_t i = 0; i < group->max_helpers; ++i) {
                cv_work_.notify_one();
            }
        }

        // Calling thread participates immediately with low wake latency.
        while (true) {
            const size_t idx = group->next_task.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= n_tasks) break;
            fn(idx);
            if (group->completed_tasks.fetch_add(1u, std::memory_order_release) + 1u == n_tasks) {
                std::lock_guard<std::mutex> lk(group->done_mu);
                group->done_cv.notify_all();
            }
        }

        // Wait until all tasks claimed by helpers have finished executing.
        if (group->completed_tasks.load(std::memory_order_acquire) < n_tasks) {
            std::unique_lock<std::mutex> lk(group->done_mu);
            group->done_cv.wait(lk, [&]() {
                return group->completed_tasks.load(std::memory_order_acquire) >= n_tasks;
            });
        }
        // Detach completed group from queue if still present.
        {
            std::lock_guard<std::mutex> lk(mu_);
            groups_.erase(
                std::remove(groups_.begin(), groups_.end(), group),
                groups_.end());
        }
    }

private:
    struct TaskGroup {
        const std::function<void(size_t)>* fn = nullptr;
        size_t total_tasks = 0u;
        size_t max_helpers = 0u;
        std::atomic<size_t> next_task{0u};
        std::atomic<size_t> completed_tasks{0u};
        std::atomic<size_t> active_helpers{0u};
        std::mutex done_mu;
        std::condition_variable done_cv;
    };

    void ensure_started_locked(size_t desired_total) {
        const size_t desired_bg = (desired_total > 1u) ? (desired_total - 1u) : 0u;
        while (workers_.size() < desired_bg) {
            workers_.emplace_back([this]() {
                while (true) {
                    std::shared_ptr<TaskGroup> group;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_work_.wait(lk, [this]() {
                            if (stop_) return true;
                            for (const auto& g : groups_) {
                                if (g->next_task.load(std::memory_order_relaxed) < g->total_tasks &&
                                    g->active_helpers.load(std::memory_order_relaxed) < g->max_helpers) {
                                    return true;
                                }
                            }
                            return false;
                        });
                        if (stop_) return;
                        for (auto it = groups_.begin(); it != groups_.end();) {
                            auto& g = *it;
                            if (g->next_task.load(std::memory_order_relaxed) >= g->total_tasks) {
                                it = groups_.erase(it);
                                continue;
                            }
                            if (g->active_helpers.load(std::memory_order_relaxed) < g->max_helpers) {
                                g->active_helpers.fetch_add(1u, std::memory_order_relaxed);
                                group = g;
                                break;
                            }
                            ++it;
                        }
                    }
                    if (!group) continue;
                    const size_t total = group->total_tasks;
                    const auto* fn = group->fn;
                    while (true) {
                        const size_t idx = group->next_task.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= total) break;
                        (*fn)(idx);
                        if (group->completed_tasks.fetch_add(1u, std::memory_order_release) + 1u == total) {
                            std::lock_guard<std::mutex> lk(group->done_mu);
                            group->done_cv.notify_all();
                        }
                    }
                    group->active_helpers.fetch_sub(1u, std::memory_order_relaxed);
                }
            });
        }
    }

    size_t max_threads_ = 4u;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::vector<std::thread> workers_;
    std::vector<std::shared_ptr<TaskGroup>> groups_;
    bool stop_ = false;
};

namespace {

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#define VKV_TARGET_AVX2_FMA __declspec(noinline)
#define VKV_TARGET_AVX2_FMA_INLINE __forceinline
#define VKV_RESTRICT __restrict
#else
#define VKV_TARGET_AVX2_FMA __attribute__((target("avx2,fma"), noinline))
#define VKV_TARGET_AVX2_FMA_INLINE __attribute__((target("avx2,fma"), always_inline)) inline
#define VKV_RESTRICT __restrict__
#endif

bool vkv_cpu_has_avx2_fma() {
    static const bool s_has = []() -> bool {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
        int info[4] = {};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        eax = static_cast<unsigned int>(info[0]);
        ebx = static_cast<unsigned int>(info[1]);
        ecx = static_cast<unsigned int>(info[2]);
        edx = static_cast<unsigned int>(info[3]);
#else
        if (__get_cpuid_max(0, nullptr) < 7) return false;
        __cpuid(1, eax, ebx, ecx, edx);
#endif
        const bool has_fma = (ecx & (1u << 12)) != 0u;
        const bool has_osxsave = (ecx & (1u << 27)) != 0u;
        const bool has_avx = (ecx & (1u << 28)) != 0u;
        if (!has_fma || !has_osxsave || !has_avx) return false;
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned int xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        const unsigned long long xcr0 = (static_cast<unsigned long long>(xhi) << 32) | xlo;
#endif
        if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
#if defined(_MSC_VER)
        __cpuidex(info, 7, 0);
        ebx = static_cast<unsigned int>(info[1]);
#else
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
#endif
        return (ebx & (1u << 5)) != 0u;
    }();
    return s_has;
}
#endif // x86_64

#if defined(_WIN32)
bool win_set_file_size(HANDLE h, uint64_t new_size) {
    if (!h) return false;
    FILE_END_OF_FILE_INFO eof{};
    eof.EndOfFile.QuadPart = static_cast<LONGLONG>(new_size);
    return SetFileInformationByHandle(h, FileEndOfFileInfo, &eof, sizeof(eof)) != 0;
}

bool win_overlapped_rw(HANDLE h, bool is_write, void* buf, size_t nbytes, uint64_t offset, bool overlapped) {
    if (!h) return false;
    if (nbytes == 0) return true;
    struct WinThreadEvent {
        HANDLE ev = nullptr;
        WinThreadEvent() { ev = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
        ~WinThreadEvent() { if (ev) CloseHandle(ev); }
        WinThreadEvent(const WinThreadEvent&) = delete;
        WinThreadEvent& operator=(const WinThreadEvent&) = delete;
    };
    thread_local WinThreadEvent tl_ev;

    auto* ptr = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        OVERLAPPED ov{};
        const uint64_t cur = offset + done;
        ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 64ULL << 20));
        if (overlapped) {
            if (!tl_ev.ev) return false;
            ResetEvent(tl_ev.ev);
            ov.hEvent = tl_ev.ev;
            const BOOL ok = is_write
                                ? WriteFile(h, ptr + done, chunk, nullptr, &ov)
                                : ReadFile(h, ptr + done, chunk, nullptr, &ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                return false;
            }
            DWORD xfer = 0;
            if (!GetOverlappedResult(h, &ov, &xfer, TRUE) || xfer == 0) {
                return false;
            }
            done += xfer;
        } else {
            DWORD xfer = 0;
            const BOOL ok = is_write
                                ? WriteFile(h, ptr + done, chunk, &xfer, &ov)
                                : ReadFile(h, ptr + done, chunk, &xfer, &ov);
            if (!ok || xfer == 0) return false;
            done += xfer;
        }
    }
    return true;
}
#endif

constexpr uint64_t kVkvSectorBytes = static_cast<uint64_t>(kVkvDirectIoAlign);

#if defined(__x86_64__) || defined(_M_X64)
VKV_TARGET_AVX2_FMA
float vkv_hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

VKV_TARGET_AVX2_FMA
void vkv_score_qsa_single_range_avx2_fma(
    const uint64_t* pids,
    size_t lo,
    size_t hi,
    const uint8_t* phys_qsa_q8,
    size_t q8_row_b,
    const float* q_idx,
    uint32_t n_idx_heads,
    size_t idx_dim,
    float inv_sqrt_d,
    std::pair<float, uint64_t>* scored) {
    const size_t n_sb = idx_dim / 32u;
    for (size_t i = lo; i < hi; ++i) {
        const uint64_t pid = pids[i];
        const uint8_t* krec = phys_qsa_q8 + static_cast<size_t>(pid) * q8_row_b;
        __m256 hacc[8];
        for (uint32_t h = 0; h < n_idx_heads; ++h) hacc[h] = _mm256_setzero_ps();
        for (size_t sb = 0; sb < n_sb; ++sb) {
            const uint8_t* sb_ptr = krec + sb * 34u;
            uint16_t d16 = 0;
            std::memcpy(&d16, sb_ptr, 2u);
            const __m256 dv = _mm256_set1_ps(vkv_f16_to_f32(d16));
            const __m256 kf0 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb_ptr + 2u))));
            const __m256 kf1 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb_ptr + 10u))));
            const __m256 kf2 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb_ptr + 18u))));
            const __m256 kf3 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb_ptr + 26u))));
            const size_t q_off = sb * 32u;
            for (uint32_t h = 0; h < n_idx_heads; ++h) {
                const float* qv = q_idx + static_cast<size_t>(h) * idx_dim + q_off;
                __m256 s = _mm256_mul_ps(_mm256_loadu_ps(qv + 0u), kf0);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(qv + 8u), kf1, s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(qv + 16u), kf2, s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(qv + 24u), kf3, s);
                hacc[h] = _mm256_fmadd_ps(s, dv, hacc[h]);
            }
        }
        float sum_h = 0.0f;
        for (uint32_t h = 0; h < n_idx_heads; ++h) {
            const float dot = vkv_hsum256_ps(hacc[h]);
            if (dot > 0.0f) sum_h += dot;
        }
        scored[i] = {sum_h * inv_sqrt_d, pid};
    }
}

#endif // x86_64

// Cache-tiled, B-packed 2D register-blocked microkernels for vkv_sgemm_nt.
// KC=256 handles K=128 in a single pass with zero C read-modify-write.
// NC=128 is a multiple of both x86_64 NR=16 and ARM64 NR=8 (max 128 KiB B_pack).
constexpr size_t kVkvSgemmKC = 256u;
constexpr size_t kVkvSgemmNC = 128u;
constexpr uint32_t kVkvSgemmMC = 96u;

struct VkvSgemmPackBuf {
    float* ptr = nullptr;
    size_t cap_floats = 0;

    ~VkvSgemmPackBuf() { release(); }

    void release() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap_floats = 0;
        }
    }

    float* ensure(size_t n_floats) {
        if (n_floats <= cap_floats && ptr != nullptr) return ptr;
        void* raw = nullptr;
        const size_t n_bytes = n_floats * sizeof(float);
#if defined(_WIN32)
        raw = _aligned_malloc(n_bytes, 64u);
        if (!raw) return nullptr;
#else
        if (::posix_memalign(&raw, 64u, n_bytes) != 0 || !raw) return nullptr;
#endif
        release();
        ptr = static_cast<float*>(raw);
        cap_floats = n_floats;
        return ptr;
    }
};

float* vkv_sgemm_thread_pack_buf(size_t n_floats) {
    thread_local VkvSgemmPackBuf tl_pack;
    return tl_pack.ensure(n_floats);
}

#if defined(__x86_64__) || defined(_M_X64)
VKV_TARGET_AVX2_FMA
void vkv_pack_b_panel16_avx2_fma(
    const float* B,
    size_t K,
    size_t j0,
    size_t k0,
    size_t kc,
    size_t nr,
    float* dst) {
    if (nr == 16u) {
        size_t d = 0;
        for (; d + 8u <= kc; d += 8u) {
            const size_t kd = k0 + d;
            // Lower 8 rows (j0 + 0..7) x 8 cols -> dst[(d+0..7)*16 + 0..7]
            {
                const __m256 r0 = _mm256_loadu_ps(B + (j0 + 0u) * K + kd);
                const __m256 r1 = _mm256_loadu_ps(B + (j0 + 1u) * K + kd);
                const __m256 r2 = _mm256_loadu_ps(B + (j0 + 2u) * K + kd);
                const __m256 r3 = _mm256_loadu_ps(B + (j0 + 3u) * K + kd);
                const __m256 r4 = _mm256_loadu_ps(B + (j0 + 4u) * K + kd);
                const __m256 r5 = _mm256_loadu_ps(B + (j0 + 5u) * K + kd);
                const __m256 r6 = _mm256_loadu_ps(B + (j0 + 6u) * K + kd);
                const __m256 r7 = _mm256_loadu_ps(B + (j0 + 7u) * K + kd);

                const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
                const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
                const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
                const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
                const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

                const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

                _mm256_store_ps(dst + (d + 0u) * 16u + 0u, _mm256_permute2f128_ps(s0, s4, 0x20));
                _mm256_store_ps(dst + (d + 1u) * 16u + 0u, _mm256_permute2f128_ps(s1, s5, 0x20));
                _mm256_store_ps(dst + (d + 2u) * 16u + 0u, _mm256_permute2f128_ps(s2, s6, 0x20));
                _mm256_store_ps(dst + (d + 3u) * 16u + 0u, _mm256_permute2f128_ps(s3, s7, 0x20));
                _mm256_store_ps(dst + (d + 4u) * 16u + 0u, _mm256_permute2f128_ps(s0, s4, 0x31));
                _mm256_store_ps(dst + (d + 5u) * 16u + 0u, _mm256_permute2f128_ps(s1, s5, 0x31));
                _mm256_store_ps(dst + (d + 6u) * 16u + 0u, _mm256_permute2f128_ps(s2, s6, 0x31));
                _mm256_store_ps(dst + (d + 7u) * 16u + 0u, _mm256_permute2f128_ps(s3, s7, 0x31));
            }
            // Upper 8 rows (j0 + 8..15) x 8 cols -> dst[(d+0..7)*16 + 8..15]
            {
                const __m256 r0 = _mm256_loadu_ps(B + (j0 + 8u) * K + kd);
                const __m256 r1 = _mm256_loadu_ps(B + (j0 + 9u) * K + kd);
                const __m256 r2 = _mm256_loadu_ps(B + (j0 + 10u) * K + kd);
                const __m256 r3 = _mm256_loadu_ps(B + (j0 + 11u) * K + kd);
                const __m256 r4 = _mm256_loadu_ps(B + (j0 + 12u) * K + kd);
                const __m256 r5 = _mm256_loadu_ps(B + (j0 + 13u) * K + kd);
                const __m256 r6 = _mm256_loadu_ps(B + (j0 + 14u) * K + kd);
                const __m256 r7 = _mm256_loadu_ps(B + (j0 + 15u) * K + kd);

                const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
                const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
                const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
                const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
                const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

                const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

                _mm256_store_ps(dst + (d + 0u) * 16u + 8u, _mm256_permute2f128_ps(s0, s4, 0x20));
                _mm256_store_ps(dst + (d + 1u) * 16u + 8u, _mm256_permute2f128_ps(s1, s5, 0x20));
                _mm256_store_ps(dst + (d + 2u) * 16u + 8u, _mm256_permute2f128_ps(s2, s6, 0x20));
                _mm256_store_ps(dst + (d + 3u) * 16u + 8u, _mm256_permute2f128_ps(s3, s7, 0x20));
                _mm256_store_ps(dst + (d + 4u) * 16u + 8u, _mm256_permute2f128_ps(s0, s4, 0x31));
                _mm256_store_ps(dst + (d + 5u) * 16u + 8u, _mm256_permute2f128_ps(s1, s5, 0x31));
                _mm256_store_ps(dst + (d + 6u) * 16u + 8u, _mm256_permute2f128_ps(s2, s6, 0x31));
                _mm256_store_ps(dst + (d + 7u) * 16u + 8u, _mm256_permute2f128_ps(s3, s7, 0x31));
            }
        }
        for (; d < kc; ++d) {
            const size_t kd = k0 + d;
            float* out = dst + d * 16u;
            for (size_t j = 0; j < 16u; ++j) {
                out[j] = B[(j0 + j) * K + kd];
            }
        }
        return;
    }

    for (size_t d = 0; d < kc; ++d) {
        const size_t kd = k0 + d;
        float* out = dst + d * 16u;
        size_t j = 0;
        for (; j < nr; ++j) {
            out[j] = B[(j0 + j) * K + kd];
        }
        for (; j < 16u; ++j) {
            out[j] = 0.0f;
        }
    }
}

VKV_TARGET_AVX2_FMA_INLINE
void vkv_store_row16_avx2_fma(float* dst, __m256 c0, __m256 c1, size_t nr, bool accum_c) {
    if (nr == 16u) {
        if (accum_c) {
            c0 = _mm256_add_ps(_mm256_loadu_ps(dst + 0u), c0);
            c1 = _mm256_add_ps(_mm256_loadu_ps(dst + 8u), c1);
        }
        _mm256_storeu_ps(dst + 0u, c0);
        _mm256_storeu_ps(dst + 8u, c1);
        return;
    }
    float tmp[16];
    _mm256_storeu_ps(tmp + 0u, c0);
    _mm256_storeu_ps(tmp + 8u, c1);
    if (accum_c) {
        for (size_t j = 0; j < nr; ++j) dst[j] += tmp[j];
    } else {
        for (size_t j = 0; j < nr; ++j) dst[j] = tmp[j];
    }
}

VKV_TARGET_AVX2_FMA
void vkv_sgemm_micro_6x16_avx2_fma(
    size_t kc,
    const float* VKV_RESTRICT a0,
    size_t lda,
    const float* VKV_RESTRICT bp,
    float* VKV_RESTRICT c0,
    size_t ldc,
    size_t nr,
    bool accum_c) {
    const float* VKV_RESTRICT a3 = a0 + 3u * lda;

    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    size_t k = kc;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (; k >= 4u; k -= 4u) {
        {
            const __m256 b0 = _mm256_load_ps(bp + 0u);
            const __m256 b1 = _mm256_load_ps(bp + 8u);
            __m256 av = _mm256_broadcast_ss(a0 + 0u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 0u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a0 + 2u * lda + 0u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a3 + 0u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
            av = _mm256_broadcast_ss(a3 + lda + 0u);
            c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
            av = _mm256_broadcast_ss(a3 + 2u * lda + 0u);
            c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
        }
        {
            const __m256 b0 = _mm256_load_ps(bp + 16u);
            const __m256 b1 = _mm256_load_ps(bp + 24u);
            __m256 av = _mm256_broadcast_ss(a0 + 1u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 1u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a0 + 2u * lda + 1u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a3 + 1u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
            av = _mm256_broadcast_ss(a3 + lda + 1u);
            c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
            av = _mm256_broadcast_ss(a3 + 2u * lda + 1u);
            c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
        }
        {
            const __m256 b0 = _mm256_load_ps(bp + 32u);
            const __m256 b1 = _mm256_load_ps(bp + 40u);
            __m256 av = _mm256_broadcast_ss(a0 + 2u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 2u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a0 + 2u * lda + 2u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a3 + 2u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
            av = _mm256_broadcast_ss(a3 + lda + 2u);
            c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
            av = _mm256_broadcast_ss(a3 + 2u * lda + 2u);
            c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
        }
        {
            const __m256 b0 = _mm256_load_ps(bp + 48u);
            const __m256 b1 = _mm256_load_ps(bp + 56u);
            __m256 av = _mm256_broadcast_ss(a0 + 3u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 3u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a0 + 2u * lda + 3u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a3 + 3u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
            av = _mm256_broadcast_ss(a3 + lda + 3u);
            c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
            av = _mm256_broadcast_ss(a3 + 2u * lda + 3u);
            c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
        }
        a0 += 4u;
        a3 += 4u;
        bp += 64u;
    }
    for (; k > 0u; --k) {
        const __m256 b0 = _mm256_load_ps(bp + 0u);
        const __m256 b1 = _mm256_load_ps(bp + 8u);
        __m256 av = _mm256_broadcast_ss(a0);
        c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a0 + lda);
        c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a0 + 2u * lda);
        c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a3);
        c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        av = _mm256_broadcast_ss(a3 + lda);
        c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
        av = _mm256_broadcast_ss(a3 + 2u * lda);
        c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
        ++a0;
        ++a3;
        bp += 16u;
    }

    vkv_store_row16_avx2_fma(c0 + 0u * ldc, c00, c01, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 1u * ldc, c10, c11, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 2u * ldc, c20, c21, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 3u * ldc, c30, c31, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 4u * ldc, c40, c41, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 5u * ldc, c50, c51, nr, accum_c);
}

VKV_TARGET_AVX2_FMA
void vkv_sgemm_micro_4x16_avx2_fma(
    size_t kc,
    const float* VKV_RESTRICT a0,
    size_t lda,
    const float* VKV_RESTRICT bp,
    float* VKV_RESTRICT c0,
    size_t ldc,
    size_t nr,
    bool accum_c) {
    const float* VKV_RESTRICT a2 = a0 + 2u * lda;

    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    size_t k = kc;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (; k >= 4u; k -= 4u) {
        {
            const __m256 b0 = _mm256_load_ps(bp + 0u);
            const __m256 b1 = _mm256_load_ps(bp + 8u);
            __m256 av = _mm256_broadcast_ss(a0 + 0u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 0u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a2 + 0u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a2 + lda + 0u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        }
        {
            const __m256 b0 = _mm256_load_ps(bp + 16u);
            const __m256 b1 = _mm256_load_ps(bp + 24u);
            __m256 av = _mm256_broadcast_ss(a0 + 1u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 1u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a2 + 1u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a2 + lda + 1u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        }
        {
            const __m256 b0 = _mm256_load_ps(bp + 32u);
            const __m256 b1 = _mm256_load_ps(bp + 40u);
            __m256 av = _mm256_broadcast_ss(a0 + 2u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 2u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a2 + 2u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a2 + lda + 2u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        }
        {
            const __m256 b0 = _mm256_load_ps(bp + 48u);
            const __m256 b1 = _mm256_load_ps(bp + 56u);
            __m256 av = _mm256_broadcast_ss(a0 + 3u);
            c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a0 + lda + 3u);
            c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a2 + 3u);
            c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a2 + lda + 3u);
            c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        }
        a0 += 4u;
        a2 += 4u;
        bp += 64u;
    }
    for (; k > 0u; --k) {
        const __m256 b0 = _mm256_load_ps(bp + 0u);
        const __m256 b1 = _mm256_load_ps(bp + 8u);
        __m256 av = _mm256_broadcast_ss(a0);
        c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a0 + lda);
        c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a2);
        c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a2 + lda);
        c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        ++a0;
        ++a2;
        bp += 16u;
    }

    vkv_store_row16_avx2_fma(c0 + 0u * ldc, c00, c01, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 1u * ldc, c10, c11, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 2u * ldc, c20, c21, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 3u * ldc, c30, c31, nr, accum_c);
}

VKV_TARGET_AVX2_FMA
void vkv_sgemm_micro_2x16_avx2_fma(
    size_t kc,
    const float* VKV_RESTRICT a0,
    size_t lda,
    const float* VKV_RESTRICT bp,
    float* VKV_RESTRICT c0,
    size_t ldc,
    size_t nr,
    bool accum_c) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();

    for (size_t k = 0u; k < kc; ++k) {
        const __m256 b0 = _mm256_load_ps(bp + 0u);
        const __m256 b1 = _mm256_load_ps(bp + 8u);
        __m256 av = _mm256_broadcast_ss(a0 + k);
        c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a0 + lda + k);
        c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        bp += 16u;
    }

    vkv_store_row16_avx2_fma(c0 + 0u * ldc, c00, c01, nr, accum_c);
    vkv_store_row16_avx2_fma(c0 + 1u * ldc, c10, c11, nr, accum_c);
}

VKV_TARGET_AVX2_FMA
void vkv_sgemm_micro_1x16_avx2_fma(
    size_t kc,
    const float* VKV_RESTRICT a0,
    const float* VKV_RESTRICT bp,
    float* VKV_RESTRICT c0,
    size_t nr,
    bool accum_c) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();

    for (size_t k = 0u; k < kc; ++k) {
        const __m256 b0 = _mm256_load_ps(bp + 0u);
        const __m256 b1 = _mm256_load_ps(bp + 8u);
        const __m256 av = _mm256_broadcast_ss(a0 + k);
        c00 = _mm256_fmadd_ps(av, b0, c00);
        c01 = _mm256_fmadd_ps(av, b1, c01);
        bp += 16u;
    }

    vkv_store_row16_avx2_fma(c0, c00, c01, nr, accum_c);
}

VKV_TARGET_AVX2_FMA
void vkv_sgemm_nt_small_m_avx2_fma(
    size_t N,
    size_t K,
    const float* A,
    const float* B,
    float* C,
    uint32_t m_lo,
    uint32_t m_hi,
    size_t i_lo,
    size_t i_hi) {
    for (uint32_t m = m_lo; m < m_hi; ++m) {
        const float* qv = A + static_cast<size_t>(m) * K;
        float* out_row = C + static_cast<size_t>(m) * N;
        size_t i = i_lo;
        for (; i + 4u <= i_hi; i += 4u) {
            const float* k0 = B + (i + 0u) * K;
            const float* k1 = B + (i + 1u) * K;
            const float* k2 = B + (i + 2u) * K;
            const float* k3 = B + (i + 3u) * K;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            size_t d = 0;
            for (; d + 8u <= K; d += 8u) {
                const __m256 q = _mm256_loadu_ps(qv + d);
                a0 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k0 + d), a0);
                a1 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k1 + d), a1);
                a2 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k2 + d), a2);
                a3 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k3 + d), a3);
            }
            float s0 = vkv_hsum256_ps(a0);
            float s1 = vkv_hsum256_ps(a1);
            float s2 = vkv_hsum256_ps(a2);
            float s3 = vkv_hsum256_ps(a3);
            for (; d < K; ++d) {
                const float q = qv[d];
                s0 += q * k0[d];
                s1 += q * k1[d];
                s2 += q * k2[d];
                s3 += q * k3[d];
            }
            out_row[i + 0u] = s0;
            out_row[i + 1u] = s1;
            out_row[i + 2u] = s2;
            out_row[i + 3u] = s3;
        }
        for (; i < i_hi; ++i) {
            const float* kv = B + i * K;
            __m256 a = _mm256_setzero_ps();
            size_t d = 0;
            for (; d + 8u <= K; d += 8u) {
                a = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), _mm256_loadu_ps(kv + d), a);
            }
            float s = vkv_hsum256_ps(a);
            for (; d < K; ++d) s += qv[d] * kv[d];
            out_row[i] = s;
        }
    }
}

VKV_TARGET_AVX2_FMA
void vkv_sgemm_nt_cols_avx2_fma(
    size_t N,
    size_t K,
    const float* A,
    const float* B,
    float* C,
    uint32_t m_lo,
    uint32_t m_hi,
    size_t i_lo,
    size_t i_hi) {
    if (m_hi <= m_lo || i_hi <= i_lo) return;
    if ((m_hi - m_lo) <= 3u) {
        vkv_sgemm_nt_small_m_avx2_fma(N, K, A, B, C, m_lo, m_hi, i_lo, i_hi);
        return;
    }
    float* b_pack = vkv_sgemm_thread_pack_buf(kVkvSgemmNC * kVkvSgemmKC);
    if (!b_pack) {
        vkv_sgemm_nt_small_m_avx2_fma(N, K, A, B, C, m_lo, m_hi, i_lo, i_hi);
        return;
    }

    for (size_t j0 = i_lo; j0 < i_hi; j0 += kVkvSgemmNC) {
        const size_t nc = std::min(kVkvSgemmNC, i_hi - j0);
        const size_t n_panels = (nc + 15u) / 16u;
        for (size_t k0 = 0u; k0 < K; k0 += kVkvSgemmKC) {
            const size_t kc = std::min(kVkvSgemmKC, K - k0);
            const bool accum_c = (k0 > 0u);
            for (size_t p = 0u; p < n_panels; ++p) {
                const size_t pj = j0 + p * 16u;
                const size_t nr = std::min<size_t>(16u, i_hi - pj);
                vkv_pack_b_panel16_avx2_fma(B, K, pj, k0, kc, nr, b_pack + p * kc * 16u);
            }
            for (uint32_t ic = m_lo; ic < m_hi; ic += kVkvSgemmMC) {
                const uint32_t m_end = std::min(m_hi, ic + kVkvSgemmMC);
                for (size_t p = 0u; p < n_panels; ++p) {
                    const size_t pj = j0 + p * 16u;
                    const size_t nr = std::min<size_t>(16u, i_hi - pj);
                    const float* bp = b_pack + p * kc * 16u;
                    uint32_t m = ic;
                    for (; m + 6u <= m_end; m += 6u) {
                        vkv_sgemm_micro_6x16_avx2_fma(
                            kc, A + static_cast<size_t>(m) * K + k0, K, bp,
                            C + static_cast<size_t>(m) * N + pj, N, nr, accum_c);
                    }
                    if (m + 4u <= m_end) {
                        vkv_sgemm_micro_4x16_avx2_fma(
                            kc, A + static_cast<size_t>(m) * K + k0, K, bp,
                            C + static_cast<size_t>(m) * N + pj, N, nr, accum_c);
                        m += 4u;
                    }
                    if (m + 2u <= m_end) {
                        vkv_sgemm_micro_2x16_avx2_fma(
                            kc, A + static_cast<size_t>(m) * K + k0, K, bp,
                            C + static_cast<size_t>(m) * N + pj, N, nr, accum_c);
                        m += 2u;
                    }
                    if (m < m_end) {
                        vkv_sgemm_micro_1x16_avx2_fma(
                            kc, A + static_cast<size_t>(m) * K + k0, bp,
                            C + static_cast<size_t>(m) * N + pj, nr, accum_c);
                    }
                }
            }
        }
    }
}
#endif // x86_64

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
inline void vkv_pack_b_panel8_neon(
    const float* B,
    size_t K,
    size_t j0,
    size_t k0,
    size_t kc,
    size_t nr,
    float* dst) {
    if (nr == 8u) {
        size_t d = 0;
        for (; d + 4u <= kc; d += 4u) {
            const size_t kd = k0 + d;
            // Lower 4 rows (j0 + 0..3) x 4 cols -> dst[(d+0..3)*8 + 0..3]
            {
                const float32x4_t r0 = vld1q_f32(B + (j0 + 0u) * K + kd);
                const float32x4_t r1 = vld1q_f32(B + (j0 + 1u) * K + kd);
                const float32x4_t r2 = vld1q_f32(B + (j0 + 2u) * K + kd);
                const float32x4_t r3 = vld1q_f32(B + (j0 + 3u) * K + kd);
                const float32x4_t t0 = vtrn1q_f32(r0, r1);
                const float32x4_t t1 = vtrn2q_f32(r0, r1);
                const float32x4_t t2 = vtrn1q_f32(r2, r3);
                const float32x4_t t3 = vtrn2q_f32(r2, r3);
                vst1q_f32(dst + (d + 0u) * 8u + 0u, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
                vst1q_f32(dst + (d + 1u) * 8u + 0u, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
                vst1q_f32(dst + (d + 2u) * 8u + 0u, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
                vst1q_f32(dst + (d + 3u) * 8u + 0u, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
            }
            // Upper 4 rows (j0 + 4..7) x 4 cols -> dst[(d+0..3)*8 + 4..7]
            {
                const float32x4_t r0 = vld1q_f32(B + (j0 + 4u) * K + kd);
                const float32x4_t r1 = vld1q_f32(B + (j0 + 5u) * K + kd);
                const float32x4_t r2 = vld1q_f32(B + (j0 + 6u) * K + kd);
                const float32x4_t r3 = vld1q_f32(B + (j0 + 7u) * K + kd);
                const float32x4_t t0 = vtrn1q_f32(r0, r1);
                const float32x4_t t1 = vtrn2q_f32(r0, r1);
                const float32x4_t t2 = vtrn1q_f32(r2, r3);
                const float32x4_t t3 = vtrn2q_f32(r2, r3);
                vst1q_f32(dst + (d + 0u) * 8u + 4u, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
                vst1q_f32(dst + (d + 1u) * 8u + 4u, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
                vst1q_f32(dst + (d + 2u) * 8u + 4u, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
                vst1q_f32(dst + (d + 3u) * 8u + 4u, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
            }
        }
        for (; d < kc; ++d) {
            const size_t kd = k0 + d;
            float* out = dst + d * 8u;
            for (size_t j = 0; j < 8u; ++j) {
                out[j] = B[(j0 + j) * K + kd];
            }
        }
        return;
    }

    for (size_t d = 0; d < kc; ++d) {
        const size_t kd = k0 + d;
        float* out = dst + d * 8u;
        size_t j = 0;
        for (; j < nr; ++j) {
            out[j] = B[(j0 + j) * K + kd];
        }
        for (; j < 8u; ++j) {
            out[j] = 0.0f;
        }
    }
}

inline void vkv_store_row8_neon(float* dst, float32x4_t c0, float32x4_t c1, size_t nr, bool accum_c) {
    if (nr == 8u) {
        if (accum_c) {
            c0 = vaddq_f32(vld1q_f32(dst + 0u), c0);
            c1 = vaddq_f32(vld1q_f32(dst + 4u), c1);
        }
        vst1q_f32(dst + 0u, c0);
        vst1q_f32(dst + 4u, c1);
        return;
    }
    alignas(16) float tmp[8];
    vst1q_f32(tmp + 0u, c0);
    vst1q_f32(tmp + 4u, c1);
    if (accum_c) {
        for (size_t j = 0; j < nr; ++j) dst[j] += tmp[j];
    } else {
        for (size_t j = 0; j < nr; ++j) dst[j] = tmp[j];
    }
}

inline void vkv_sgemm_micro_6x8_neon(
    size_t K,
    size_t N,
    size_t kc,
    const float* A,
    const float* bp,
    float* C,
    uint32_t m0,
    size_t j0,
    size_t k0,
    size_t nr,
    bool accum_c) {
    const float* a0 = A + static_cast<size_t>(m0 + 0u) * K + k0;
    const float* a1 = A + static_cast<size_t>(m0 + 1u) * K + k0;
    const float* a2 = A + static_cast<size_t>(m0 + 2u) * K + k0;
    const float* a3 = A + static_cast<size_t>(m0 + 3u) * K + k0;
    const float* a4 = A + static_cast<size_t>(m0 + 4u) * K + k0;
    const float* a5 = A + static_cast<size_t>(m0 + 5u) * K + k0;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
    float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f);
    float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f);

    size_t d = 0;
    for (; d + 4u <= kc; d += 4u) {
        const float32x4_t a0v = vld1q_f32(a0 + d);
        const float32x4_t a1v = vld1q_f32(a1 + d);
        const float32x4_t a2v = vld1q_f32(a2 + d);
        const float32x4_t a3v = vld1q_f32(a3 + d);
        const float32x4_t a4v = vld1q_f32(a4 + d);
        const float32x4_t a5v = vld1q_f32(a5 + d);
        const float* bptr = bp + d * 8u;
        {
            const float32x4_t b0 = vld1q_f32(bptr + 0u);
            const float32x4_t b1 = vld1q_f32(bptr + 4u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 0); c01 = vfmaq_laneq_f32(c01, b1, a0v, 0);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 0); c11 = vfmaq_laneq_f32(c11, b1, a1v, 0);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 0); c21 = vfmaq_laneq_f32(c21, b1, a2v, 0);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 0); c31 = vfmaq_laneq_f32(c31, b1, a3v, 0);
            c40 = vfmaq_laneq_f32(c40, b0, a4v, 0); c41 = vfmaq_laneq_f32(c41, b1, a4v, 0);
            c50 = vfmaq_laneq_f32(c50, b0, a5v, 0); c51 = vfmaq_laneq_f32(c51, b1, a5v, 0);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 8u);
            const float32x4_t b1 = vld1q_f32(bptr + 12u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 1); c01 = vfmaq_laneq_f32(c01, b1, a0v, 1);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 1); c11 = vfmaq_laneq_f32(c11, b1, a1v, 1);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 1); c21 = vfmaq_laneq_f32(c21, b1, a2v, 1);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 1); c31 = vfmaq_laneq_f32(c31, b1, a3v, 1);
            c40 = vfmaq_laneq_f32(c40, b0, a4v, 1); c41 = vfmaq_laneq_f32(c41, b1, a4v, 1);
            c50 = vfmaq_laneq_f32(c50, b0, a5v, 1); c51 = vfmaq_laneq_f32(c51, b1, a5v, 1);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 16u);
            const float32x4_t b1 = vld1q_f32(bptr + 20u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 2); c01 = vfmaq_laneq_f32(c01, b1, a0v, 2);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 2); c11 = vfmaq_laneq_f32(c11, b1, a1v, 2);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 2); c21 = vfmaq_laneq_f32(c21, b1, a2v, 2);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 2); c31 = vfmaq_laneq_f32(c31, b1, a3v, 2);
            c40 = vfmaq_laneq_f32(c40, b0, a4v, 2); c41 = vfmaq_laneq_f32(c41, b1, a4v, 2);
            c50 = vfmaq_laneq_f32(c50, b0, a5v, 2); c51 = vfmaq_laneq_f32(c51, b1, a5v, 2);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 24u);
            const float32x4_t b1 = vld1q_f32(bptr + 28u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 3); c01 = vfmaq_laneq_f32(c01, b1, a0v, 3);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 3); c11 = vfmaq_laneq_f32(c11, b1, a1v, 3);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 3); c21 = vfmaq_laneq_f32(c21, b1, a2v, 3);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 3); c31 = vfmaq_laneq_f32(c31, b1, a3v, 3);
            c40 = vfmaq_laneq_f32(c40, b0, a4v, 3); c41 = vfmaq_laneq_f32(c41, b1, a4v, 3);
            c50 = vfmaq_laneq_f32(c50, b0, a5v, 3); c51 = vfmaq_laneq_f32(c51, b1, a5v, 3);
        }
    }
    for (; d < kc; ++d) {
        const float32x4_t b0 = vld1q_f32(bp + d * 8u + 0u);
        const float32x4_t b1 = vld1q_f32(bp + d * 8u + 4u);
        c00 = vfmaq_n_f32(c00, b0, a0[d]); c01 = vfmaq_n_f32(c01, b1, a0[d]);
        c10 = vfmaq_n_f32(c10, b0, a1[d]); c11 = vfmaq_n_f32(c11, b1, a1[d]);
        c20 = vfmaq_n_f32(c20, b0, a2[d]); c21 = vfmaq_n_f32(c21, b1, a2[d]);
        c30 = vfmaq_n_f32(c30, b0, a3[d]); c31 = vfmaq_n_f32(c31, b1, a3[d]);
        c40 = vfmaq_n_f32(c40, b0, a4[d]); c41 = vfmaq_n_f32(c41, b1, a4[d]);
        c50 = vfmaq_n_f32(c50, b0, a5[d]); c51 = vfmaq_n_f32(c51, b1, a5[d]);
    }

    float* cptr = C + static_cast<size_t>(m0) * N + j0;
    vkv_store_row8_neon(cptr + 0u * N, c00, c01, nr, accum_c);
    vkv_store_row8_neon(cptr + 1u * N, c10, c11, nr, accum_c);
    vkv_store_row8_neon(cptr + 2u * N, c20, c21, nr, accum_c);
    vkv_store_row8_neon(cptr + 3u * N, c30, c31, nr, accum_c);
    vkv_store_row8_neon(cptr + 4u * N, c40, c41, nr, accum_c);
    vkv_store_row8_neon(cptr + 5u * N, c50, c51, nr, accum_c);
}

inline void vkv_sgemm_micro_4x8_neon(
    size_t K,
    size_t N,
    size_t kc,
    const float* A,
    const float* bp,
    float* C,
    uint32_t m0,
    size_t j0,
    size_t k0,
    size_t nr,
    bool accum_c) {
    const float* a0 = A + static_cast<size_t>(m0 + 0u) * K + k0;
    const float* a1 = A + static_cast<size_t>(m0 + 1u) * K + k0;
    const float* a2 = A + static_cast<size_t>(m0 + 2u) * K + k0;
    const float* a3 = A + static_cast<size_t>(m0 + 3u) * K + k0;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);

    size_t d = 0;
    for (; d + 4u <= kc; d += 4u) {
        const float32x4_t a0v = vld1q_f32(a0 + d);
        const float32x4_t a1v = vld1q_f32(a1 + d);
        const float32x4_t a2v = vld1q_f32(a2 + d);
        const float32x4_t a3v = vld1q_f32(a3 + d);
        const float* bptr = bp + d * 8u;
        {
            const float32x4_t b0 = vld1q_f32(bptr + 0u);
            const float32x4_t b1 = vld1q_f32(bptr + 4u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 0); c01 = vfmaq_laneq_f32(c01, b1, a0v, 0);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 0); c11 = vfmaq_laneq_f32(c11, b1, a1v, 0);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 0); c21 = vfmaq_laneq_f32(c21, b1, a2v, 0);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 0); c31 = vfmaq_laneq_f32(c31, b1, a3v, 0);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 8u);
            const float32x4_t b1 = vld1q_f32(bptr + 12u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 1); c01 = vfmaq_laneq_f32(c01, b1, a0v, 1);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 1); c11 = vfmaq_laneq_f32(c11, b1, a1v, 1);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 1); c21 = vfmaq_laneq_f32(c21, b1, a2v, 1);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 1); c31 = vfmaq_laneq_f32(c31, b1, a3v, 1);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 16u);
            const float32x4_t b1 = vld1q_f32(bptr + 20u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 2); c01 = vfmaq_laneq_f32(c01, b1, a0v, 2);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 2); c11 = vfmaq_laneq_f32(c11, b1, a1v, 2);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 2); c21 = vfmaq_laneq_f32(c21, b1, a2v, 2);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 2); c31 = vfmaq_laneq_f32(c31, b1, a3v, 2);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 24u);
            const float32x4_t b1 = vld1q_f32(bptr + 28u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 3); c01 = vfmaq_laneq_f32(c01, b1, a0v, 3);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 3); c11 = vfmaq_laneq_f32(c11, b1, a1v, 3);
            c20 = vfmaq_laneq_f32(c20, b0, a2v, 3); c21 = vfmaq_laneq_f32(c21, b1, a2v, 3);
            c30 = vfmaq_laneq_f32(c30, b0, a3v, 3); c31 = vfmaq_laneq_f32(c31, b1, a3v, 3);
        }
    }
    for (; d < kc; ++d) {
        const float32x4_t b0 = vld1q_f32(bp + d * 8u + 0u);
        const float32x4_t b1 = vld1q_f32(bp + d * 8u + 4u);
        c00 = vfmaq_n_f32(c00, b0, a0[d]); c01 = vfmaq_n_f32(c01, b1, a0[d]);
        c10 = vfmaq_n_f32(c10, b0, a1[d]); c11 = vfmaq_n_f32(c11, b1, a1[d]);
        c20 = vfmaq_n_f32(c20, b0, a2[d]); c21 = vfmaq_n_f32(c21, b1, a2[d]);
        c30 = vfmaq_n_f32(c30, b0, a3[d]); c31 = vfmaq_n_f32(c31, b1, a3[d]);
    }

    float* cptr = C + static_cast<size_t>(m0) * N + j0;
    vkv_store_row8_neon(cptr + 0u * N, c00, c01, nr, accum_c);
    vkv_store_row8_neon(cptr + 1u * N, c10, c11, nr, accum_c);
    vkv_store_row8_neon(cptr + 2u * N, c20, c21, nr, accum_c);
    vkv_store_row8_neon(cptr + 3u * N, c30, c31, nr, accum_c);
}

inline void vkv_sgemm_micro_2x8_neon(
    size_t K,
    size_t N,
    size_t kc,
    const float* A,
    const float* bp,
    float* C,
    uint32_t m0,
    size_t j0,
    size_t k0,
    size_t nr,
    bool accum_c) {
    const float* a0 = A + static_cast<size_t>(m0 + 0u) * K + k0;
    const float* a1 = A + static_cast<size_t>(m0 + 1u) * K + k0;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);

    size_t d = 0;
    for (; d + 4u <= kc; d += 4u) {
        const float32x4_t a0v = vld1q_f32(a0 + d);
        const float32x4_t a1v = vld1q_f32(a1 + d);
        const float* bptr = bp + d * 8u;
        {
            const float32x4_t b0 = vld1q_f32(bptr + 0u);
            const float32x4_t b1 = vld1q_f32(bptr + 4u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 0); c01 = vfmaq_laneq_f32(c01, b1, a0v, 0);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 0); c11 = vfmaq_laneq_f32(c11, b1, a1v, 0);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 8u);
            const float32x4_t b1 = vld1q_f32(bptr + 12u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 1); c01 = vfmaq_laneq_f32(c01, b1, a0v, 1);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 1); c11 = vfmaq_laneq_f32(c11, b1, a1v, 1);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 16u);
            const float32x4_t b1 = vld1q_f32(bptr + 20u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 2); c01 = vfmaq_laneq_f32(c01, b1, a0v, 2);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 2); c11 = vfmaq_laneq_f32(c11, b1, a1v, 2);
        }
        {
            const float32x4_t b0 = vld1q_f32(bptr + 24u);
            const float32x4_t b1 = vld1q_f32(bptr + 28u);
            c00 = vfmaq_laneq_f32(c00, b0, a0v, 3); c01 = vfmaq_laneq_f32(c01, b1, a0v, 3);
            c10 = vfmaq_laneq_f32(c10, b0, a1v, 3); c11 = vfmaq_laneq_f32(c11, b1, a1v, 3);
        }
    }
    for (; d < kc; ++d) {
        const float32x4_t b0 = vld1q_f32(bp + d * 8u + 0u);
        const float32x4_t b1 = vld1q_f32(bp + d * 8u + 4u);
        c00 = vfmaq_n_f32(c00, b0, a0[d]); c01 = vfmaq_n_f32(c01, b1, a0[d]);
        c10 = vfmaq_n_f32(c10, b0, a1[d]); c11 = vfmaq_n_f32(c11, b1, a1[d]);
    }

    float* cptr = C + static_cast<size_t>(m0) * N + j0;
    vkv_store_row8_neon(cptr + 0u * N, c00, c01, nr, accum_c);
    vkv_store_row8_neon(cptr + 1u * N, c10, c11, nr, accum_c);
}

inline void vkv_sgemm_micro_1x8_neon(
    size_t K,
    size_t N,
    size_t kc,
    const float* A,
    const float* bp,
    float* C,
    uint32_t m0,
    size_t j0,
    size_t k0,
    size_t nr,
    bool accum_c) {
    const float* a0 = A + static_cast<size_t>(m0) * K + k0;
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);

    size_t d = 0;
    for (; d + 4u <= kc; d += 4u) {
        const float32x4_t a0v = vld1q_f32(a0 + d);
        const float* bptr = bp + d * 8u;
        c00 = vfmaq_laneq_f32(c00, vld1q_f32(bptr + 0u), a0v, 0);
        c01 = vfmaq_laneq_f32(c01, vld1q_f32(bptr + 4u), a0v, 0);
        c00 = vfmaq_laneq_f32(c00, vld1q_f32(bptr + 8u), a0v, 1);
        c01 = vfmaq_laneq_f32(c01, vld1q_f32(bptr + 12u), a0v, 1);
        c00 = vfmaq_laneq_f32(c00, vld1q_f32(bptr + 16u), a0v, 2);
        c01 = vfmaq_laneq_f32(c01, vld1q_f32(bptr + 20u), a0v, 2);
        c00 = vfmaq_laneq_f32(c00, vld1q_f32(bptr + 24u), a0v, 3);
        c01 = vfmaq_laneq_f32(c01, vld1q_f32(bptr + 28u), a0v, 3);
    }
    for (; d < kc; ++d) {
        const float32x4_t b0 = vld1q_f32(bp + d * 8u + 0u);
        const float32x4_t b1 = vld1q_f32(bp + d * 8u + 4u);
        c00 = vfmaq_n_f32(c00, b0, a0[d]);
        c01 = vfmaq_n_f32(c01, b1, a0[d]);
    }

    vkv_store_row8_neon(C + static_cast<size_t>(m0) * N + j0, c00, c01, nr, accum_c);
}

inline void vkv_sgemm_nt_small_m_neon(
    size_t N,
    size_t K,
    const float* A,
    const float* B,
    float* C,
    uint32_t m_lo,
    uint32_t m_hi,
    size_t i_lo,
    size_t i_hi) {
    for (uint32_t m = m_lo; m < m_hi; ++m) {
        const float* qv = A + static_cast<size_t>(m) * K;
        float* out_row = C + static_cast<size_t>(m) * N;
        size_t i = i_lo;
        for (; i + 4u <= i_hi; i += 4u) {
            const float* k0 = B + (i + 0u) * K;
            const float* k1 = B + (i + 1u) * K;
            const float* k2 = B + (i + 2u) * K;
            const float* k3 = B + (i + 3u) * K;
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            size_t d = 0;
            for (; d + 4u <= K; d += 4u) {
                const float32x4_t q = vld1q_f32(qv + d);
                a0 = vfmaq_f32(a0, q, vld1q_f32(k0 + d));
                a1 = vfmaq_f32(a1, q, vld1q_f32(k1 + d));
                a2 = vfmaq_f32(a2, q, vld1q_f32(k2 + d));
                a3 = vfmaq_f32(a3, q, vld1q_f32(k3 + d));
            }
            float s0 = vaddvq_f32(a0);
            float s1 = vaddvq_f32(a1);
            float s2 = vaddvq_f32(a2);
            float s3 = vaddvq_f32(a3);
            for (; d < K; ++d) {
                const float q = qv[d];
                s0 += q * k0[d];
                s1 += q * k1[d];
                s2 += q * k2[d];
                s3 += q * k3[d];
            }
            out_row[i + 0u] = s0;
            out_row[i + 1u] = s1;
            out_row[i + 2u] = s2;
            out_row[i + 3u] = s3;
        }
        for (; i < i_hi; ++i) {
            const float* kv = B + i * K;
            float32x4_t a = vdupq_n_f32(0.0f);
            size_t d = 0;
            for (; d + 4u <= K; d += 4u) {
                a = vfmaq_f32(a, vld1q_f32(qv + d), vld1q_f32(kv + d));
            }
            float s = vaddvq_f32(a);
            for (; d < K; ++d) s += qv[d] * kv[d];
            out_row[i] = s;
        }
    }
}

void vkv_sgemm_nt_cols_neon(
    size_t N,
    size_t K,
    const float* A,
    const float* B,
    float* C,
    uint32_t m_lo,
    uint32_t m_hi,
    size_t i_lo,
    size_t i_hi) {
    if (m_hi <= m_lo || i_hi <= i_lo) return;
    if ((m_hi - m_lo) <= 3u) {
        vkv_sgemm_nt_small_m_neon(N, K, A, B, C, m_lo, m_hi, i_lo, i_hi);
        return;
    }
    float* b_pack = vkv_sgemm_thread_pack_buf(kVkvSgemmNC * kVkvSgemmKC);
    if (!b_pack) {
        vkv_sgemm_nt_small_m_neon(N, K, A, B, C, m_lo, m_hi, i_lo, i_hi);
        return;
    }

    for (size_t j0 = i_lo; j0 < i_hi; j0 += kVkvSgemmNC) {
        const size_t nc = std::min(kVkvSgemmNC, i_hi - j0);
        const size_t n_panels = (nc + 7u) / 8u;
        for (size_t k0 = 0u; k0 < K; k0 += kVkvSgemmKC) {
            const size_t kc = std::min(kVkvSgemmKC, K - k0);
            const bool accum_c = (k0 > 0u);
            for (size_t p = 0u; p < n_panels; ++p) {
                const size_t pj = j0 + p * 8u;
                const size_t nr = std::min<size_t>(8u, i_hi - pj);
                vkv_pack_b_panel8_neon(B, K, pj, k0, kc, nr, b_pack + p * kc * 8u);
            }
            for (uint32_t ic = m_lo; ic < m_hi; ic += kVkvSgemmMC) {
                const uint32_t m_end = std::min(m_hi, ic + kVkvSgemmMC);
                for (size_t p = 0u; p < n_panels; ++p) {
                    const size_t pj = j0 + p * 8u;
                    const size_t nr = std::min<size_t>(8u, i_hi - pj);
                    const float* bp = b_pack + p * kc * 8u;
                    uint32_t m = ic;
                    for (; m + 6u <= m_end; m += 6u) {
                        vkv_sgemm_micro_6x8_neon(K, N, kc, A, bp, C, m, pj, k0, nr, accum_c);
                    }
                    if (m + 4u <= m_end) {
                        vkv_sgemm_micro_4x8_neon(K, N, kc, A, bp, C, m, pj, k0, nr, accum_c);
                        m += 4u;
                    }
                    if (m + 2u <= m_end) {
                        vkv_sgemm_micro_2x8_neon(K, N, kc, A, bp, C, m, pj, k0, nr, accum_c);
                        m += 2u;
                    }
                    if (m < m_end) {
                        vkv_sgemm_micro_1x8_neon(K, N, kc, A, bp, C, m, pj, k0, nr, accum_c);
                    }
                }
            }
        }
    }
}
#endif // __ARM_NEON && AArch64

#if !defined(__ARM_NEON) || (!defined(__aarch64__) && !defined(_M_ARM64))
void vkv_sgemm_nt_cols_scalar(
    size_t N,
    size_t K,
    const float* A,
    const float* B,
    float* C,
    uint32_t m_lo,
    uint32_t m_hi,
    size_t i_lo,
    size_t i_hi) {
    for (uint32_t m = m_lo; m < m_hi; ++m) {
        const float* qv = A + static_cast<size_t>(m) * K;
        float* out_row = C + static_cast<size_t>(m) * N;
        for (size_t i = i_lo; i < i_hi; ++i) {
            const float* kv = B + i * K;
            float dot = 0.0f;
            for (size_t d = 0; d < K; ++d) dot += qv[d] * kv[d];
            out_row[i] = dot;
        }
    }
}
#endif
#if defined(__x86_64__) || defined(_M_X64)
VKV_TARGET_AVX2_FMA
void vkv_dequantize_q8_0_avx2(const uint8_t* src, size_t nb_full, float* dst) {
    for (size_t b = 0; b < nb_full; ++b) {
        const uint8_t* in = src + b * 34u;
        uint16_t d16 = 0;
        std::memcpy(&d16, in, 2u);
        const __m256 dv = _mm256_set1_ps(vkv_f16_to_f32(d16));
        float* out = dst + b * 32u;
        _mm256_storeu_ps(out + 0u, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + 2u))))));
        _mm256_storeu_ps(out + 8u, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + 10u))))));
        _mm256_storeu_ps(out + 16u, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + 18u))))));
        _mm256_storeu_ps(out + 24u, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + 26u))))));
    }
}
#endif

static inline bool vkv_raw_desc(const std::pair<float, uint64_t>& a,
                                const std::pair<float, uint64_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
}

static inline void vkv_topk_push(std::vector<std::pair<float, uint64_t>>& heap,
                                 size_t cap,
                                 float sc,
                                 uint64_t pid) {
    if (cap == 0u) return;
    if (heap.size() < cap) {
        heap.emplace_back(sc, pid);
        if (heap.size() == cap) {
            std::make_heap(heap.begin(), heap.end(), vkv_raw_desc);
        }
        return;
    }
    const auto& worst = heap[0];
    if (sc < worst.first || (sc == worst.first && pid >= worst.second)) {
        return;
    }
    heap[0] = {sc, pid};
    size_t idx = 0;
    while (true) {
        const size_t left = idx * 2u + 1u;
        if (left >= cap) break;
        const size_t right = left + 1u;
        size_t best = left;
        if (right < cap && vkv_raw_desc(heap[left], heap[right])) {
            best = right;
        }
        if (!vkv_raw_desc(heap[idx], heap[best])) break;
        std::swap(heap[idx], heap[best]);
        idx = best;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
VKV_TARGET_AVX2_FMA
void vkv_reduce_qsa_token_avx2(
    const float* scores_mat,
    size_t t_base,
    uint32_t n_idx_heads,
    size_t cnt,
    float inv_sqrt_d,
    const uint64_t* base_pids,
    float* lbest,
    std::vector<std::pair<float, uint64_t>>& top_t,
    size_t k_tok,
    float& thresh) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vscale = _mm256_set1_ps(inv_sqrt_d);
    __m256 vthresh = _mm256_set1_ps(thresh);
    size_t i = 0;
    for (; i + 8u <= cnt; i += 8u) {
        __m256 sum;
        if (n_idx_heads == 4u) {
            const __m256 d0 = _mm256_max_ps(_mm256_loadu_ps(scores_mat + (t_base + 0u) * cnt + i), vzero);
            const __m256 d1 = _mm256_max_ps(_mm256_loadu_ps(scores_mat + (t_base + 1u) * cnt + i), vzero);
            const __m256 d2 = _mm256_max_ps(_mm256_loadu_ps(scores_mat + (t_base + 2u) * cnt + i), vzero);
            const __m256 d3 = _mm256_max_ps(_mm256_loadu_ps(scores_mat + (t_base + 3u) * cnt + i), vzero);
            sum = _mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3));
        } else {
            sum = vzero;
            for (uint32_t h = 0; h < n_idx_heads; ++h) {
                sum = _mm256_add_ps(
                    sum, _mm256_max_ps(_mm256_loadu_ps(scores_mat + (t_base + h) * cnt + i), vzero));
            }
        }
        const __m256 scv = _mm256_mul_ps(sum, vscale);
        _mm256_storeu_ps(lbest + i, _mm256_max_ps(_mm256_loadu_ps(lbest + i), scv));
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(scv, vthresh, _CMP_GE_OQ));
        if (mask != 0) {
            float tmp[8];
            _mm256_storeu_ps(tmp, scv);
            for (size_t j = 0; j < 8u; ++j) {
                if (tmp[j] >= thresh) {
                    vkv_topk_push(top_t, k_tok, tmp[j], base_pids[i + j]);
                    if (top_t.size() == k_tok) {
                        thresh = top_t[0].first;
                        vthresh = _mm256_set1_ps(thresh);
                    }
                }
            }
        }
    }
    for (; i < cnt; ++i) {
        float sum_h = 0.0f;
        for (uint32_t h = 0; h < n_idx_heads; ++h) {
            const float dot = scores_mat[(t_base + h) * cnt + i];
            if (dot > 0.0f) sum_h += dot;
        }
        const float sc = sum_h * inv_sqrt_d;
        if (sc > lbest[i]) lbest[i] = sc;
        if (sc >= thresh) {
            vkv_topk_push(top_t, k_tok, sc, base_pids[i]);
            if (top_t.size() == k_tok) thresh = top_t[0].first;
        }
    }
}
#endif

constexpr char kVkvManifestMagic[8] = {'P', 'H', 'V', 'K', '0', '0', '0', '1'};
constexpr char kVkvBlkMagic[8] = {'P', 'H', 'K', 'B', '0', '0', '0', '1'};
constexpr char kVkvIdxMagic[8] = {'P', 'H', 'K', 'I', '0', '0', '0', '1'};
constexpr uint32_t kVkvFormatVersion = 1u;

uint64_t align_up(uint64_t n, uint64_t align) {
    if (align == 0) return n;
    return ((n + align - 1ULL) / align) * align;
}

uint64_t now_us() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

std::string hex16(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& val) {
    const auto* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t* data, size_t size, size_t& off, T& out) {
    if (off + sizeof(T) > size) return false;
    std::memcpy(&out, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

uint64_t fnv1a64(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

#pragma pack(push, 1)
struct VkvBlkRecordHeader {
    uint64_t physical_id = 0;
    uint32_t layer = 0;
    int32_t start_pos = 0;
    uint32_t n_valid = 0;
    uint32_t k_nbytes = 0;
    uint32_t v_nbytes = 0;
    uint32_t reserved = 0;
};

struct VkvManifestHeader {
    char magic[8];
    uint32_t version = 0;
    uint32_t quant = 0;
    uint32_t index_kind = 0;
    uint32_t hadamard = 0;
    uint64_t model_fingerprint = 0;
    uint32_t n_layers = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    uint32_t block_tokens = 0;
    uint32_t idx_dim = 0;
    uint32_t superbox_fanout = 0;
    uint32_t reserved = 0;
    uint64_t next_phys_id = 0;
    uint64_t phys_count = 0;
    uint64_t free_count = 0;
    uint64_t seq_map_count = 0;
    uint64_t checksum = 0;
};
#pragma pack(pop)

bool is_pow2(size_t n) {
    return n > 0 && (n & (n - 1u)) == 0;
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

std::filesystem::path path_from_utf8(const std::string& s) {
    return std::filesystem::path(utf8_to_wide(s));
}
#else
std::filesystem::path path_from_utf8(const std::string& s) {
    return std::filesystem::path(s);
}
#endif

#if !defined(_WIN32)
bool pread_fd_loop(int fd, void* dst, size_t nbytes, uint64_t offset) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r > 0) {
            done += static_cast<size_t>(r);
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

bool pwrite_fd_loop(int fd, const void* src, size_t nbytes, uint64_t offset) {
    const auto* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::pwrite(fd, in + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w > 0) {
            done += static_cast<size_t>(w);
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// Portable cache-tiled SGEMM C[M, N] = A[M, K] * B[N, K]^T
// ---------------------------------------------------------------------------

void vkv_sgemm_nt(uint32_t M,
                  size_t N,
                  size_t K,
                  const float* A,
                  const float* B,
                  float* C,
                  VkvWorkerPool* pool) {
    if (M == 0u || N == 0u) return;
    if (K == 0u) {
        std::fill_n(C, static_cast<size_t>(M) * N, 0.0f);
        return;
    }

    auto run_tile = [&](uint32_t m_lo, uint32_t m_hi, size_t j_lo, size_t j_hi) {
#if defined(__x86_64__) || defined(_M_X64)
        if (vkv_cpu_has_avx2_fma()) {
            vkv_sgemm_nt_cols_avx2_fma(N, K, A, B, C, m_lo, m_hi, j_lo, j_hi);
            return;
        }
        vkv_sgemm_nt_cols_scalar(N, K, A, B, C, m_lo, m_hi, j_lo, j_hi);
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        vkv_sgemm_nt_cols_neon(N, K, A, B, C, m_lo, m_hi, j_lo, j_hi);
#else
        vkv_sgemm_nt_cols_scalar(N, K, A, B, C, m_lo, m_hi, j_lo, j_hi);
#endif
    };

    const uint64_t flops_half = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const size_t n_threads = pool ? pool->max_threads() : 1u;
    if (pool && n_threads > 1u && flops_half >= (1ULL << 19)) {
        size_t tile_n = kVkvSgemmNC;
        if (N >= n_threads * 256u) {
            tile_n = 128u;
        } else if (N >= n_threads * 64u) {
            tile_n = 64u;
        } else {
            const size_t raw_n = (N + n_threads - 1u) / n_threads;
            tile_n = std::clamp<size_t>(((raw_n + 15u) / 16u) * 16u, 16u, 128u);
        }
        const size_t n_tiles = (N + tile_n - 1u) / tile_n;

        uint32_t m_tiles = 1u;
        uint32_t tile_m = M;
        if (n_tiles < n_threads && M >= 24u) {
            const size_t want_m_tiles = (n_threads + n_tiles - 1u) / n_tiles;
            const uint32_t raw_m = static_cast<uint32_t>((static_cast<size_t>(M) + want_m_tiles - 1u) / want_m_tiles);
            tile_m = std::max<uint32_t>(6u, ((raw_m + 5u) / 6u) * 6u);
            m_tiles = static_cast<uint32_t>((static_cast<size_t>(M) + tile_m - 1u) / tile_m);
        }

        const size_t total_tiles = static_cast<size_t>(m_tiles) * n_tiles;
        if (total_tiles > 1u) {
            pool->parallel_for(total_tiles, [&](size_t tid) {
                const size_t mt = tid / n_tiles;
                const size_t nt = tid % n_tiles;
                const uint32_t m_lo = static_cast<uint32_t>(mt * tile_m);
                const uint32_t m_hi = std::min<uint32_t>(M, m_lo + tile_m);
                const size_t j_lo = nt * tile_n;
                const size_t j_hi = std::min(N, j_lo + tile_n);
                if (m_lo < m_hi && j_lo < j_hi) {
                    run_tile(m_lo, m_hi, j_lo, j_hi);
                }
            });
            return;
        }
    }

    run_tile(0u, M, 0u, N);
}

void vkv_sgemm_nt_parallel(uint32_t M,
                           size_t N,
                           size_t K,
                           const float* A,
                           const float* B,
                           float* C) {
    VkvWorkerPool pool;
    vkv_sgemm_nt(M, N, K, A, B, C, &pool);
}

// ---------------------------------------------------------------------------
// Quantization, fp16, and Walsh-Hadamard helpers
// ---------------------------------------------------------------------------

const char* vkv_quant_name(VkvQuantType q) {
    switch (q) {
        case VkvQuantType::Hq4_0: return "hq4_0";
        case VkvQuantType::Q8_0: return "q8_0";
        case VkvQuantType::AsymQ8K_Q4V: return "asym";
    }
    return "hq4_0";
}

bool parse_vkv_quant_type(const std::string& s, VkvQuantType& out) {
    if (s == "hq4_0" || s == "q4_0_h" || s == "q4_0" || s == "Hq4_0") {
        out = VkvQuantType::Hq4_0;
        return true;
    }
    if (s == "q8_0" || s == "Q8_0" || s == "int8") {
        out = VkvQuantType::Q8_0;
        return true;
    }
    if (s == "asym" || s == "q8k_q4v" || s == "AsymQ8K_Q4V") {
        out = VkvQuantType::AsymQ8K_Q4V;
        return true;
    }
    return false;
}

uint16_t vkv_f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t rounded = (mant + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp to finite max
    }
    uint32_t hmant = (mant + 0x1000u) >> 13;
    if (hmant >= 0x400u) {
        hmant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

float vkv_f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            x = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &x, sizeof(out));
    return out;
}

void vkv_walsh_hadamard_inplace(float* x, size_t n) {
    if (!x || n <= 1 || !is_pow2(n)) return;
    for (size_t len = 1; len < n; len <<= 1) {
        const size_t step = len << 1;
        for (size_t i = 0; i < n; i += step) {
            for (size_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

size_t vkv_q8_0_row_bytes(size_t dim) {
    const size_t nb = (dim + 31u) / 32u;
    return nb * 34u;
}

size_t vkv_q4_0_row_bytes(size_t dim) {
    const size_t nb = (dim + 31u) / 32u;
    return nb * 18u;
}

size_t vkv_quant_row_bytes(VkvQuantType q, bool is_v, size_t dim) {
    if (q == VkvQuantType::Q8_0) return vkv_q8_0_row_bytes(dim);
    if (q == VkvQuantType::AsymQ8K_Q4V) return is_v ? vkv_q4_0_row_bytes(dim) : vkv_q8_0_row_bytes(dim);
    return vkv_q4_0_row_bytes(dim);
}

void vkv_quantize_q8_0(const float* src, size_t n, uint8_t* dst) {
    const size_t nb = (n + 31u) / 32u;
    for (size_t b = 0; b < nb; ++b) {
        const size_t base = b * 32u;
        const size_t cnt = std::min<size_t>(32u, n - base);
        float amax = 0.0f;
        for (size_t j = 0; j < cnt; ++j) {
            const float a = std::fabs(src[base + j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const uint16_t d16 = vkv_f32_to_f16(d);
        const float d_rt = vkv_f16_to_f32(d16);
        const float id = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
        uint8_t* out = dst + b * 34u;
        std::memcpy(out, &d16, 2u);
        for (size_t j = 0; j < 32u; ++j) {
            float v = (j < cnt) ? src[base + j] : 0.0f;
            int q = static_cast<int>(std::lround(v * id));
            q = std::clamp(q, -127, 127);
            out[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
}

void vkv_dequantize_q8_0(const uint8_t* src, size_t n, float* dst) {
    const size_t nb_full = n / 32u;
    size_t b_start = 0;
#if defined(__ARM_NEON)
    for (size_t b = 0; b < nb_full; ++b) {
        const uint8_t* in = src + b * 34u;
        uint16_t d16 = 0;
        std::memcpy(&d16, in, 2u);
        const float32x4_t dv = vdupq_n_f32(vkv_f16_to_f32(d16));
        const int8x16_t k0 = vld1q_s8(reinterpret_cast<const int8_t*>(in + 2u));
        const int8x16_t k1 = vld1q_s8(reinterpret_cast<const int8_t*>(in + 18u));
        const int16x8_t k0_lo = vmovl_s8(vget_low_s8(k0));
        const int16x8_t k0_hi = vmovl_s8(vget_high_s8(k0));
        const int16x8_t k1_lo = vmovl_s8(vget_low_s8(k1));
        const int16x8_t k1_hi = vmovl_s8(vget_high_s8(k1));
        float* out = dst + b * 32u;
        vst1q_f32(out + 0u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0_lo)))));
        vst1q_f32(out + 4u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0_lo)))));
        vst1q_f32(out + 8u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0_hi)))));
        vst1q_f32(out + 12u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0_hi)))));
        vst1q_f32(out + 16u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1_lo)))));
        vst1q_f32(out + 20u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1_lo)))));
        vst1q_f32(out + 24u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1_hi)))));
        vst1q_f32(out + 28u, vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1_hi)))));
    }
    b_start = nb_full;
#elif defined(__x86_64__) || defined(_M_X64)
    if (nb_full > 0 && vkv_cpu_has_avx2_fma()) {
        vkv_dequantize_q8_0_avx2(src, nb_full, dst);
        b_start = nb_full;
    }
#endif
    const size_t nb = (n + 31u) / 32u;
    for (size_t b = b_start; b < nb; ++b) {
        const size_t base = b * 32u;
        const size_t cnt = std::min<size_t>(32u, n - base);
        const uint8_t* in = src + b * 34u;
        uint16_t d16 = 0;
        std::memcpy(&d16, in, 2u);
        const float d = vkv_f16_to_f32(d16);
        for (size_t j = 0; j < cnt; ++j) {
            dst[base + j] = d * static_cast<float>(static_cast<int8_t>(in[2u + j]));
        }
    }
}

void vkv_quantize_q4_0(const float* src, size_t n, uint8_t* dst) {
    const size_t nb = (n + 31u) / 32u;
    for (size_t b = 0; b < nb; ++b) {
        const size_t base = b * 32u;
        const size_t cnt = std::min<size_t>(32u, n - base);
        float amax = 0.0f;
        float maxv = 0.0f;
        for (size_t j = 0; j < cnt; ++j) {
            const float v = src[base + j];
            const float a = std::fabs(v);
            if (a > amax) {
                amax = a;
                maxv = v;
            }
        }
        const float d = maxv / -8.0f;
        const uint16_t d16 = vkv_f32_to_f16(d);
        const float d_rt = vkv_f16_to_f32(d16);
        const float id = (d_rt != 0.0f) ? (1.0f / d_rt) : 0.0f;
        uint8_t* out = dst + b * 18u;
        std::memcpy(out, &d16, 2u);
        for (size_t j = 0; j < 16u; ++j) {
            const float v0 = (j < cnt) ? src[base + j] : 0.0f;
            const float v1 = (j + 16u < cnt) ? src[base + j + 16u] : 0.0f;
            const uint8_t q0 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::trunc(v0 * id + 8.5f)), 0, 15));
            const uint8_t q1 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::trunc(v1 * id + 8.5f)), 0, 15));
            out[2u + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

void vkv_dequantize_q4_0(const uint8_t* src, size_t n, float* dst) {
    const size_t nb = (n + 31u) / 32u;
    for (size_t b = 0; b < nb; ++b) {
        const size_t base = b * 32u;
        const size_t cnt = std::min<size_t>(32u, n - base);
        const uint8_t* in = src + b * 18u;
        uint16_t d16 = 0;
        std::memcpy(&d16, in, 2u);
        const float d = vkv_f16_to_f32(d16);
        for (size_t j = 0; j < 16u; ++j) {
            const uint8_t byte = in[2u + j];
            const int q0 = static_cast<int>(byte & 0x0Fu) - 8;
            const int q1 = static_cast<int>(byte >> 4) - 8;
            if (j < cnt) dst[base + j] = d * static_cast<float>(q0);
            if (j + 16u < cnt) dst[base + j + 16u] = d * static_cast<float>(q1);
        }
    }
}

void vkv_repack_q4_0_to_q8_0(const uint8_t* src, size_t n, uint8_t* dst) {
    const size_t nb = (n + 31u) / 32u;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* in = src + b * 18u;
        uint8_t* out = dst + b * 34u;
        out[0] = in[0];
        out[1] = in[1];
#if defined(__ARM_NEON)
        const uint8x16_t raw = vld1q_u8(in + 2u);
        const uint8x16_t lo_u = vandq_u8(raw, vdupq_n_u8(0x0Fu));
        const uint8x16_t hi_u = vshrq_n_u8(raw, 4);
        const int8x16_t bias = vdupq_n_s8(-8);
        const int8x16_t lo_s = vaddq_s8(vreinterpretq_s8_u8(lo_u), bias);
        const int8x16_t hi_s = vaddq_s8(vreinterpretq_s8_u8(hi_u), bias);
        vst1q_s8(reinterpret_cast<int8_t*>(out + 2u), lo_s);
        vst1q_s8(reinterpret_cast<int8_t*>(out + 18u), hi_s);
#elif defined(__x86_64__) || defined(_M_X64)
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + 2u));
        const __m128i mask = _mm_set1_epi8(0x0F);
        const __m128i bias = _mm_set1_epi8(-8);
        const __m128i lo_s = _mm_add_epi8(_mm_and_si128(raw, mask), bias);
        const __m128i hi_s = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u), lo_s);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 18u), hi_s);
#else
        for (size_t j = 0; j < 16u; ++j) {
            const uint8_t byte = in[2u + j];
            out[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(byte & 0x0Fu) - 8));
            out[18u + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(byte >> 4) - 8));
        }
#endif
    }
}

// ---------------------------------------------------------------------------
// VkvMinMaxBox (sound upper-bound pruning)
// ---------------------------------------------------------------------------

float VkvMinMaxBox::upper_bound(const float* q, size_t dim) const {
    if (!q || bmin.size() != dim || bmax.size() != dim) return std::numeric_limits<float>::infinity();
    const float s = vkv_f16_to_f32(scale_f16);
    float acc = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        const float qv = q[d];
        if (qv >= 0.0f) {
            acc += qv * static_cast<float>(bmax[d]);
        } else {
            acc += qv * static_cast<float>(bmin[d]);
        }
    }
    return s * acc;
}

VkvMinMaxBox VkvMinMaxBox::from_vectors(const float* vecs, size_t n_vecs, size_t dim) {
    VkvMinMaxBox out;
    out.bmin.assign(dim, 0);
    out.bmax.assign(dim, 0);
    if (!vecs || n_vecs == 0 || dim == 0) {
        out.scale_f16 = vkv_f32_to_f16(0.0f);
        return out;
    }
    std::vector<float> vmin(dim, std::numeric_limits<float>::infinity());
    std::vector<float> vmax(dim, -std::numeric_limits<float>::infinity());
    float amax = 1e-6f;
    for (size_t i = 0; i < n_vecs; ++i) {
        const float* row = vecs + i * dim;
        for (size_t d = 0; d < dim; ++d) {
            const float v = row[d];
            if (v < vmin[d]) vmin[d] = v;
            if (v > vmax[d]) vmax[d] = v;
            const float a = std::fabs(v);
            if (a > amax) amax = a;
        }
    }
    // Round scale UP slightly to guarantee fp16 quantization never under-bounds extremes.
    const float raw_s = (amax / 127.0f) * 1.001f;
    out.scale_f16 = vkv_f32_to_f16(raw_s);
    float s = vkv_f16_to_f32(out.scale_f16);
    if (s < raw_s && out.scale_f16 < 0x7BFFu) {
        ++out.scale_f16;
        s = vkv_f16_to_f32(out.scale_f16);
    }
    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        const int lo = std::clamp(static_cast<int>(std::floor(vmin[d] * inv_s)), -127, 127);
        const int hi = std::clamp(static_cast<int>(std::ceil(vmax[d] * inv_s)), -127, 127);
        out.bmin[d] = static_cast<int8_t>(lo);
        out.bmax[d] = static_cast<int8_t>(hi);
    }
    return out;
}

VkvMinMaxBox VkvMinMaxBox::merge(const VkvMinMaxBox* boxes, size_t n_boxes, size_t dim) {
    VkvMinMaxBox out;
    out.bmin.assign(dim, 0);
    out.bmax.assign(dim, 0);
    if (!boxes || n_boxes == 0 || dim == 0) return out;
    std::vector<float> vmin(dim, std::numeric_limits<float>::infinity());
    std::vector<float> vmax(dim, -std::numeric_limits<float>::infinity());
    float amax = 1e-6f;
    for (size_t b = 0; b < n_boxes; ++b) {
        const float sb = vkv_f16_to_f32(boxes[b].scale_f16);
        for (size_t d = 0; d < dim; ++d) {
            const float lo = sb * static_cast<float>(boxes[b].bmin[d]);
            const float hi = sb * static_cast<float>(boxes[b].bmax[d]);
            if (lo < vmin[d]) vmin[d] = lo;
            if (hi > vmax[d]) vmax[d] = hi;
            amax = std::max(amax, std::max(std::fabs(lo), std::fabs(hi)));
        }
    }
    const float raw_s = (amax / 127.0f) * 1.001f;
    out.scale_f16 = vkv_f32_to_f16(raw_s);
    float s = vkv_f16_to_f32(out.scale_f16);
    if (s < raw_s && out.scale_f16 < 0x7BFFu) {
        ++out.scale_f16;
        s = vkv_f16_to_f32(out.scale_f16);
    }
    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        const int lo = std::clamp(static_cast<int>(std::floor(vmin[d] * inv_s)), -127, 127);
        const int hi = std::clamp(static_cast<int>(std::ceil(vmax[d] * inv_s)), -127, 127);
        out.bmin[d] = static_cast<int8_t>(lo);
        out.bmax[d] = static_cast<int8_t>(hi);
    }
    return out;
}

// ---------------------------------------------------------------------------
// VkvWorkingSetTracker (over-provisioned LRU cache + subset-coverage refresh)
// ---------------------------------------------------------------------------

VkvWorkingSetTracker::VkvWorkingSetTracker(float jaccard_threshold,
                                           uint32_t max_age_steps,
                                           size_t priority_top_k)
    : jaccard_threshold_(std::clamp(jaccard_threshold, 0.0f, 1.0f)),
      max_age_steps_(std::max<uint32_t>(1u, max_age_steps)),
      priority_top_k_(priority_top_k) {}

void VkvWorkingSetTracker::set_params(float jaccard_threshold,
                                      uint32_t max_age_steps,
                                      size_t priority_top_k) {
    jaccard_threshold_ = std::clamp(jaccard_threshold, 0.0f, 1.0f);
    max_age_steps_ = std::max<uint32_t>(1u, max_age_steps);
    priority_top_k_ = priority_top_k;
}

void VkvWorkingSetTracker::seed_resident(uint32_t seq_id,
                                         uint32_t layer,
                                         uint64_t phys_id,
                                         size_t max_resident_blocks) {
    if (max_resident_blocks == 0) return;
    auto& st = slots_[make_key(seq_id, layer)];
    st.initialized = true;
    ++st.step;
    st.resident_last_step[phys_id] = st.step;
    if (st.resident_last_step.size() > max_resident_blocks) {
        const size_t need_evict = st.resident_last_step.size() - max_resident_blocks;
        std::vector<std::pair<uint64_t, uint64_t>> candidates;
        candidates.reserve(st.resident_last_step.size());
        for (const auto& [pid, lstep] : st.resident_last_step) {
            if (pid == phys_id) continue;
            candidates.emplace_back(lstep, pid);
        }
        const size_t n_ev = std::min(need_evict, candidates.size());
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(n_ev),
                          candidates.end());
        for (size_t i = 0; i < n_ev; ++i) {
            st.resident_last_step.erase(candidates[i].second);
        }
    }
}

VkvWorkingSetTracker::PlannedSlotResult VkvWorkingSetTracker::preview_refresh_with_config(
    const Config& cfg,
    const SlotState& current_state,
    const std::vector<uint64_t>& selected_ids,
    size_t max_resident_blocks) {
    PlannedSlotResult res;
    auto& dec = res.decision;
    auto& st = res.next_state;
    st = current_state;

    // Preserve score ordering when deduplicating and truncating to max_resident_blocks.
    std::vector<uint64_t> wanted;
    wanted.reserve(max_resident_blocks > 0 ? std::min(selected_ids.size(), max_resident_blocks)
                                         : selected_ids.size());
    std::unordered_set<uint64_t> wanted_set;
    wanted_set.reserve(selected_ids.size());
    std::vector<uint64_t> priority_ids;
    priority_ids.reserve(std::min(cfg.priority_top_k, selected_ids.size()));
    for (uint64_t id : selected_ids) {
        if (!wanted_set.insert(id).second) continue;
        if (max_resident_blocks > 0 && wanted.size() >= max_resident_blocks) break;
        if (priority_ids.size() < cfg.priority_top_k) {
            priority_ids.push_back(id);
        }
        wanted.push_back(id);
    }

    if (!st.initialized) {
        std::vector<uint64_t> sorted_want = wanted;
        std::sort(sorted_want.begin(), sorted_want.end());
        dec.action = VkvRefreshAction::DeltaFetch;
        dec.jaccard = sorted_want.empty() ? 1.0f : 0.0f;
        dec.delta_fetch_ids = sorted_want;
        st.step = 1;
        for (uint64_t pid : sorted_want) {
            st.resident_last_step[pid] = st.step;
        }
        st.age = 0;
        st.initialized = true;
        res.is_hit = false;
        return res;
    }

    std::vector<uint64_t> missing;
    missing.reserve(wanted.size());
    for (uint64_t pid : wanted) {
        if (st.resident_last_step.find(pid) == st.resident_last_step.end()) {
            missing.push_back(pid);
        }
    }
    const size_t inter = wanted.size() - missing.size();
    const float coverage = wanted.empty()
                               ? 1.0f
                               : (static_cast<float>(inter) / static_cast<float>(wanted.size()));
    dec.jaccard = coverage;

    // Top-priority residence guard: never skip a refresh if any highest-scoring block is missing.
    bool top_priority_resident = true;
    for (uint64_t pid : priority_ids) {
        if (st.resident_last_step.find(pid) == st.resident_last_step.end()) {
            top_priority_resident = false;
            break;
        }
    }

    ++st.step;
    for (uint64_t pid : wanted) {
        auto it = st.resident_last_step.find(pid);
        if (it != st.resident_last_step.end()) {
            it->second = st.step;
        }
    }

    if (missing.empty() ||
        (top_priority_resident && coverage >= cfg.jaccard_threshold && st.age < cfg.max_age_steps)) {
        dec.action = VkvRefreshAction::ReuseCached;
        ++st.age;
        res.is_hit = true;
        return res;
    }

    const size_t projected = st.resident_last_step.size() + missing.size();
    const size_t need_evict = (max_resident_blocks > 0 && projected > max_resident_blocks)
                                  ? (projected - max_resident_blocks)
                                  : 0u;
    if (need_evict > 0) {
        std::vector<std::pair<uint64_t, uint64_t>> candidates;
        candidates.reserve(st.resident_last_step.size());
        for (const auto& [pid, lstep] : st.resident_last_step) {
            if (wanted_set.find(pid) == wanted_set.end()) {
                candidates.emplace_back(lstep, pid);
            }
        }
        const size_t n_ev = std::min(need_evict, candidates.size());
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(n_ev),
                          candidates.end());
        dec.evict_ids.reserve(n_ev);
        for (size_t i = 0; i < n_ev; ++i) {
            const uint64_t epid = candidates[i].second;
            st.resident_last_step.erase(epid);
            dec.evict_ids.push_back(epid);
        }
    }

    std::sort(missing.begin(), missing.end());
    for (uint64_t pid : missing) {
        st.resident_last_step[pid] = st.step;
    }
    dec.action = VkvRefreshAction::DeltaFetch;
    dec.delta_fetch_ids = std::move(missing);
    st.age = 0;
    res.is_hit = false;
    return res;
}

VkvWorkingSetTracker::SlotState VkvWorkingSetTracker::get_slot_state(uint32_t seq_id, uint32_t layer) const {
    auto it = slots_.find(make_key(seq_id, layer));
    return (it == slots_.end()) ? SlotState{} : it->second;
}

void VkvWorkingSetTracker::commit_slot_state(uint32_t seq_id, uint32_t layer, SlotState next_state, bool is_hit) {
    slots_[make_key(seq_id, layer)] = std::move(next_state);
    if (is_hit) ++hits_;
    else ++misses_;
}

VkvRefreshDecision VkvWorkingSetTracker::plan_refresh(uint32_t seq_id,
                                                      uint32_t layer,
                                                      const std::vector<uint64_t>& selected_ids,
                                                      size_t max_resident_blocks) {
    auto planned = preview_refresh_with_config(
        config(), slots_[make_key(seq_id, layer)], selected_ids, max_resident_blocks);
    commit_slot_state(seq_id, layer, std::move(planned.next_state), planned.is_hit);
    return std::move(planned.decision);
}

VkvWorkingSetTracker::SequenceSnapshot VkvWorkingSetTracker::snapshot_sequence(uint32_t seq_id) const {
    SequenceSnapshot snap;
    for (const auto& [key, st] : slots_) {
        if ((key >> 32) == static_cast<uint64_t>(seq_id)) {
            snap.layers[static_cast<uint32_t>(key & 0xFFFFFFFFULL)] = st;
        }
    }
    return snap;
}

void VkvWorkingSetTracker::restore_sequence(uint32_t seq_id, const SequenceSnapshot& snap) {
    reset_sequence(seq_id);
    for (const auto& [layer, st] : snap.layers) {
        slots_[make_key(seq_id, layer)] = st;
    }
}

void VkvWorkingSetTracker::reset_sequence(uint32_t seq_id) {
    for (auto it = slots_.begin(); it != slots_.end();) {
        if ((it->first >> 32) == static_cast<uint64_t>(seq_id)) {
            it = slots_.erase(it);
        } else {
            ++it;
        }
    }
}

void VkvWorkingSetTracker::reset_all() {
    slots_.clear();
}

size_t VkvWorkingSetTracker::resident_count(uint32_t seq_id, uint32_t layer) const {
    auto it = slots_.find(make_key(seq_id, layer));
    return (it == slots_.end()) ? 0u : it->second.resident_last_step.size();
}

// ---------------------------------------------------------------------------
// VkvAlignedBuffer
// ---------------------------------------------------------------------------

VkvAlignedBuffer::VkvAlignedBuffer(VkvAlignedBuffer&& other) noexcept
    : data_(other.data_), size_(other.size_), cap_(other.cap_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.cap_ = 0;
}

VkvAlignedBuffer& VkvAlignedBuffer::operator=(VkvAlignedBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        size_ = other.size_;
        cap_ = other.cap_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
    }
    return *this;
}

void VkvAlignedBuffer::release() {
    if (data_) {
#if defined(_WIN32)
        _aligned_free(data_);
#else
        std::free(data_);
#endif
        data_ = nullptr;
    }
    size_ = 0;
    cap_ = 0;
}

bool VkvAlignedBuffer::resize(size_t n) {
    if (n == 0) {
        size_ = 0;
        return true;
    }
    if (n <= cap_ && data_ != nullptr) {
        size_ = n;
        return true;
    }
    const size_t aligned_n = static_cast<size_t>(align_up(static_cast<uint64_t>(n), kVkvSectorBytes));
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(aligned_n, kVkvDirectIoAlign);
    if (!ptr) return false;
#else
    if (::posix_memalign(&ptr, kVkvDirectIoAlign, aligned_n) != 0 || !ptr) {
        return false;
    }
#endif
    release();
    data_ = static_cast<uint8_t*>(ptr);
    size_ = n;
    cap_ = aligned_n;
    return true;
}

bool VkvAlignedBuffer::resize_zero(size_t n) {
    if (!resize(n)) return false;
    if (n > 0 && data_ != nullptr && cap_ > 0) {
        std::memset(data_, 0, cap_);
    }
    return true;
}

// ---------------------------------------------------------------------------
// NvmeKvStore
// ---------------------------------------------------------------------------

NvmeKvStore::NvmeKvStore(const VkvStoreConfig& cfg) : cfg_(cfg) {
    if (cfg_.block_tokens == 0) cfg_.block_tokens = 4;
    if (cfg_.superbox_fanout == 0) cfg_.superbox_fanout = 16;
    if (const char* qd_env = std::getenv("PHOLLAMA_VKV_IO_QD"); qd_env && *qd_env != '\0') {
        const long v = std::strtol(qd_env, nullptr, 10);
        if (v >= 1 && v <= 256) {
            cfg_.io_queue_depth = static_cast<uint32_t>(v);
        }
    }
    if (cfg_.io_queue_depth == 0) {
#if defined(__linux__) && defined(PHOLLAMA_HAS_IO_URING)
        cfg_.io_queue_depth = 64;
#else
        cfg_.io_queue_depth = 16;
#endif
    }
#if !defined(__APPLE__) || !defined(PHOLLAMA_USE_ACCELERATE)
    worker_pool_ = std::make_unique<VkvWorkerPool>();
    io_pool_ = std::make_unique<VkvWorkerPool>(std::clamp<size_t>(cfg_.io_queue_depth, 1u, 16u));
#endif
    std::string base = cfg_.dir + "/vkv_" + hex16(cfg_.model_fingerprint);
    if (!cfg_.persistent) {
        static std::atomic<uint64_t> s_ephemeral_seq{0};
#if defined(_WIN32)
        const unsigned long long pid = static_cast<unsigned long long>(_getpid());
#else
        const unsigned long long pid = static_cast<unsigned long long>(::getpid());
#endif
        const uint64_t seq = s_ephemeral_seq.fetch_add(1u, std::memory_order_relaxed);
        base += "_p" + std::to_string(pid) + "_" + std::to_string(seq);
    }
    blk_path_ = base + ".kvblk";
    idx_path_ = base + ".kvidx";
    man_path_ = base + ".kvman";

    const size_t n_rows = static_cast<size_t>(cfg_.n_head_kv) * static_cast<size_t>(cfg_.block_tokens);
    k_payload_bytes_ = static_cast<uint64_t>(n_rows) * vkv_quant_row_bytes(cfg_.quant, false, cfg_.head_dim_k);
    v_payload_bytes_ = static_cast<uint64_t>(n_rows) * vkv_quant_row_bytes(cfg_.quant, true, cfg_.head_dim_v);
    blk_record_bytes_ = compute_blk_record_bytes();
    idx_record_bytes_ = compute_idx_record_bytes();
}

NvmeKvStore::~NvmeKvStore() {
    close();
}

uint64_t NvmeKvStore::compute_blk_record_bytes() const {
    const uint64_t pos_bytes = static_cast<uint64_t>(cfg_.block_tokens) * sizeof(int32_t);
    const uint64_t raw = sizeof(VkvBlkRecordHeader) + k_payload_bytes_ + v_payload_bytes_ + pos_bytes;
    return align_up(std::max<uint64_t>(raw, 64ULL), kVkvSectorBytes);
}

uint64_t NvmeKvStore::compute_idx_record_bytes() const {
    if (cfg_.index_kind == VkvIndexKind::QsaPooledKey) {
        // Store pooled indexer key in Q8_0 (4 bytes header pad + Q8_0 row).
        const uint64_t row = vkv_q8_0_row_bytes(cfg_.idx_dim);
        return align_up(row, 16ULL);
    }
    // HierarchicalBox: per KV group store [scale_f16 (2), pad (2), bmin (D), bmax (D)].
    const uint64_t per_group = 4ULL + 2ULL * static_cast<uint64_t>(cfg_.head_dim_k);
    return align_up(static_cast<uint64_t>(cfg_.n_head_kv) * per_group, 16ULL);
}

bool NvmeKvStore::is_direct_io_active() const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    return is_open_ && blk_direct_io_;
}

int NvmeKvStore::blk_fd_arg() const {
#if defined(_WIN32)
    return 0;
#else
    return blk_fd_;
#endif
}

int NvmeKvStore::idx_fd_arg() const {
#if defined(_WIN32)
    return 1;
#else
    return idx_fd_;
#endif
}

VkvStoreStats NvmeKvStore::stats() const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    VkvStoreStats out = stats_;
    out.pread_ops = pread_ops_.load(std::memory_order_relaxed);
    out.pread_blocks = pread_blocks_.load(std::memory_order_relaxed);
    out.pread_us = pread_us_.load(std::memory_order_relaxed);
    out.refresh_hits = refresh_hits_.load(std::memory_order_relaxed);
    out.refresh_misses = refresh_misses_.load(std::memory_order_relaxed);
    out.total_physical_blocks = allocated_phys_blocks_;
    out.free_physical_blocks = free_phys_count_;
    out.disk_bytes = out.total_kv_bytes + out.total_idx_bytes;
    const uint64_t alive = (allocated_phys_blocks_ > free_phys_count_)
                               ? (allocated_phys_blocks_ - free_phys_count_)
                               : 0ULL;
    out.active_bytes = alive * (blk_record_bytes_ + idx_record_bytes_);
    out.direct_io_active = is_open_ && blk_direct_io_;
    return out;
}

size_t NvmeKvStore::cleanup_orphaned_files(const std::string& dir) {
    if (dir.empty()) return 0u;
    std::error_code ec;
    const std::filesystem::path dp = path_from_utf8(dir);
    if (!std::filesystem::exists(dp, ec) || !std::filesystem::is_directory(dp, ec)) {
        return 0u;
    }

    std::unordered_map<std::string, std::filesystem::path> blk_files;
    std::vector<std::pair<std::string, std::filesystem::path>> side_files;
    for (const auto& entry : std::filesystem::directory_iterator(dp, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const std::filesystem::path p = entry.path();
        const std::string fn = p.filename().string();
        if (fn.rfind("vkv_", 0) != 0) continue;
        const std::string ext = p.extension().string();
        const std::string stem = p.stem().string();
        if (ext == ".kvblk") {
            blk_files[stem] = p;
        } else if (ext == ".kvidx" || ext == ".kvman") {
            side_files.emplace_back(stem, p);
        }
    }

    std::unordered_set<std::string> live_stems;
    size_t removed = 0u;
    auto remove_if_exists = [&](const std::filesystem::path& p) {
        std::error_code rec;
        if (std::filesystem::remove(p, rec) && !rec) {
            ++removed;
        }
    };

    for (const auto& [stem, blk_p] : blk_files) {
#if defined(_WIN32)
        HANDLE h = CreateFileW(blk_p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            live_stems.insert(stem);
            continue;
        }
        CloseHandle(h);
        remove_if_exists(blk_p);
        remove_if_exists(dp / (stem + ".kvidx"));
        remove_if_exists(dp / (stem + ".kvman"));
#else
        const int fd = ::open(blk_p.c_str(), O_RDWR);
        if (fd < 0) {
            if (errno == EACCES || errno == EPERM || errno == EBUSY) {
                live_stems.insert(stem);
            }
            continue;
        }
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            live_stems.insert(stem);
            ::close(fd);
            continue;
        }
        // Unlink while holding LOCK_EX so no concurrent process can race on this stem.
        remove_if_exists(blk_p);
        remove_if_exists(dp / (stem + ".kvidx"));
        remove_if_exists(dp / (stem + ".kvman"));
        ::close(fd);
#endif
    }

    for (const auto& [stem, sp] : side_files) {
        if (live_stems.count(stem) > 0) continue;
        if (blk_files.count(stem) > 0) continue;
        remove_if_exists(sp);
    }

    return removed;
}

bool NvmeKvStore::open(std::string* err_out) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    if (is_open_) return true;

    if (cfg_.dir.empty() || cfg_.n_head_kv == 0 || cfg_.head_dim_k == 0 || cfg_.head_dim_v == 0) {
        if (err_out) *err_out = "NvmeKvStore: invalid config (empty dir or zero dimensions)";
        return false;
    }

    std::error_code ec;
    const std::filesystem::path dir_p = path_from_utf8(cfg_.dir);
    const std::filesystem::path blk_p = path_from_utf8(blk_path_);
    const std::filesystem::path idx_p = path_from_utf8(idx_path_);
    const std::filesystem::path man_p = path_from_utf8(man_path_);
    std::filesystem::create_directories(dir_p, ec);
    if (ec) {
        if (err_out) *err_out = "NvmeKvStore: failed to create directory: " + ec.message();
        return false;
    }

    if (!cfg_.persistent) {
        (void)cleanup_orphaned_files(cfg_.dir);
    }

    if (cfg_.check_disk_guard) {
        CacheWriteRequest req;
        req.cache_kind = "NVMe Virtual KV store (.kvblk/.kvidx)";
        req.target_dir = cfg_.dir;
        req.target_filename = blk_p.filename().string();
        req.estimated_bytes = std::min<uint64_t>(cfg_.max_bytes, 64ULL << 20);
        req.allow_skip_hint = true;
        const auto dec = evaluate_disk_cache_write(req);
        if (dec.verdict != CacheWriteVerdict::Allow) {
            if (err_out) *err_out = "NvmeKvStore: DiskCacheGuard blocked open: " + dec.message;
            ++stats_.guard_blocked_writes;
            return false;
        }
    }

    const bool had_manifest = cfg_.persistent && std::filesystem::exists(man_p, ec) &&
                              std::filesystem::exists(blk_p, ec) &&
                              std::filesystem::exists(idx_p, ec);

    VkvAlignedBuffer bhdr;
    if (!bhdr.resize_zero(static_cast<size_t>(kVkvSectorBytes))) {
        if (err_out) *err_out = "NvmeKvStore: failed to allocate header buffer";
        return false;
    }
    std::memcpy(bhdr.data(), kVkvBlkMagic, 8u);
    std::memcpy(bhdr.data() + 8u, &kVkvFormatVersion, sizeof(uint32_t));
    std::vector<uint8_t> ihdr(static_cast<size_t>(kVkvSectorBytes), 0);
    std::memcpy(ihdr.data(), kVkvIdxMagic, 8u);
    std::memcpy(ihdr.data() + 8u, &kVkvFormatVersion, sizeof(uint32_t));

    bool blk_hdr_written = false;
    blk_direct_io_ = false;

#if defined(_WIN32)
    const DWORD disp = had_manifest ? OPEN_EXISTING : CREATE_ALWAYS;
    const DWORD share_mode = cfg_.persistent ? FILE_SHARE_READ : 0;
    const DWORD idx_flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS;
    const DWORD blk_async_flags = idx_flags | FILE_FLAG_OVERLAPPED;
    const std::wstring w_idx_path = utf8_to_wide(idx_path_);
    const std::wstring w_blk_path = utf8_to_wide(blk_path_);
    HANDLE hidx = CreateFileW(w_idx_path.c_str(), GENERIC_READ | GENERIC_WRITE, share_mode,
                              nullptr, disp, idx_flags, nullptr);
    if (hidx == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = "NvmeKvStore: CreateFileW failed for .kvidx";
        return false;
    }
    HANDLE hblk = CreateFileW(w_blk_path.c_str(), GENERIC_READ | GENERIC_WRITE, share_mode,
                              nullptr, disp, blk_async_flags | FILE_FLAG_NO_BUFFERING, nullptr);
    if (hblk != INVALID_HANDLE_VALUE) {
        bool probe_ok = false;
        if (had_manifest) {
            VkvAlignedBuffer probe;
            if (probe.resize_zero(static_cast<size_t>(kVkvSectorBytes))) {
                probe_ok = win_overlapped_rw(hblk, false, probe.data(),
                                             static_cast<size_t>(kVkvSectorBytes), 0, true);
            }
        } else {
            if (win_overlapped_rw(hblk, true, bhdr.data(),
                                  static_cast<size_t>(kVkvSectorBytes), 0, true)) {
                probe_ok = true;
                blk_hdr_written = true;
            }
        }
        if (probe_ok) {
            blk_direct_io_ = true;
            blk_overlapped_ = true;
        } else {
            CloseHandle(hblk);
            hblk = INVALID_HANDLE_VALUE;
            blk_hdr_written = false;
        }
    }
    if (hblk == INVALID_HANDLE_VALUE) {
        hblk = CreateFileW(w_blk_path.c_str(), GENERIC_READ | GENERIC_WRITE, share_mode,
                           nullptr, disp, blk_async_flags, nullptr);
        blk_direct_io_ = false;
        blk_overlapped_ = (hblk != INVALID_HANDLE_VALUE);
    }
    if (hblk == INVALID_HANDLE_VALUE) {
        CloseHandle(hidx);
        if (err_out) *err_out = "NvmeKvStore: CreateFileW failed for .kvblk";
        return false;
    }
    blk_handle_ = hblk;
    idx_handle_ = hidx;
#else
    int flags = O_RDWR | O_CREAT;
    if (!had_manifest) flags |= O_TRUNC;
    idx_fd_ = ::open(idx_path_.c_str(), flags, 0600);
    if (idx_fd_ < 0) {
        if (err_out) *err_out = "NvmeKvStore: open() failed for .kvidx: " + std::string(std::strerror(errno));
        return false;
    }
#if defined(__APPLE__)
    blk_fd_ = ::open(blk_path_.c_str(), flags, 0600);
    if (blk_fd_ < 0) {
        ::close(idx_fd_);
        idx_fd_ = -1;
        if (err_out) *err_out = "NvmeKvStore: open() failed for .kvblk: " + std::string(std::strerror(errno));
        return false;
    }
    (void)::flock(blk_fd_, LOCK_EX | LOCK_NB);
    blk_direct_io_ = (::fcntl(blk_fd_, F_NOCACHE, 1) == 0);
    (void)::fcntl(blk_fd_, F_RDAHEAD, 0);
    (void)::fcntl(idx_fd_, F_NOCACHE, 1);
#elif defined(__linux__)
    (void)::posix_fadvise(idx_fd_, 0, 0, POSIX_FADV_RANDOM);
#ifdef O_DIRECT
    blk_fd_ = ::open(blk_path_.c_str(), flags | O_DIRECT, 0600);
    if (blk_fd_ >= 0) {
        (void)::flock(blk_fd_, LOCK_EX | LOCK_NB);
        bool probe_ok = false;
        if (had_manifest) {
            VkvAlignedBuffer probe;
            if (probe.resize_zero(static_cast<size_t>(kVkvSectorBytes))) {
                const ssize_t r = ::pread(blk_fd_, probe.data(), static_cast<size_t>(kVkvSectorBytes), 0);
                probe_ok = (r == static_cast<ssize_t>(kVkvSectorBytes));
            }
        } else {
            if (pwrite_fd_loop(blk_fd_, bhdr.data(), static_cast<size_t>(kVkvSectorBytes), 0)) {
                probe_ok = true;
                blk_hdr_written = true;
            }
        }
        if (probe_ok) {
            blk_direct_io_ = true;
        } else {
            ::close(blk_fd_);
            blk_fd_ = -1;
            blk_direct_io_ = false;
            blk_hdr_written = false;
        }
    }
#endif
    if (blk_fd_ < 0) {
        blk_fd_ = ::open(blk_path_.c_str(), flags, 0600);
        blk_direct_io_ = false;
        if (blk_fd_ >= 0) {
            (void)::flock(blk_fd_, LOCK_EX | LOCK_NB);
        }
    }
    if (blk_fd_ < 0) {
        ::close(idx_fd_);
        idx_fd_ = -1;
        if (err_out) *err_out = "NvmeKvStore: open() failed for .kvblk: " + std::string(std::strerror(errno));
        return false;
    }
#else
    blk_fd_ = ::open(blk_path_.c_str(), flags, 0600);
    if (blk_fd_ < 0) {
        ::close(idx_fd_);
        idx_fd_ = -1;
        if (err_out) *err_out = "NvmeKvStore: open() failed for .kvblk: " + std::string(std::strerror(errno));
        return false;
    }
    (void)::flock(blk_fd_, LOCK_EX | LOCK_NB);
#endif
#endif

    is_open_ = true;
    disk_guard_verified_blocks_ = 0;

    if (had_manifest) {
        std::string merr;
        if (load_manifest(&merr)) {
            return true;
        }
        // Incompatible manifest: truncate and start fresh (Invariant I4).
        next_phys_id_ = 0;
        allocated_phys_blocks_ = 0;
        free_phys_count_ = 0;
        disk_guard_verified_blocks_ = 0;
        free_phys_ids_.clear();
        free_phys_by_layer_.clear();
        layer_slabs_.clear();
        free_slab_ranges_.clear();
        phys_table_.clear();
        seq_blocks_.clear();
        phys_qsa_q8_.clear();
        superboxes_.clear();
        leaf_box_cache_for_rollup_.clear();
        blk_hdr_written = false;
#if defined(_WIN32)
        if (blk_handle_) (void)win_set_file_size(static_cast<HANDLE>(blk_handle_), 0);
        if (idx_handle_) (void)win_set_file_size(static_cast<HANDLE>(idx_handle_), 0);
#else
        (void)::ftruncate(blk_fd_, 0);
        (void)::ftruncate(idx_fd_, 0);
#endif
    }

    // Write 4 KiB sector-aligned headers at offset 0 of .kvblk and .kvidx.
    if ((!blk_hdr_written && !pwrite_exact_locked(blk_fd_arg(), bhdr.data(), bhdr.size(), 0)) ||
        !pwrite_exact_locked(idx_fd_arg(), ihdr.data(), ihdr.size(), 0)) {
        if (err_out) *err_out = "NvmeKvStore: failed to write header sector";
        close_locked();
        return false;
    }
    stats_.total_kv_bytes = kVkvSectorBytes;
    stats_.total_idx_bytes = kVkvSectorBytes;
    return true;
}

void NvmeKvStore::wait_for_active_blk_reads_locked() {
    std::unique_lock<std::mutex> lk(io_mu_);
    io_cv_.wait(lk, [this]() { return active_blk_reads_ == 0u; });
}

void NvmeKvStore::close() {
    std::unique_lock<std::shared_mutex> lock(mu_);
    wait_for_active_blk_reads_locked();
    close_locked();
}

void NvmeKvStore::close_locked() {
    if (!is_open_) return;

    if (cfg_.persistent) {
        (void)persist_manifest(nullptr);
    }

#if defined(_WIN32)
    if (blk_handle_) { CloseHandle(static_cast<HANDLE>(blk_handle_)); blk_handle_ = nullptr; }
    if (idx_handle_) { CloseHandle(static_cast<HANDLE>(idx_handle_)); idx_handle_ = nullptr; }
    blk_overlapped_ = false;
    if (!cfg_.persistent) {
        std::error_code ec;
        std::filesystem::remove(path_from_utf8(blk_path_), ec);
        std::filesystem::remove(path_from_utf8(idx_path_), ec);
        std::filesystem::remove(path_from_utf8(man_path_), ec);
    }
#else
    if (!cfg_.persistent) {
        // Unlink while holding LOCK_EX on blk_fd_ to prevent cleanup races.
        std::error_code ec;
        std::filesystem::remove(path_from_utf8(blk_path_), ec);
        std::filesystem::remove(path_from_utf8(idx_path_), ec);
        std::filesystem::remove(path_from_utf8(man_path_), ec);
    }
    if (blk_fd_ >= 0) { ::close(blk_fd_); blk_fd_ = -1; }
    if (idx_fd_ >= 0) { ::close(idx_fd_); idx_fd_ = -1; }
#endif
    phys_qsa_q8_.clear();
    disk_guard_verified_blocks_ = 0;
    blk_direct_io_ = false;
    is_open_ = false;
}

bool NvmeKvStore::pread_exact_locked(int fd, void* dst, size_t nbytes, uint64_t offset) const {
    if (nbytes == 0) return true;
#if defined(__linux__) || defined(_WIN32)
    if (blk_direct_io_ && fd == blk_fd_arg()) {
        if ((offset % kVkvSectorBytes) != 0 ||
            (nbytes % kVkvSectorBytes) != 0 ||
            (reinterpret_cast<uintptr_t>(dst) % kVkvDirectIoAlign) != 0) {
            return false;
        }
    }
#endif
#if defined(_WIN32)
    HANDLE h = (fd == 0) ? static_cast<HANDLE>(blk_handle_) : static_cast<HANDLE>(idx_handle_);
    const bool ov = (fd == 0 && blk_overlapped_);
    return win_overlapped_rw(h, false, dst, nbytes, offset, ov);
#else
    return pread_fd_loop(fd, dst, nbytes, offset);
#endif
}

bool NvmeKvStore::pwrite_exact_locked(int fd, const void* src, size_t nbytes, uint64_t offset) const {
    if (nbytes == 0) return true;
#if defined(__linux__) || defined(_WIN32)
    if (blk_direct_io_ && fd == blk_fd_arg()) {
        if ((offset % kVkvSectorBytes) != 0 ||
            (nbytes % kVkvSectorBytes) != 0 ||
            (reinterpret_cast<uintptr_t>(src) % kVkvDirectIoAlign) != 0) {
            return false;
        }
    }
#endif
#if defined(_WIN32)
    HANDLE h = (fd == 0) ? static_cast<HANDLE>(blk_handle_) : static_cast<HANDLE>(idx_handle_);
    const bool ov = (fd == 0 && blk_overlapped_);
    return win_overlapped_rw(h, true, const_cast<void*>(src), nbytes, offset, ov);
#else
    return pwrite_fd_loop(fd, src, nbytes, offset);
#endif
}

bool NvmeKvStore::read_coalesced_bytes_locked(
    const std::vector<std::pair<uint64_t, uint64_t>>& runs_off_len,
    std::vector<VkvAlignedBuffer>& out_bufs) const {
    out_bufs.resize(runs_off_len.size());
    if (runs_off_len.empty()) return true;

#if defined(__linux__) && defined(PHOLLAMA_HAS_IO_URING)
    if (blk_fd_ >= 0 && runs_off_len.size() >= 2) {
        struct VkvIoUringCache {
            struct io_uring ring{};
            unsigned qd = 0;
            unsigned max_supported_qd = 256u;
            bool initialized = false;
            bool permanently_unavailable = false;
            ~VkvIoUringCache() { reset(); }
            void reset() {
                if (initialized) {
                    io_uring_queue_exit(&ring);
                    initialized = false;
                    qd = 0;
                }
            }
            bool ensure(unsigned target_qd) {
                if (permanently_unavailable) return false;
                const unsigned capped = std::clamp<unsigned>(target_qd, 2u, max_supported_qd);
                if (initialized && qd >= capped) return true;
                reset();
                for (unsigned try_qd = capped; try_qd >= 8u; try_qd /= 2u) {
                    if (io_uring_queue_init(try_qd, &ring, 0) == 0) {
                        qd = try_qd;
                        max_supported_qd = std::min(max_supported_qd, try_qd);
                        initialized = true;
                        return true;
                    }
                    if (try_qd <= 8u) break;
                }
                if (capped < 8u && io_uring_queue_init(capped, &ring, 0) == 0) {
                    qd = capped;
                    max_supported_qd = std::min(max_supported_qd, capped);
                    initialized = true;
                    return true;
                }
                permanently_unavailable = true;
                return false;
            }
        };
        thread_local VkvIoUringCache tl_ring;
        const unsigned desired_qd = std::clamp<unsigned>(std::max<unsigned>(cfg_.io_queue_depth, 2u), 2u, 256u);
        const size_t n_runs = runs_off_len.size();
        if (tl_ring.ensure(desired_qd)) {
            const unsigned qd = static_cast<unsigned>(std::min<size_t>(tl_ring.qd, n_runs));
            bool all_ok = true;
            for (size_t i = 0; i < n_runs; ++i) {
                if (runs_off_len[i].second > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                    !out_bufs[i].resize(static_cast<size_t>(runs_off_len[i].second))) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                size_t next_prep = 0;
                size_t unsubmitted_sqes = 0;
                size_t kernel_inflight = 0;
                size_t completed = 0;
                bool fatal_ring_err = false;
                while (all_ok && completed < n_runs) {
                    while (next_prep < n_runs && (kernel_inflight + unsubmitted_sqes) < qd) {
                        struct io_uring_sqe* sqe = io_uring_get_sqe(&tl_ring.ring);
                        if (!sqe) break;
                        io_uring_prep_read(sqe, blk_fd_, out_bufs[next_prep].data(),
                                           static_cast<unsigned>(runs_off_len[next_prep].second),
                                           runs_off_len[next_prep].first);
                        io_uring_sqe_set_data(sqe, reinterpret_cast<void*>(static_cast<uintptr_t>(next_prep)));
                        ++next_prep;
                        ++unsubmitted_sqes;
                    }
                    if (unsubmitted_sqes > 0) {
                        int sret = 0;
                        do {
                            sret = io_uring_submit(&tl_ring.ring);
                        } while (sret == -EINTR);
                        if (sret > 0) {
                            const size_t accepted = std::min<size_t>(static_cast<size_t>(sret), unsubmitted_sqes);
                            kernel_inflight += accepted;
                            unsubmitted_sqes -= accepted;
                            if (unsubmitted_sqes > 0) {
                                // Partial acceptance: stop preparing more, drain kernel_inflight, reset ring.
                                all_ok = false;
                                fatal_ring_err = true;
                                break;
                            }
                        } else {
                            // Zero or negative submit return: never wait on unsubmitted SQEs.
                            all_ok = false;
                            fatal_ring_err = true;
                            break;
                        }
                    }
                    if (kernel_inflight == 0) {
                        if (next_prep >= n_runs) break;
                        all_ok = false;
                        fatal_ring_err = true;
                        break;
                    }
                    struct io_uring_cqe* cqe = nullptr;
                    int wret = 0;
                    do {
                        wret = io_uring_wait_cqe(&tl_ring.ring, &cqe);
                    } while (wret == -EINTR);
                    if (wret < 0 || !cqe) {
                        all_ok = false;
                        fatal_ring_err = true;
                        break;
                    }
                    while (true) {
                        const size_t idx = static_cast<size_t>(reinterpret_cast<uintptr_t>(io_uring_cqe_get_data(cqe)));
                        const int res = cqe->res;
                        io_uring_cqe_seen(&tl_ring.ring, cqe);
                        --kernel_inflight;
                        ++completed;
                        if (idx >= n_runs || res != static_cast<int>(runs_off_len[idx].second)) {
                            all_ok = false;
                        }
                        if (kernel_inflight == 0 || io_uring_peek_cqe(&tl_ring.ring, &cqe) != 0 || !cqe) break;
                    }
                }
                while (kernel_inflight > 0) {
                    struct io_uring_cqe* cqe = nullptr;
                    int wret = 0;
                    do {
                        wret = io_uring_wait_cqe(&tl_ring.ring, &cqe);
                    } while (wret == -EINTR);
                    if (wret < 0 || !cqe) {
                        fatal_ring_err = true;
                        break;
                    }
                    io_uring_cqe_seen(&tl_ring.ring, cqe);
                    --kernel_inflight;
                }
                if (fatal_ring_err || unsubmitted_sqes > 0) {
                    tl_ring.reset();
                }
                if (all_ok) return true;
            }
        }
    }
#endif

    // QD=16 async overlapped ReadFile batching on Windows.
#if defined(_WIN32)
    if (blk_overlapped_ && blk_handle_ && runs_off_len.size() >= 2 && cfg_.io_queue_depth > 1) {
        bool all_fit = true;
        for (size_t i = 0; i < runs_off_len.size(); ++i) {
            if (runs_off_len[i].second == 0 || runs_off_len[i].second > (64ULL << 20)) {
                all_fit = false;
                break;
            }
            if (blk_direct_io_ && ((runs_off_len[i].first % kVkvSectorBytes) != 0 ||
                                   (runs_off_len[i].second % kVkvSectorBytes) != 0)) {
                return false;
            }
            if (!out_bufs[i].resize(static_cast<size_t>(runs_off_len[i].second))) {
                return false;
            }
        }
        if (all_fit) {
            const size_t qd = std::min<size_t>(std::min<size_t>(cfg_.io_queue_depth, 64u), runs_off_len.size());
            struct EventPoolGuard {
                std::vector<HANDLE> evs;
                ~EventPoolGuard() {
                    for (HANDLE e : evs) {
                        if (e) CloseHandle(e);
                    }
                }
            } ep;
            ep.evs.resize(qd, nullptr);
            bool ev_ok = true;
            for (size_t k = 0; k < qd; ++k) {
                ep.evs[k] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!ep.evs[k]) {
                    ev_ok = false;
                    break;
                }
            }
            if (ev_ok) {
                HANDLE h = static_cast<HANDLE>(blk_handle_);
                std::vector<OVERLAPPED> ovs(qd);
                std::vector<uint8_t> submitted(qd, 0);
                bool all_ok = true;
                for (size_t base = 0; base < runs_off_len.size() && all_ok; base += qd) {
                    const size_t cnt = std::min<size_t>(qd, runs_off_len.size() - base);
                    std::fill(submitted.begin(), submitted.end(), 0);
                    for (size_t k = 0; k < cnt; ++k) {
                        ResetEvent(ep.evs[k]);
                        ovs[k] = OVERLAPPED{};
                        const uint64_t off = runs_off_len[base + k].first;
                        const DWORD len = static_cast<DWORD>(runs_off_len[base + k].second);
                        ovs[k].Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
                        ovs[k].OffsetHigh = static_cast<DWORD>(off >> 32);
                        ovs[k].hEvent = ep.evs[k];
                        const BOOL ok = ReadFile(h, out_bufs[base + k].data(), len, nullptr, &ovs[k]);
                        if (ok || GetLastError() == ERROR_IO_PENDING) {
                            submitted[k] = 1;
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    // Always complete every already-submitted overlapped read before buffers can be freed.
                    for (size_t k = 0; k < cnt; ++k) {
                        if (!submitted[k]) continue;
                        DWORD got = 0;
                        const DWORD expected = static_cast<DWORD>(runs_off_len[base + k].second);
                        if (!GetOverlappedResult(h, &ovs[k], &got, TRUE) || got != expected) {
                            all_ok = false;
                        }
                    }
                }
                return all_ok;
            }
        }
    }
#endif

    // QD=16 parallel pread on macOS (GCD) / POSIX / Windows fallback (persistent worker pool).
    for (size_t i = 0; i < runs_off_len.size(); ++i) {
        if (!out_bufs[i].resize(static_cast<size_t>(runs_off_len[i].second))) {
            return false;
        }
    }
    const int fd_arg = blk_fd_arg();
    if (runs_off_len.size() <= 2 || cfg_.io_queue_depth <= 1) {
        for (size_t i = 0; i < runs_off_len.size(); ++i) {
            if (!pread_exact_locked(fd_arg, out_bufs[i].data(), out_bufs[i].size(), runs_off_len[i].first)) {
                return false;
            }
        }
        return true;
    }

    struct ActiveIoGuard {
        std::atomic<size_t>& counter;
        size_t active = 1u;
        explicit ActiveIoGuard(std::atomic<size_t>& c) : counter(c) {
            active = counter.fetch_add(1u, std::memory_order_relaxed) + 1u;
        }
        ~ActiveIoGuard() {
            counter.fetch_sub(1u, std::memory_order_relaxed);
        }
        ActiveIoGuard(const ActiveIoGuard&) = delete;
        ActiveIoGuard& operator=(const ActiveIoGuard&) = delete;
    } io_guard(g_vkv_active_io_jobs);

#if defined(__APPLE__)
    if (io_guard.active == 1u) {
        struct DispatchCtx {
            const NvmeKvStore* self;
            int fd;
            const std::pair<uint64_t, uint64_t>* runs;
            VkvAlignedBuffer* bufs;
            std::atomic<bool> ok{true};
        };
        DispatchCtx dctx{this, fd_arg, runs_off_len.data(), out_bufs.data(), true};
        dispatch_apply_f(runs_off_len.size(),
                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                         &dctx,
                         [](void* raw, size_t i) {
                             auto* ctx = static_cast<DispatchCtx*>(raw);
                             if (!ctx->ok.load(std::memory_order_relaxed)) return;
                             if (!ctx->self->pread_exact_locked(ctx->fd,
                                                                ctx->bufs[i].data(),
                                                                ctx->bufs[i].size(),
                                                                ctx->runs[i].first)) {
                                 ctx->ok.store(false, std::memory_order_relaxed);
                             }
                         });
        return dctx.ok.load(std::memory_order_relaxed);
    }
    // Overlapping multi-sequence workers partition the global cap of 64 GCD tasks
    // while pulling run indices monotonically via an atomic cursor.
    constexpr size_t kVkvMacMaxGlobalIoTasks = 64u;
    const size_t n_slices = std::min(runs_off_len.size(),
                                     std::max<size_t>(8u, kVkvMacMaxGlobalIoTasks / io_guard.active));
    struct DispatchCtx {
        const NvmeKvStore* self;
        int fd;
        const std::pair<uint64_t, uint64_t>* runs;
        VkvAlignedBuffer* bufs;
        size_t n_runs;
        std::atomic<size_t> next_run{0u};
        std::atomic<bool> ok{true};
    };
    DispatchCtx dctx{this, fd_arg, runs_off_len.data(), out_bufs.data(), runs_off_len.size(), 0u, true};
    dispatch_apply_f(n_slices,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &dctx,
                     [](void* raw, size_t /*s*/) {
                         auto* ctx = static_cast<DispatchCtx*>(raw);
                         while (true) {
                             if (!ctx->ok.load(std::memory_order_relaxed)) return;
                             const size_t i = ctx->next_run.fetch_add(1u, std::memory_order_relaxed);
                             if (i >= ctx->n_runs) return;
                             if (!ctx->self->pread_exact_locked(ctx->fd,
                                                                ctx->bufs[i].data(),
                                                                ctx->bufs[i].size(),
                                                                ctx->runs[i].first)) {
                                 ctx->ok.store(false, std::memory_order_relaxed);
                                 return;
                             }
                         }
                     });
    return dctx.ok.load(std::memory_order_relaxed);
#else
    std::atomic<bool> ok{true};
    auto read_task = [&](size_t i) {
        if (!ok.load(std::memory_order_relaxed)) return;
        if (!pread_exact_locked(fd_arg, out_bufs[i].data(), out_bufs[i].size(), runs_off_len[i].first)) {
            ok.store(false, std::memory_order_relaxed);
        }
    };
    if (io_pool_) {
        const size_t max_conc = (io_guard.active > 1u)
                                    ? std::max<size_t>(1u, io_pool_->max_threads() / io_guard.active)
                                    : 0u;
        io_pool_->parallel_for(runs_off_len.size(), read_task, max_conc);
    } else {
        for (size_t i = 0; i < runs_off_len.size(); ++i) read_task(i);
    }
    return ok.load(std::memory_order_relaxed);
#endif
}

uint64_t NvmeKvStore::allocate_phys_id_locked(uint32_t seq_id,
                                              uint32_t layer,
                                              uint64_t& out_blk_off,
                                              uint64_t& out_idx_off,
                                              bool& out_reused) {
    uint64_t pid = 0;
    const LayerSeqKey lsk{seq_id, layer};
    auto sit = layer_slabs_.find(lsk);
    if (sit != layer_slabs_.end() && sit->second.first < sit->second.second) {
        pid = sit->second.first++;
        out_reused = false;
        ++allocated_phys_blocks_;
    } else if (auto fit = free_phys_by_layer_.find(layer);
               fit != free_phys_by_layer_.end() && !fit->second.empty()) {
        pid = fit->second.back();
        fit->second.pop_back();
        out_reused = true;
        if (free_phys_count_ > 0) --free_phys_count_;
    } else if (!free_phys_ids_.empty()) {
        pid = free_phys_ids_.back();
        free_phys_ids_.pop_back();
        out_reused = true;
        if (free_phys_count_ > 0) --free_phys_count_;
    } else if (!free_slab_ranges_.empty()) {
        auto range = free_slab_ranges_.back();
        free_slab_ranges_.pop_back();
        pid = range.first;
        if (range.first + 1ULL < range.second) {
            layer_slabs_[lsk] = {range.first + 1ULL, range.second};
        }
        out_reused = false;
        ++allocated_phys_blocks_;
    } else {
        const uint64_t base = next_phys_id_;
        next_phys_id_ += kLayerSlabBlocks;
        pid = base;
        layer_slabs_[lsk] = {base + 1ULL, base + kLayerSlabBlocks};
        out_reused = false;
        ++allocated_phys_blocks_;
    }
    out_blk_off = kVkvSectorBytes + pid * blk_record_bytes_;
    out_idx_off = kVkvSectorBytes + pid * idx_record_bytes_;
    return pid;
}

bool NvmeKvStore::write_block_record_locked(uint32_t seq_id,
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
                                            uint64_t* out_phys_id) {
    if (!is_open_) return false;
    if (k_nbytes != k_payload_bytes_ || v_nbytes != v_payload_bytes_) return false;

    const uint64_t projected = stats_.total_kv_bytes + stats_.total_idx_bytes +
                               blk_record_bytes_ + idx_record_bytes_;
    if (cfg_.max_bytes > 0 && free_phys_count_ == 0 && projected > cfg_.max_bytes) {
        ++stats_.guard_blocked_writes;
        return false;
    }
    if (cfg_.check_disk_guard && free_phys_count_ == 0) {
        if (disk_guard_verified_blocks_ == 0) {
            const uint64_t rec_bytes = blk_record_bytes_ + idx_record_bytes_;
            if (check_runtime_disk_floor(cfg_.dir, 64ULL * rec_bytes)) {
                disk_guard_verified_blocks_ = 64u;
            } else if (check_runtime_disk_floor(cfg_.dir, rec_bytes)) {
                disk_guard_verified_blocks_ = 1u;
            } else {
                ++stats_.guard_blocked_writes;
                return false;
            }
        }
        --disk_guard_verified_blocks_;
    }

    const uint64_t t0 = now_us();
    uint64_t blk_off = 0;
    uint64_t idx_off = 0;
    bool reused = false;
    const uint64_t pid = allocate_phys_id_locked(seq_id, layer, blk_off, idx_off, reused);

    // Pack 4 KiB-aligned .kvblk record.
    VkvAlignedBuffer rec;
    if (!rec.resize_zero(static_cast<size_t>(blk_record_bytes_))) {
        free_phys_by_layer_[layer].push_back(pid);
        ++free_phys_count_;
        return false;
    }
    VkvBlkRecordHeader hdr{};
    hdr.physical_id = pid;
    hdr.layer = layer;
    hdr.start_pos = start_pos;
    hdr.n_valid = std::min(n_valid, cfg_.block_tokens);
    hdr.k_nbytes = static_cast<uint32_t>(k_nbytes);
    hdr.v_nbytes = static_cast<uint32_t>(v_nbytes);
    std::memcpy(rec.data(), &hdr, sizeof(hdr));
    size_t off = sizeof(hdr);
    std::memcpy(rec.data() + off, k_data, k_nbytes);
    off += k_nbytes;
    std::memcpy(rec.data() + off, v_data, v_nbytes);
    off += v_nbytes;

    std::vector<int32_t> pos_vec(cfg_.block_tokens, -1);
    for (uint32_t t = 0; t < hdr.n_valid; ++t) {
        pos_vec[t] = token_pos ? token_pos[t] : (start_pos + static_cast<int32_t>(t));
    }
    std::memcpy(rec.data() + off, pos_vec.data(), pos_vec.size() * sizeof(int32_t));

    // Pack .kvidx record.
    std::vector<uint8_t> irec(static_cast<size_t>(idx_record_bytes_), 0);
    if (cfg_.index_kind == VkvIndexKind::QsaPooledKey && pooled_idx_key && cfg_.idx_dim > 0) {
        vkv_quantize_q8_0(pooled_idx_key, cfg_.idx_dim, irec.data());
    } else if (cfg_.index_kind == VkvIndexKind::HierarchicalBox && box_keys_f32) {
        const uint64_t per_group = 4ULL + 2ULL * static_cast<uint64_t>(cfg_.head_dim_k);
        std::vector<VkvMinMaxBox> boxes;
        boxes.reserve(cfg_.n_head_kv);
        for (uint32_t g = 0; g < cfg_.n_head_kv; ++g) {
            const float* g_vecs = box_keys_f32 + static_cast<size_t>(g) * cfg_.block_tokens * cfg_.head_dim_k;
            VkvMinMaxBox b = VkvMinMaxBox::from_vectors(g_vecs, hdr.n_valid, cfg_.head_dim_k);
            uint8_t* dst = irec.data() + static_cast<size_t>(g) * per_group;
            std::memcpy(dst, &b.scale_f16, 2u);
            std::memcpy(dst + 4u, b.bmin.data(), cfg_.head_dim_k);
            std::memcpy(dst + 4u + cfg_.head_dim_k, b.bmax.data(), cfg_.head_dim_k);
            boxes.push_back(std::move(b));
        }
        leaf_box_cache_for_rollup_[pid] = std::move(boxes);
    }

    const int bfd = blk_fd_arg();
    const int ifd = idx_fd_arg();
    if (!pwrite_exact_locked(bfd, rec.data(), rec.size(), blk_off) ||
        !pwrite_exact_locked(ifd, irec.data(), irec.size(), idx_off)) {
        free_phys_by_layer_[layer].push_back(pid);
        ++free_phys_count_;
        leaf_box_cache_for_rollup_.erase(pid);
        return false;
    }

    PhysBlockRecord prec;
    prec.physical_id = pid;
    prec.refcount = 1;
    prec.layer = layer;
    prec.start_pos = start_pos;
    prec.n_valid = hdr.n_valid;
    prec.blk_offset = blk_off;
    prec.idx_offset = idx_off;
    prec.token_pos.assign(pos_vec.begin(), pos_vec.begin() + hdr.n_valid);
    prec.alive = true;
    phys_table_[pid] = std::move(prec);

    const LayerSeqKey lsk{seq_id, layer};
    seq_blocks_[lsk].push_back(pid);
    if (cfg_.index_kind == VkvIndexKind::QsaPooledKey && cfg_.idx_dim > 0) {
        const size_t q8_row_b = vkv_q8_0_row_bytes(cfg_.idx_dim);
        const size_t need = static_cast<size_t>(pid + 1u) * q8_row_b;
        if (need > phys_qsa_q8_.capacity()) {
            phys_qsa_q8_.reserve(std::max(need, phys_qsa_q8_.capacity() * 2u));
        }
        if (phys_qsa_q8_.size() < need) phys_qsa_q8_.resize(need, 0);
        std::memcpy(phys_qsa_q8_.data() + static_cast<size_t>(pid) * q8_row_b, irec.data(), q8_row_b);
    }
    if (cfg_.index_kind == VkvIndexKind::HierarchicalBox && box_keys_f32) {
        rebuild_superboxes_locked(seq_id, layer);
    }

    if (!reused) {
        stats_.total_kv_bytes += blk_record_bytes_;
        stats_.total_idx_bytes += idx_record_bytes_;
    }
    ++stats_.pwrite_ops;
    stats_.pwrite_us += (now_us() - t0);
    if (out_phys_id) *out_phys_id = pid;
    return true;
}

bool NvmeKvStore::append_block_f32(uint32_t seq_id,
                                   uint32_t layer,
                                   int32_t start_pos,
                                   uint32_t n_valid,
                                   const float* k_f32,
                                   const float* v_f32,
                                   const float* pooled_idx_key,
                                   const int32_t* token_pos,
                                   uint64_t* out_phys_id) {
    if (!k_f32 || !v_f32) return false;
    const size_t n_rows = static_cast<size_t>(cfg_.n_head_kv) * static_cast<size_t>(cfg_.block_tokens);
    const size_t k_row_b = vkv_quant_row_bytes(cfg_.quant, false, cfg_.head_dim_k);
    const size_t v_row_b = vkv_quant_row_bytes(cfg_.quant, true, cfg_.head_dim_v);

    std::vector<uint8_t> k_buf(static_cast<size_t>(k_payload_bytes_), 0);
    std::vector<uint8_t> v_buf(static_cast<size_t>(v_payload_bytes_), 0);
    std::vector<float> tmp_k(cfg_.head_dim_k);
    std::vector<float> tmp_v(cfg_.head_dim_v);
    const bool use_had_k = cfg_.hadamard_enabled &&
                           (cfg_.quant == VkvQuantType::Hq4_0 || cfg_.quant == VkvQuantType::AsymQ8K_Q4V) &&
                           is_pow2(cfg_.head_dim_k);
    const bool use_had_v = cfg_.hadamard_enabled &&
                           (cfg_.quant == VkvQuantType::Hq4_0 || cfg_.quant == VkvQuantType::AsymQ8K_Q4V) &&
                           is_pow2(cfg_.head_dim_v);

    for (size_t r = 0; r < n_rows; ++r) {
        std::memcpy(tmp_k.data(), k_f32 + r * cfg_.head_dim_k, cfg_.head_dim_k * sizeof(float));
        if (use_had_k) vkv_walsh_hadamard_inplace(tmp_k.data(), cfg_.head_dim_k);
        if (cfg_.quant == VkvQuantType::Hq4_0) {
            vkv_quantize_q4_0(tmp_k.data(), cfg_.head_dim_k, k_buf.data() + r * k_row_b);
        } else {
            vkv_quantize_q8_0(tmp_k.data(), cfg_.head_dim_k, k_buf.data() + r * k_row_b);
        }

        std::memcpy(tmp_v.data(), v_f32 + r * cfg_.head_dim_v, cfg_.head_dim_v * sizeof(float));
        if (use_had_v) vkv_walsh_hadamard_inplace(tmp_v.data(), cfg_.head_dim_v);
        if (cfg_.quant == VkvQuantType::Q8_0) {
            vkv_quantize_q8_0(tmp_v.data(), cfg_.head_dim_v, v_buf.data() + r * v_row_b);
        } else {
            vkv_quantize_q4_0(tmp_v.data(), cfg_.head_dim_v, v_buf.data() + r * v_row_b);
        }
    }

    std::unique_lock<std::shared_mutex> lock(mu_);
    return write_block_record_locked(seq_id, layer, start_pos, n_valid,
                                     k_buf.data(), k_buf.size(),
                                     v_buf.data(), v_buf.size(),
                                     pooled_idx_key,
                                     (cfg_.index_kind == VkvIndexKind::HierarchicalBox) ? k_f32 : nullptr,
                                     token_pos, out_phys_id);
}

bool NvmeKvStore::append_block_raw(uint32_t seq_id,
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
                                   uint64_t* out_phys_id) {
    if (!k_bytes || !v_bytes) return false;
    std::unique_lock<std::shared_mutex> lock(mu_);
    return write_block_record_locked(seq_id, layer, start_pos, n_valid,
                                     static_cast<const uint8_t*>(k_bytes), k_nbytes,
                                     static_cast<const uint8_t*>(v_bytes), v_nbytes,
                                     pooled_idx_key, box_keys_f32, token_pos, out_phys_id);
}

void NvmeKvStore::release_phys_locked(uint64_t phys_id) {
    auto it = phys_table_.find(phys_id);
    if (it == phys_table_.end() || !it->second.alive) return;
    assert(it->second.refcount > 0);
    if (it->second.refcount > 0) --it->second.refcount;
    if (it->second.refcount == 0) {
        it->second.alive = false;
        free_phys_by_layer_[it->second.layer].push_back(phys_id);
        ++free_phys_count_;
        leaf_box_cache_for_rollup_.erase(phys_id);
        ++stats_.cow_freed_blocks;
    }
}

bool NvmeKvStore::fork_sequence(uint32_t src_seq_id, uint32_t dst_seq_id) {
    if (src_seq_id == dst_seq_id) return true;
    std::unique_lock<std::shared_mutex> lock(mu_);
    wait_for_active_blk_reads_locked();
    // Drop any previous blocks owned by dst_seq_id first.
    for (auto it = seq_blocks_.begin(); it != seq_blocks_.end();) {
        if (it->first.seq_id == dst_seq_id) {
            for (uint64_t pid : it->second) release_phys_locked(pid);
            it = seq_blocks_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = superboxes_.begin(); it != superboxes_.end();) {
        if (it->first.seq_id == dst_seq_id) it = superboxes_.erase(it);
        else ++it;
    }

    std::vector<std::pair<LayerSeqKey, std::vector<uint64_t>>> copies;
    for (const auto& kv : seq_blocks_) {
        if (kv.first.seq_id == src_seq_id) {
            copies.emplace_back(LayerSeqKey{dst_seq_id, kv.first.layer}, kv.second);
        }
    }
    for (auto& c : copies) {
        for (uint64_t pid : c.second) {
            auto pit = phys_table_.find(pid);
            if (pit != phys_table_.end() && pit->second.alive) {
                ++pit->second.refcount;
            }
        }
        const uint32_t layer = c.first.layer;
        seq_blocks_[c.first] = std::move(c.second);
        if (cfg_.index_kind == VkvIndexKind::HierarchicalBox) {
            for (uint32_t g = 0; g < cfg_.n_head_kv; ++g) {
                auto sit = superboxes_.find(BoxGroupKey{src_seq_id, layer, g});
                if (sit != superboxes_.end()) {
                    superboxes_[BoxGroupKey{dst_seq_id, layer, g}] = sit->second;
                }
            }
        }
    }
    ++stats_.cow_forks;
    return true;
}

void NvmeKvStore::truncate_sequence(uint32_t seq_id, int32_t max_keep_pos_inclusive) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    wait_for_active_blk_reads_locked();
    std::vector<uint32_t> touched_layers;
    for (auto& kv : seq_blocks_) {
        if (kv.first.seq_id != seq_id) continue;
        auto& vec = kv.second;
        size_t keep = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto pit = phys_table_.find(vec[i]);
            if (pit == phys_table_.end() || !pit->second.alive) continue;
            const int32_t end_pos = pit->second.start_pos + static_cast<int32_t>(pit->second.n_valid) - 1;
            if (max_keep_pos_inclusive >= 0 && end_pos <= max_keep_pos_inclusive) {
                vec[keep++] = vec[i];
            } else {
                release_phys_locked(vec[i]);
            }
        }
        if (keep != vec.size()) {
            vec.resize(keep);
            touched_layers.push_back(kv.first.layer);
        }
    }
    if (cfg_.index_kind == VkvIndexKind::HierarchicalBox) {
        for (uint32_t l : touched_layers) {
            rebuild_superboxes_locked(seq_id, l);
        }
    }
}

void NvmeKvStore::truncate_sequences_below(uint32_t limit_exclusive, int32_t max_keep_pos_inclusive) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    wait_for_active_blk_reads_locked();
    std::vector<LayerSeqKey> touched;
    for (auto& kv : seq_blocks_) {
        if (kv.first.seq_id >= limit_exclusive) continue;
        auto& vec = kv.second;
        size_t keep = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto pit = phys_table_.find(vec[i]);
            if (pit == phys_table_.end() || !pit->second.alive) continue;
            const int32_t end_pos = pit->second.start_pos + static_cast<int32_t>(pit->second.n_valid) - 1;
            if (max_keep_pos_inclusive >= 0 && end_pos <= max_keep_pos_inclusive) {
                vec[keep++] = vec[i];
            } else {
                release_phys_locked(vec[i]);
            }
        }
        if (keep != vec.size()) {
            vec.resize(keep);
            touched.push_back(kv.first);
        }
    }
    if (cfg_.index_kind == VkvIndexKind::HierarchicalBox) {
        for (const auto& lsk : touched) {
            rebuild_superboxes_locked(lsk.seq_id, lsk.layer);
        }
    }
}

void NvmeKvStore::drop_sequence(uint32_t seq_id) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    wait_for_active_blk_reads_locked();
    for (auto it = seq_blocks_.begin(); it != seq_blocks_.end();) {
        if (it->first.seq_id == seq_id) {
            for (uint64_t pid : it->second) release_phys_locked(pid);
            it = seq_blocks_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = layer_slabs_.begin(); it != layer_slabs_.end();) {
        if (it->first.seq_id == seq_id) {
            if (it->second.first < it->second.second) {
                free_slab_ranges_.push_back(it->second);
            }
            it = layer_slabs_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = superboxes_.begin(); it != superboxes_.end();) {
        if (it->first.seq_id == seq_id) it = superboxes_.erase(it);
        else ++it;
    }
    if (seq_blocks_.empty() && allocated_phys_blocks_ == free_phys_count_ && allocated_phys_blocks_ > 0) {
        phys_table_.clear();
        phys_qsa_q8_.clear();
        leaf_box_cache_for_rollup_.clear();
        free_phys_ids_.clear();
        free_phys_by_layer_.clear();
        free_slab_ranges_.clear();
        next_phys_id_ = 0;
        allocated_phys_blocks_ = 0;
        free_phys_count_ = 0;
        disk_guard_verified_blocks_ = 0;
        stats_.total_kv_bytes = is_open_ ? kVkvSectorBytes : 0;
        stats_.total_idx_bytes = is_open_ ? kVkvSectorBytes : 0;
#if defined(_WIN32)
        if (is_open_ && blk_handle_) (void)win_set_file_size(static_cast<HANDLE>(blk_handle_), kVkvSectorBytes);
        if (is_open_ && idx_handle_) (void)win_set_file_size(static_cast<HANDLE>(idx_handle_), kVkvSectorBytes);
#else
        if (is_open_ && blk_fd_ >= 0) (void)::ftruncate(blk_fd_, static_cast<off_t>(kVkvSectorBytes));
        if (is_open_ && idx_fd_ >= 0) (void)::ftruncate(idx_fd_, static_cast<off_t>(kVkvSectorBytes));
#endif
    }
}

void NvmeKvStore::drop_sequences_below(uint32_t limit_exclusive, int64_t keep_seq_id) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    wait_for_active_blk_reads_locked();
    for (auto it = seq_blocks_.begin(); it != seq_blocks_.end();) {
        if (it->first.seq_id < limit_exclusive && static_cast<int64_t>(it->first.seq_id) != keep_seq_id) {
            for (uint64_t pid : it->second) release_phys_locked(pid);
            it = seq_blocks_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = layer_slabs_.begin(); it != layer_slabs_.end();) {
        if (it->first.seq_id < limit_exclusive && static_cast<int64_t>(it->first.seq_id) != keep_seq_id) {
            if (it->second.first < it->second.second) {
                free_slab_ranges_.push_back(it->second);
            }
            it = layer_slabs_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = superboxes_.begin(); it != superboxes_.end();) {
        if (it->first.seq_id < limit_exclusive && static_cast<int64_t>(it->first.seq_id) != keep_seq_id) {
            it = superboxes_.erase(it);
        } else {
            ++it;
        }
    }
    if (seq_blocks_.empty() && allocated_phys_blocks_ == free_phys_count_ && allocated_phys_blocks_ > 0) {
        phys_table_.clear();
        phys_qsa_q8_.clear();
        leaf_box_cache_for_rollup_.clear();
        free_phys_ids_.clear();
        free_phys_by_layer_.clear();
        free_slab_ranges_.clear();
        next_phys_id_ = 0;
        allocated_phys_blocks_ = 0;
        free_phys_count_ = 0;
        disk_guard_verified_blocks_ = 0;
        stats_.total_kv_bytes = is_open_ ? kVkvSectorBytes : 0;
        stats_.total_idx_bytes = is_open_ ? kVkvSectorBytes : 0;
#if defined(_WIN32)
        if (is_open_ && blk_handle_) (void)win_set_file_size(static_cast<HANDLE>(blk_handle_), kVkvSectorBytes);
        if (is_open_ && idx_handle_) (void)win_set_file_size(static_cast<HANDLE>(idx_handle_), kVkvSectorBytes);
#else
        if (is_open_ && blk_fd_ >= 0) (void)::ftruncate(blk_fd_, static_cast<off_t>(kVkvSectorBytes));
        if (is_open_ && idx_fd_ >= 0) (void)::ftruncate(idx_fd_, static_cast<off_t>(kVkvSectorBytes));
#endif
    }
}

void NvmeKvStore::clear_all() {
    std::unique_lock<std::shared_mutex> lock(mu_);
    wait_for_active_blk_reads_locked();
    for (auto& kv : phys_table_) {
        kv.second.alive = false;
        kv.second.refcount = 0;
    }
    phys_table_.clear();
    seq_blocks_.clear();
    phys_qsa_q8_.clear();
    superboxes_.clear();
    leaf_box_cache_for_rollup_.clear();
    free_phys_ids_.clear();
    free_phys_by_layer_.clear();
    layer_slabs_.clear();
    free_slab_ranges_.clear();
    next_phys_id_ = 0;
    allocated_phys_blocks_ = 0;
    free_phys_count_ = 0;
    disk_guard_verified_blocks_ = 0;
    stats_.total_kv_bytes = is_open_ ? kVkvSectorBytes : 0;
    stats_.total_idx_bytes = is_open_ ? kVkvSectorBytes : 0;
#if defined(_WIN32)
    if (is_open_ && blk_handle_) (void)win_set_file_size(static_cast<HANDLE>(blk_handle_), kVkvSectorBytes);
    if (is_open_ && idx_handle_) (void)win_set_file_size(static_cast<HANDLE>(idx_handle_), kVkvSectorBytes);
#else
    if (is_open_ && blk_fd_ >= 0) (void)::ftruncate(blk_fd_, static_cast<off_t>(kVkvSectorBytes));
    if (is_open_ && idx_fd_ >= 0) (void)::ftruncate(idx_fd_, static_cast<off_t>(kVkvSectorBytes));
#endif
}

size_t NvmeKvStore::sequence_block_count(uint32_t seq_id, uint32_t layer) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    auto it = seq_blocks_.find(LayerSeqKey{seq_id, layer});
    return (it == seq_blocks_.end()) ? 0u : it->second.size();
}

std::vector<uint64_t> NvmeKvStore::sequence_physical_blocks(uint32_t seq_id, uint32_t layer) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    auto it = seq_blocks_.find(LayerSeqKey{seq_id, layer});
    return (it == seq_blocks_.end()) ? std::vector<uint64_t>{} : it->second;
}

bool NvmeKvStore::get_block_meta(uint64_t physical_id, VkvBlockMeta& out) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    auto it = phys_table_.find(physical_id);
    if (it == phys_table_.end() || !it->second.alive) return false;
    out.physical_id = it->second.physical_id;
    out.layer = it->second.layer;
    out.start_pos = it->second.start_pos;
    out.n_valid = it->second.n_valid;
    out.token_pos = it->second.token_pos;
    return true;
}

bool NvmeKvStore::decode_payload_to_f32(const uint8_t* rec_buf,
                                        uint32_t layer,
                                        const PhysBlockRecord& meta,
                                        VkvDecodedBlock& out) const {
    out.physical_id = meta.physical_id;
    out.layer = layer;
    out.start_pos = meta.start_pos;
    out.n_valid = meta.n_valid;
    out.token_pos = meta.token_pos;

    const size_t n_rows = static_cast<size_t>(cfg_.n_head_kv) * static_cast<size_t>(cfg_.block_tokens);
    const size_t k_row_b = vkv_quant_row_bytes(cfg_.quant, false, cfg_.head_dim_k);
    const size_t v_row_b = vkv_quant_row_bytes(cfg_.quant, true, cfg_.head_dim_v);
    const uint8_t* k_src = rec_buf + sizeof(VkvBlkRecordHeader);
    const uint8_t* v_src = k_src + k_payload_bytes_;

    out.k_f32.resize(n_rows * cfg_.head_dim_k);
    out.v_f32.resize(n_rows * cfg_.head_dim_v);

    const bool use_had_k = cfg_.hadamard_enabled &&
                           (cfg_.quant == VkvQuantType::Hq4_0 || cfg_.quant == VkvQuantType::AsymQ8K_Q4V) &&
                           is_pow2(cfg_.head_dim_k);
    const bool use_had_v = cfg_.hadamard_enabled &&
                           (cfg_.quant == VkvQuantType::Hq4_0 || cfg_.quant == VkvQuantType::AsymQ8K_Q4V) &&
                           is_pow2(cfg_.head_dim_v);

    for (size_t r = 0; r < n_rows; ++r) {
        float* kd = out.k_f32.data() + r * cfg_.head_dim_k;
        if (cfg_.quant == VkvQuantType::Hq4_0) {
            vkv_dequantize_q4_0(k_src + r * k_row_b, cfg_.head_dim_k, kd);
        } else {
            vkv_dequantize_q8_0(k_src + r * k_row_b, cfg_.head_dim_k, kd);
        }
        if (use_had_k) vkv_walsh_hadamard_inplace(kd, cfg_.head_dim_k);

        float* vd = out.v_f32.data() + r * cfg_.head_dim_v;
        if (cfg_.quant == VkvQuantType::Q8_0) {
            vkv_dequantize_q8_0(v_src + r * v_row_b, cfg_.head_dim_v, vd);
        } else {
            vkv_dequantize_q4_0(v_src + r * v_row_b, cfg_.head_dim_v, vd);
        }
        if (use_had_v) vkv_walsh_hadamard_inplace(vd, cfg_.head_dim_v);
    }
    return true;
}

bool NvmeKvStore::read_blocks_raw(const std::vector<uint64_t>& physical_ids,
                                  std::vector<VkvRawBlock>& out_blocks) {
    out_blocks.clear();
    if (physical_ids.empty()) return true;

    const uint64_t t0 = now_us();

    // Sort & deduplicate physical IDs for run coalescing (bridge gaps <= 4 blocks).
    std::vector<uint64_t> sorted = physical_ids;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    struct Run {
        size_t m_start = 0;
        size_t m_end = 0;
        uint64_t pid_lo = 0;
        uint64_t pid_hi = 0;
    };
    std::vector<PhysBlockRecord> metas;
    std::vector<Run> runs;
    std::vector<std::pair<uint64_t, uint64_t>> off_lens;

    std::shared_lock<std::shared_mutex> lock(mu_);
    if (!is_open_) return false;
    metas.reserve(sorted.size());
    for (uint64_t pid : sorted) {
        auto it = phys_table_.find(pid);
        if (it == phys_table_.end() || !it->second.alive) return false;
        metas.push_back(it->second);
    }

    size_t s0 = 0;
    for (size_t i = 1; i <= metas.size(); ++i) {
        const bool split = (i == metas.size()) || (metas[i].physical_id > metas[i - 1].physical_id + 5u);
        if (split) {
            const uint64_t lo = metas[s0].physical_id;
            const uint64_t hi = metas[i - 1].physical_id + 1u;
            runs.push_back(Run{s0, i, lo, hi});
            off_lens.emplace_back(kVkvSectorBytes + lo * blk_record_bytes_, (hi - lo) * blk_record_bytes_);
            s0 = i;
        }
    }

    // Pin active block reads under io_mu_ (lock order: mu_ < io_mu_) so drop/truncate/clear/close/fork
    // wait until I/O finishes, while allowing concurrent reads and append_block_* on distinct sectors.
    {
        std::lock_guard<std::mutex> io_lk(io_mu_);
        ++active_blk_reads_;
    }
    struct ReadPinGuard {
        std::mutex& io_mu;
        std::condition_variable& cv;
        size_t& active;
        bool released = false;
        void release() {
            if (!released) {
                released = true;
                std::lock_guard<std::mutex> lk(io_mu);
                if (active > 0u) --active;
                if (active == 0u) cv.notify_all();
            }
        }
        ~ReadPinGuard() { release(); }
    } pin{io_mu_, io_cv_, active_blk_reads_};
    const uint64_t rec_bytes = blk_record_bytes_;
    const uint64_t k_bytes = k_payload_bytes_;
    const uint64_t v_bytes = v_payload_bytes_;
    lock.unlock();

    std::vector<VkvAlignedBuffer> bufs;
    if (!read_coalesced_bytes_locked(off_lens, bufs)) {
        return false;
    }

    out_blocks.reserve(metas.size());
    for (size_t r = 0; r < runs.size(); ++r) {
        const auto& run = runs[r];
        for (size_t m = run.m_start; m < run.m_end; ++m) {
            const uint64_t rel = metas[m].physical_id - run.pid_lo;
            const uint8_t* rec = bufs[r].data() + rel * rec_bytes;
            VkvRawBlock rb;
            rb.physical_id = metas[m].physical_id;
            rb.layer = metas[m].layer;
            rb.start_pos = metas[m].start_pos;
            rb.n_valid = metas[m].n_valid;
            rb.token_pos = metas[m].token_pos;
            rb.k_bytes.assign(rec + sizeof(VkvBlkRecordHeader),
                              rec + sizeof(VkvBlkRecordHeader) + k_bytes);
            rb.v_bytes.assign(rec + sizeof(VkvBlkRecordHeader) + k_bytes,
                              rec + sizeof(VkvBlkRecordHeader) + k_bytes + v_bytes);
            out_blocks.push_back(std::move(rb));
        }
    }

    pread_ops_.fetch_add(runs.size(), std::memory_order_relaxed);
    pread_blocks_.fetch_add(metas.size(), std::memory_order_relaxed);
    pread_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
    pin.release();
    return true;
}

bool NvmeKvStore::read_blocks_f32(const std::vector<uint64_t>& physical_ids,
                                  std::vector<VkvDecodedBlock>& out_blocks) {
    out_blocks.clear();
    if (physical_ids.empty()) return true;

    const uint64_t t0 = now_us();

    std::vector<uint64_t> sorted = physical_ids;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    struct Run {
        size_t m_start = 0;
        size_t m_end = 0;
        uint64_t pid_lo = 0;
        uint64_t pid_hi = 0;
    };
    std::vector<PhysBlockRecord> metas;
    std::vector<Run> runs;
    std::vector<std::pair<uint64_t, uint64_t>> off_lens;

    std::shared_lock<std::shared_mutex> lock(mu_);
    if (!is_open_) return false;
    metas.reserve(sorted.size());
    for (uint64_t pid : sorted) {
        auto it = phys_table_.find(pid);
        if (it == phys_table_.end() || !it->second.alive) return false;
        metas.push_back(it->second);
    }

    size_t s0 = 0;
    for (size_t i = 1; i <= metas.size(); ++i) {
        const bool split = (i == metas.size()) || (metas[i].physical_id > metas[i - 1].physical_id + 5u);
        if (split) {
            const uint64_t lo = metas[s0].physical_id;
            const uint64_t hi = metas[i - 1].physical_id + 1u;
            runs.push_back(Run{s0, i, lo, hi});
            off_lens.emplace_back(kVkvSectorBytes + lo * blk_record_bytes_, (hi - lo) * blk_record_bytes_);
            s0 = i;
        }
    }

    {
        std::lock_guard<std::mutex> io_lk(io_mu_);
        ++active_blk_reads_;
    }
    struct ReadPinGuard {
        std::mutex& io_mu;
        std::condition_variable& cv;
        size_t& active;
        bool released = false;
        void release() {
            if (!released) {
                released = true;
                std::lock_guard<std::mutex> lk(io_mu);
                if (active > 0u) --active;
                if (active == 0u) cv.notify_all();
            }
        }
        ~ReadPinGuard() { release(); }
    } pin{io_mu_, io_cv_, active_blk_reads_};
    const uint64_t rec_bytes = blk_record_bytes_;
    lock.unlock();

    std::vector<VkvAlignedBuffer> bufs;
    if (!read_coalesced_bytes_locked(off_lens, bufs)) {
        return false;
    }

    out_blocks.reserve(metas.size());
    for (size_t r = 0; r < runs.size(); ++r) {
        const auto& run = runs[r];
        for (size_t m = run.m_start; m < run.m_end; ++m) {
            const uint64_t rel = metas[m].physical_id - run.pid_lo;
            const uint8_t* rec = bufs[r].data() + rel * rec_bytes;
            VkvDecodedBlock db;
            if (!decode_payload_to_f32(rec, metas[m].layer, metas[m], db)) {
                return false;
            }
            out_blocks.push_back(std::move(db));
        }
    }

    pread_ops_.fetch_add(runs.size(), std::memory_order_relaxed);
    pread_blocks_.fetch_add(metas.size(), std::memory_order_relaxed);
    pread_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
    pin.release();
    return true;
}

bool NvmeKvStore::score_qsa_index(uint32_t seq_id,
                                  uint32_t layer,
                                  const float* q_idx,
                                  uint32_t n_idx_heads,
                                  uint32_t n_tokens,
                                  uint32_t n_complete_blocks,
                                  uint32_t top_k_blocks,
                                  std::vector<uint64_t>& out_phys_ids,
                                  std::vector<float>& out_scores) const {
    out_phys_ids.clear();
    out_scores.clear();
    if (!q_idx || n_idx_heads == 0 || n_tokens == 0 || top_k_blocks == 0 || cfg_.idx_dim == 0) {
        return true;
    }

    std::shared_lock<std::shared_mutex> lock(mu_);
    if (!is_open_ || cfg_.index_kind != VkvIndexKind::QsaPooledKey) return false;
    auto sit = seq_blocks_.find(LayerSeqKey{seq_id, layer});
    if (sit == seq_blocks_.end() || sit->second.empty()) return true;

    const auto& pids = sit->second;
    const size_t n_avail = (n_complete_blocks == 0 || n_complete_blocks > pids.size())
                               ? pids.size()
                               : static_cast<size_t>(n_complete_blocks);
    if (n_avail == 0) return true;

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg_.idx_dim));
    const size_t idx_dim = cfg_.idx_dim;
    const size_t q8_row_b = vkv_q8_0_row_bytes(idx_dim);
    const uint32_t M = n_tokens * n_idx_heads;
    const int ifd =
#if defined(_WIN32)
        1;
#else
        idx_fd_;
#endif

    // Unified CoW-safe physical-ID-indexed Q8_0 cache (zero duplication across seq_cp forks).
    const size_t q8_cache_elems = phys_qsa_q8_.size() / q8_row_b;
    const size_t k = std::min<size_t>(top_k_blocks, n_avail);

    // Fast exact single-token path: max over tokens is identity.
    // On ARM NEON with all pooled keys cached in RAM, dot Q directly against Q8_0
    // bytes (reading each 34-byte sub-block once across all heads, zero heap temp buffers).
    auto raw_desc = [](const std::pair<float, uint64_t>& a, const std::pair<float, uint64_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

#if defined(__ARM_NEON) || defined(__x86_64__) || defined(_M_X64)
    if (n_tokens == 1u && (idx_dim % 32u) == 0u && n_idx_heads <= 8u) {
        bool all_cached = true;
        for (size_t i = 0; i < n_avail; ++i) {
            if (pids[i] >= q8_cache_elems) {
                all_cached = false;
                break;
            }
        }
        if (all_cached) {
            std::vector<std::pair<float, uint64_t>> scored_fast(n_avail);
            const size_t n_sb = idx_dim / 32u;
            auto score_range = [&](size_t lo, size_t hi) {
#if defined(__ARM_NEON)
                for (size_t i = lo; i < hi; ++i) {
                    const uint64_t pid = pids[i];
                    const uint8_t* krec = phys_qsa_q8_.data() + static_cast<size_t>(pid) * q8_row_b;
                    float32x4_t hacc[8];
                    for (uint32_t h = 0; h < n_idx_heads; ++h) hacc[h] = vdupq_n_f32(0.0f);
                    for (size_t sb = 0; sb < n_sb; ++sb) {
                        const uint8_t* sb_ptr = krec + sb * 34u;
                        uint16_t d16 = 0;
                        std::memcpy(&d16, sb_ptr, 2u);
                        const float d = vkv_f16_to_f32(d16);
                        const int8x16_t k0 = vld1q_s8(reinterpret_cast<const int8_t*>(sb_ptr + 2u));
                        const int8x16_t k1 = vld1q_s8(reinterpret_cast<const int8_t*>(sb_ptr + 18u));
                        const int16x8_t k0_lo = vmovl_s8(vget_low_s8(k0));
                        const int16x8_t k0_hi = vmovl_s8(vget_high_s8(k0));
                        const int16x8_t k1_lo = vmovl_s8(vget_low_s8(k1));
                        const int16x8_t k1_hi = vmovl_s8(vget_high_s8(k1));
                        const float32x4_t kf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0_lo)));
                        const float32x4_t kf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0_lo)));
                        const float32x4_t kf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0_hi)));
                        const float32x4_t kf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0_hi)));
                        const float32x4_t kf4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1_lo)));
                        const float32x4_t kf5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1_lo)));
                        const float32x4_t kf6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1_hi)));
                        const float32x4_t kf7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1_hi)));
                        const float32x4_t dv = vdupq_n_f32(d);
                        const size_t q_off = sb * 32u;
                        for (uint32_t h = 0; h < n_idx_heads; ++h) {
                            const float* qv = q_idx + static_cast<size_t>(h) * idx_dim + q_off;
                            float32x4_t s = vmulq_f32(vld1q_f32(qv + 0u), kf0);
                            s = vfmaq_f32(s, vld1q_f32(qv + 4u), kf1);
                            s = vfmaq_f32(s, vld1q_f32(qv + 8u), kf2);
                            s = vfmaq_f32(s, vld1q_f32(qv + 12u), kf3);
                            s = vfmaq_f32(s, vld1q_f32(qv + 16u), kf4);
                            s = vfmaq_f32(s, vld1q_f32(qv + 20u), kf5);
                            s = vfmaq_f32(s, vld1q_f32(qv + 24u), kf6);
                            s = vfmaq_f32(s, vld1q_f32(qv + 28u), kf7);
                            hacc[h] = vfmaq_f32(hacc[h], s, dv);
                        }
                    }
                    float sum_h = 0.0f;
                    for (uint32_t h = 0; h < n_idx_heads; ++h) {
                        const float dot = vaddvq_f32(hacc[h]);
                        if (dot > 0.0f) sum_h += dot;
                    }
                    scored_fast[i] = {sum_h * inv_sqrt_d, pid};
                }
#else
                if (vkv_cpu_has_avx2_fma()) {
                    vkv_score_qsa_single_range_avx2_fma(
                        pids.data(), lo, hi, phys_qsa_q8_.data(), q8_row_b,
                        q_idx, n_idx_heads, idx_dim, inv_sqrt_d, scored_fast.data());
                    return;
                }
                for (size_t i = lo; i < hi; ++i) {
                    const uint64_t pid = pids[i];
                    const uint8_t* krec = phys_qsa_q8_.data() + static_cast<size_t>(pid) * q8_row_b;
                    float hacc[8] = {};
                    for (size_t sb = 0; sb < n_sb; ++sb) {
                        const uint8_t* sb_ptr = krec + sb * 34u;
                        uint16_t d16 = 0;
                        std::memcpy(&d16, sb_ptr, 2u);
                        const float d = vkv_f16_to_f32(d16);
                        const int8_t* qs = reinterpret_cast<const int8_t*>(sb_ptr + 2u);
                        const size_t q_off = sb * 32u;
                        for (uint32_t h = 0; h < n_idx_heads; ++h) {
                            const float* qv = q_idx + static_cast<size_t>(h) * idx_dim + q_off;
                            float s = 0.0f;
                            for (size_t j = 0; j < 32u; ++j) s += qv[j] * static_cast<float>(qs[j]);
                            hacc[h] += s * d;
                        }
                    }
                    float sum_h = 0.0f;
                    for (uint32_t h = 0; h < n_idx_heads; ++h) {
                        if (hacc[h] > 0.0f) sum_h += hacc[h];
                    }
                    scored_fast[i] = {sum_h * inv_sqrt_d, pid};
                }
#endif
            };

            if (n_avail >= 4096u) {
                const size_t total_budget = worker_pool_ ? worker_pool_->max_threads() : vkv_detect_physical_cores();
                VkvBudgetGuard cpu_budget(g_vkv_active_cpu_jobs, total_budget);
                const size_t n_chunks = cpu_budget.granted;
                if (n_chunks > 1u) {
#if defined(__APPLE__)
                    struct ScoreCtx {
                        decltype(score_range)* fn;
                        size_t n_avail;
                        size_t n_chunks;
                    };
                    ScoreCtx sctx{&score_range, n_avail, n_chunks};
                    dispatch_apply_f(n_chunks,
                                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                     &sctx,
                                     [](void* raw, size_t c) {
                                         auto* ctx = static_cast<ScoreCtx*>(raw);
                                         const size_t lo = (c * ctx->n_avail) / ctx->n_chunks;
                                         const size_t hi = ((c + 1u) * ctx->n_avail) / ctx->n_chunks;
                                         (*ctx->fn)(lo, hi);
                                     });
#else
                    if (worker_pool_) {
                        worker_pool_->parallel_for(n_chunks, [&](size_t c) {
                            const size_t lo = (c * n_avail) / n_chunks;
                            const size_t hi = ((c + 1u) * n_avail) / n_chunks;
                            score_range(lo, hi);
                        }, n_chunks);
                    } else {
                        score_range(0u, n_avail);
                    }
#endif
                } else {
                    score_range(0u, n_avail);
                }
            } else {
                score_range(0u, n_avail);
            }

            std::partial_sort(scored_fast.begin(),
                              scored_fast.begin() + static_cast<std::ptrdiff_t>(k),
                              scored_fast.end(), raw_desc);
            out_phys_ids.reserve(k);
            out_scores.reserve(k);
            for (size_t i = 0; i < k; ++i) {
                out_scores.push_back(scored_fast[i].first);
                out_phys_ids.push_back(scored_fast[i].second);
            }
            return true;
        }
    }
#endif

    // Multi-token path uses shift-invariant per-token peak normalization (sc - m_t)
    // so high-magnitude boilerplate queries cannot drown out needle queries.
    const size_t kChunk = (n_tokens == 1u)
                              ? 4096u
                              : std::clamp<size_t>(
                                    (8ULL << 20) / std::max<size_t>(1u, static_cast<size_t>(M) * sizeof(float)),
                                    1024u, 4096u);
    const size_t max_cnt = std::min(kChunk, n_avail);
    const size_t k_tok = std::clamp<size_t>(
        (static_cast<size_t>(top_k_blocks) * 4u) / std::max<size_t>(1u, n_tokens),
        16u, 64u);
    const size_t max_workers = (n_tokens >= 8u && max_cnt >= 256u) ? std::min<size_t>(8u, n_tokens) : 1u;

    std::vector<std::pair<float, uint64_t>> scored;
    std::vector<std::vector<std::pair<float, uint64_t>>> per_tok_top;
    std::vector<std::pair<float, uint64_t>> global_best_raw;
    std::vector<float> worker_chunk_best;
    std::vector<float> chunk_best;
    if (n_tokens == 1u) {
        scored.reserve(n_avail);
    } else {
        per_tok_top.resize(n_tokens);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            per_tok_top[t].reserve(k_tok);
        }
        global_best_raw.reserve(k);
        worker_chunk_best.resize(max_workers * max_cnt);
        chunk_best.resize(max_cnt);
    }

    std::vector<float> k_mat(max_cnt * idx_dim);
    std::vector<float> scores_mat(static_cast<size_t>(M) * max_cnt);
    std::vector<uint8_t> irec(static_cast<size_t>(idx_record_bytes_));
    std::vector<uint8_t> chunk_buf;

    for (size_t base = 0; base < n_avail; base += kChunk) {
        const size_t cnt = std::min(kChunk, n_avail - base);
        bool all_cached = true;
        for (size_t i = 0; i < cnt; ++i) {
            if (pids[base + i] >= q8_cache_elems) { all_cached = false; break; }
        }
        if (all_cached) {
            auto deq_range = [&](size_t i_lo, size_t i_hi) {
                for (size_t i = i_lo; i < i_hi; ++i) {
                    vkv_dequantize_q8_0(phys_qsa_q8_.data() + static_cast<size_t>(pids[base + i]) * q8_row_b,
                                        idx_dim, k_mat.data() + i * idx_dim);
                }
            };
            if (cnt >= 512u) {
                constexpr size_t kDeqChunks = 8u;
#if defined(__APPLE__)
                struct DeqCtx {
                    decltype(deq_range)* fn;
                    size_t cnt;
                };
                DeqCtx dctx{&deq_range, cnt};
                dispatch_apply_f(kDeqChunks,
                                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                 &dctx,
                                 [](void* raw, size_t c) {
                                     auto* ctx = static_cast<DeqCtx*>(raw);
                                     const size_t lo = (c * ctx->cnt) / kDeqChunks;
                                     const size_t hi = ((c + 1u) * ctx->cnt) / kDeqChunks;
                                     (*ctx->fn)(lo, hi);
                                 });
#else
                if (worker_pool_) {
                    worker_pool_->parallel_for(kDeqChunks, [&](size_t c) {
                        const size_t lo = (c * cnt) / kDeqChunks;
                        const size_t hi = ((c + 1u) * cnt) / kDeqChunks;
                        deq_range(lo, hi);
                    });
                } else {
                    deq_range(0u, cnt);
                }
#endif
            } else {
                deq_range(0u, cnt);
            }
        } else {
            uint64_t min_pid = pids[base];
            uint64_t max_pid = pids[base];
            for (size_t i = 1; i < cnt; ++i) {
                min_pid = std::min(min_pid, pids[base + i]);
                max_pid = std::max(max_pid, pids[base + i]);
            }
            const bool dense = (max_pid - min_pid + 1u) <= (cnt * 16u);
            if (dense) {
                const uint64_t span = max_pid - min_pid + 1u;
                chunk_buf.resize(static_cast<size_t>(span * idx_record_bytes_));
                if (!pread_exact_locked(ifd, chunk_buf.data(), chunk_buf.size(),
                                        kVkvSectorBytes + min_pid * idx_record_bytes_)) {
                    return false;
                }
            }
            for (size_t i = 0; i < cnt; ++i) {
                const uint64_t pid = pids[base + i];
                const uint8_t* src = nullptr;
                if (dense) {
                    src = chunk_buf.data() + (pid - min_pid) * idx_record_bytes_;
                } else {
                    if (!pread_exact_locked(ifd, irec.data(), irec.size(),
                                            kVkvSectorBytes + pid * idx_record_bytes_)) {
                        return false;
                    }
                    src = irec.data();
                }
                vkv_dequantize_q8_0(src, idx_dim, k_mat.data() + i * idx_dim);
            }
        }

#if defined(PHOLLAMA_USE_ACCELERATE)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(M), static_cast<int>(cnt), static_cast<int>(idx_dim),
                    1.0f, q_idx, static_cast<int>(idx_dim),
                    k_mat.data(), static_cast<int>(idx_dim),
                    0.0f, scores_mat.data(), static_cast<int>(cnt));
#else
        vkv_sgemm_nt(M, cnt, idx_dim, q_idx, k_mat.data(), scores_mat.data(), worker_pool_.get());
#endif

        if (n_tokens == 1u) {
            for (size_t i = 0; i < cnt; ++i) {
                float sum_h = 0.0f;
                for (uint32_t h = 0; h < n_idx_heads; ++h) {
                    const float dot = scores_mat[static_cast<size_t>(h) * cnt + i];
                    if (dot > 0.0f) sum_h += dot;
                }
                scored.emplace_back(sum_h * inv_sqrt_d, pids[base + i]);
            }
        } else {
            const uint64_t* base_pids = pids.data() + base;
            const size_t n_workers = (n_tokens >= 8u && cnt >= 256u) ? std::min<size_t>(8u, n_tokens) : 1u;
            auto reduce_worker = [&](size_t w) {
                const uint32_t t_lo = static_cast<uint32_t>((w * n_tokens) / n_workers);
                const uint32_t t_hi = static_cast<uint32_t>(((w + 1u) * n_tokens) / n_workers);
                float* lbest = worker_chunk_best.data() + w * max_cnt;
                std::fill(lbest, lbest + static_cast<std::ptrdiff_t>(cnt),
                          -std::numeric_limits<float>::infinity());
                for (uint32_t t = t_lo; t < t_hi; ++t) {
                    const size_t t_base = static_cast<size_t>(t) * n_idx_heads;
                    auto& top_t = per_tok_top[t];
                    float thresh = (top_t.size() == k_tok)
                                       ? top_t[0].first
                                       : -std::numeric_limits<float>::infinity();
#if defined(__ARM_NEON)
                    const float32x4_t vzero = vdupq_n_f32(0.0f);
                    const float32x4_t vscale = vdupq_n_f32(inv_sqrt_d);
                    float32x4_t vthresh = vdupq_n_f32(thresh);
                    size_t i = 0;
                    for (; i + 4u <= cnt; i += 4u) {
                        float32x4_t sum;
                        if (n_idx_heads == 4u) {
                            const float32x4_t d0 = vmaxq_f32(vld1q_f32(scores_mat.data() + (t_base + 0u) * cnt + i), vzero);
                            const float32x4_t d1 = vmaxq_f32(vld1q_f32(scores_mat.data() + (t_base + 1u) * cnt + i), vzero);
                            const float32x4_t d2 = vmaxq_f32(vld1q_f32(scores_mat.data() + (t_base + 2u) * cnt + i), vzero);
                            const float32x4_t d3 = vmaxq_f32(vld1q_f32(scores_mat.data() + (t_base + 3u) * cnt + i), vzero);
                            sum = vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3));
                        } else {
                            sum = vzero;
                            for (uint32_t h = 0; h < n_idx_heads; ++h) {
                                sum = vaddq_f32(
                                    sum, vmaxq_f32(vld1q_f32(scores_mat.data() + (t_base + h) * cnt + i), vzero));
                            }
                        }
                        const float32x4_t scv = vmulq_f32(sum, vscale);
                        vst1q_f32(lbest + i, vmaxq_f32(vld1q_f32(lbest + i), scv));
                        const uint32x4_t hit = vcgeq_f32(scv, vthresh);
                        if (vmaxvq_u32(hit) != 0u) {
                            float tmp[4];
                            vst1q_f32(tmp, scv);
                            for (size_t j = 0; j < 4u; ++j) {
                                if (tmp[j] >= thresh) {
                                    vkv_topk_push(top_t, k_tok, tmp[j], base_pids[i + j]);
                                    if (top_t.size() == k_tok) {
                                        thresh = top_t[0].first;
                                        vthresh = vdupq_n_f32(thresh);
                                    }
                                }
                            }
                        }
                    }
                    for (; i < cnt; ++i) {
                        float sum_h = 0.0f;
                        for (uint32_t h = 0; h < n_idx_heads; ++h) {
                            const float dot = scores_mat[(t_base + h) * cnt + i];
                            if (dot > 0.0f) sum_h += dot;
                        }
                        const float sc = sum_h * inv_sqrt_d;
                        if (sc > lbest[i]) lbest[i] = sc;
                        if (sc >= thresh) {
                            vkv_topk_push(top_t, k_tok, sc, base_pids[i]);
                            if (top_t.size() == k_tok) thresh = top_t[0].first;
                        }
                    }
#elif defined(__x86_64__) || defined(_M_X64)
                    if (vkv_cpu_has_avx2_fma()) {
                        vkv_reduce_qsa_token_avx2(
                            scores_mat.data(), t_base, n_idx_heads, cnt,
                            inv_sqrt_d, base_pids, lbest, top_t, k_tok, thresh);
                    } else {
                        for (size_t i = 0; i < cnt; ++i) {
                            float sum_h = 0.0f;
                            for (uint32_t h = 0; h < n_idx_heads; ++h) {
                                const float dot = scores_mat[(t_base + h) * cnt + i];
                                if (dot > 0.0f) sum_h += dot;
                            }
                            const float sc = sum_h * inv_sqrt_d;
                            if (sc > lbest[i]) lbest[i] = sc;
                            if (sc >= thresh) {
                                vkv_topk_push(top_t, k_tok, sc, base_pids[i]);
                                if (top_t.size() == k_tok) thresh = top_t[0].first;
                            }
                        }
                    }
#else
                    for (size_t i = 0; i < cnt; ++i) {
                        float sum_h = 0.0f;
                        for (uint32_t h = 0; h < n_idx_heads; ++h) {
                            const float dot = scores_mat[(t_base + h) * cnt + i];
                            if (dot > 0.0f) sum_h += dot;
                        }
                        const float sc = sum_h * inv_sqrt_d;
                        if (sc > lbest[i]) lbest[i] = sc;
                        if (sc >= thresh) {
                            vkv_topk_push(top_t, k_tok, sc, base_pids[i]);
                            if (top_t.size() == k_tok) thresh = top_t[0].first;
                        }
                    }
#endif
                }
            };

            if (n_workers > 1u) {
#if defined(__APPLE__)
                struct RedCtx {
                    decltype(reduce_worker)* fn;
                };
                RedCtx rctx{&reduce_worker};
                dispatch_apply_f(n_workers,
                                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                 &rctx,
                                 [](void* raw, size_t w) {
                                     auto* ctx = static_cast<RedCtx*>(raw);
                                     (*ctx->fn)(w);
                                 });
#else
                if (worker_pool_) {
                    worker_pool_->parallel_for(n_workers, reduce_worker);
                } else {
                    for (size_t w = 0; w < n_workers; ++w) reduce_worker(w);
                }
#endif
            } else {
                reduce_worker(0u);
            }

            std::copy_n(worker_chunk_best.data(), cnt, chunk_best.data());
            for (size_t w = 1u; w < n_workers; ++w) {
                const float* lbest = worker_chunk_best.data() + w * max_cnt;
                for (size_t i = 0; i < cnt; ++i) {
                    if (lbest[i] > chunk_best[i]) chunk_best[i] = lbest[i];
                }
            }
            float gthresh = (global_best_raw.size() == k)
                                ? global_best_raw[0].first
                                : -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < cnt; ++i) {
                const float c = chunk_best[i];
                if (c < gthresh) continue;
                vkv_topk_push(global_best_raw, k, c, base_pids[i]);
                if (global_best_raw.size() == k) gthresh = global_best_raw[0].first;
            }
        }
    }

    if (n_tokens == 1u) {
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end(), raw_desc);
        out_phys_ids.reserve(k);
        out_scores.reserve(k);
        for (size_t i = 0; i < k; ++i) {
            out_scores.push_back(scored[i].first);
            out_phys_ids.push_back(scored[i].second);
        }
        return true;
    }

    // Shift-invariant per-token peak normalization: nsc = sc - m_t where m_t = max_b sc(t, b).
    std::unordered_map<uint64_t, std::pair<float, float>> norm_best;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        auto& top_t = per_tok_top[t];
        if (top_t.empty()) continue;
        std::sort(top_t.begin(), top_t.end(), vkv_raw_desc);
        const float m_t = top_t[0].first;
        for (const auto& [raw_sc, pid] : top_t) {
            const float nsc = raw_sc - m_t;
            auto it = norm_best.find(pid);
            if (it == norm_best.end()) {
                norm_best.emplace(pid, std::make_pair(nsc, raw_sc));
            } else {
                if (nsc > it->second.first) it->second.first = nsc;
                if (raw_sc > it->second.second) it->second.second = raw_sc;
            }
        }
    }

    struct MergedScore {
        float norm_sc;
        float raw_sc;
        uint64_t pid;
    };
    std::vector<MergedScore> merged;
    merged.reserve(norm_best.size());
    for (const auto& [pid, sr] : norm_best) {
        merged.push_back(MergedScore{sr.first, sr.second, pid});
    }
    std::sort(merged.begin(), merged.end(), [](const MergedScore& a, const MergedScore& b) {
        if (a.norm_sc != b.norm_sc) return a.norm_sc > b.norm_sc;
        if (a.raw_sc != b.raw_sc) return a.raw_sc > b.raw_sc;
        return a.pid < b.pid;
    });

    out_phys_ids.reserve(k);
    out_scores.reserve(k);
    const size_t n_from_merged = std::min(k, merged.size());
    for (size_t i = 0; i < n_from_merged; ++i) {
        out_phys_ids.push_back(merged[i].pid);
        out_scores.push_back(merged[i].raw_sc);
    }
    if (out_phys_ids.size() < k) {
        std::sort(global_best_raw.begin(), global_best_raw.end(), raw_desc);
        std::unordered_set<uint64_t> chosen(out_phys_ids.begin(), out_phys_ids.end());
        for (const auto& [raw_sc, pid] : global_best_raw) {
            if (out_phys_ids.size() >= k) break;
            if (chosen.insert(pid).second) {
                out_phys_ids.push_back(pid);
                out_scores.push_back(raw_sc);
            }
        }
    }
    return true;
}

bool NvmeKvStore::score_qsa_index_multi_layer(uint32_t seq_id,
                                              const int32_t* layers,
                                              size_t n_layers,
                                              const float* q_idx_all,
                                              uint32_t n_idx_heads,
                                              uint32_t top_k_blocks,
                                              std::vector<std::vector<uint64_t>>& out_phys_ids,
                                              std::vector<std::vector<float>>& out_scores) const {
    out_phys_ids.assign(n_layers, {});
    out_scores.assign(n_layers, {});
    if (n_layers == 0 || !layers || !q_idx_all || n_idx_heads == 0 || top_k_blocks == 0 || cfg_.idx_dim == 0) {
        return true;
    }

    const size_t idx_dim = cfg_.idx_dim;
    const size_t q_per_layer = static_cast<size_t>(n_idx_heads) * idx_dim;
    const size_t q8_row_b = vkv_q8_0_row_bytes(idx_dim);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(idx_dim));

#if defined(__ARM_NEON) || defined(__x86_64__) || defined(_M_X64)
    if ((idx_dim % 32u) == 0u && n_idx_heads <= 8u) {
        bool use_fast = true;
        std::shared_lock<std::shared_mutex> lock(mu_);
        if (!is_open_ || cfg_.index_kind != VkvIndexKind::QsaPooledKey) return false;
        const size_t q8_cache_elems = phys_qsa_q8_.size() / q8_row_b;
        std::vector<const std::vector<uint64_t>*> layer_pids(n_layers, nullptr);
        std::vector<std::vector<std::pair<float, uint64_t>>> layer_scored(n_layers);
        size_t total_blocks = 0;

        for (size_t li = 0; li < n_layers; ++li) {
            if (layers[li] < 0) return false;
            auto sit = seq_blocks_.find(LayerSeqKey{seq_id, static_cast<uint32_t>(layers[li])});
            if (sit == seq_blocks_.end() || sit->second.empty()) continue;
            const auto& pids = sit->second;
            for (uint64_t pid : pids) {
                if (pid >= q8_cache_elems) {
                    use_fast = false;
                    break;
                }
            }
            if (!use_fast) break;
            layer_pids[li] = &pids;
            layer_scored[li].resize(pids.size());
            total_blocks += pids.size();
        }

        if (use_fast) {
            if (total_blocks == 0) return true;
            const size_t n_sb = idx_dim / 32u;
            // Match main's 4096 blocks/layer single-thread threshold so short contexts (e.g. 16K = 3,857 blocks/layer)
            // never incur thread fan-out overhead.
            const bool do_parallel = (total_blocks >= 4096u * n_layers);
            const size_t total_budget = worker_pool_ ? worker_pool_->max_threads() : vkv_detect_physical_cores();
            std::unique_ptr<VkvBudgetGuard> cpu_budget;
            size_t granted_threads = 1u;
            if (do_parallel) {
                cpu_budget = std::make_unique<VkvBudgetGuard>(g_vkv_active_cpu_jobs, total_budget);
                granted_threads = cpu_budget->granted;
            }
            const size_t chunks_per_layer = do_parallel
                ? std::clamp<size_t>((granted_threads * 2u + n_layers - 1u) / n_layers, 1u, 16u)
                : 1u;

            struct LayerTask {
                size_t li = 0;
                size_t lo = 0;
                size_t hi = 0;
                bool do_sort = false;
            };
            std::vector<LayerTask> tasks;
            tasks.reserve(n_layers * chunks_per_layer);
            for (size_t li = 0; li < n_layers; ++li) {
                if (!layer_pids[li]) continue;
                const size_t n_avail = layer_pids[li]->size();
                const size_t nc = (do_parallel && n_avail >= 1024u) ? chunks_per_layer : 1u;
                for (size_t c = 0; c < nc; ++c) {
                    const size_t lo = (c * n_avail) / nc;
                    const size_t hi = ((c + 1u) * n_avail) / nc;
                    if (lo < hi) tasks.push_back({li, lo, hi, nc == 1u});
                }
            }

            auto run_sort = [&](size_t li) {
                if (!layer_pids[li]) return;
                auto& scored_fast = layer_scored[li];
                const size_t k = std::min<size_t>(top_k_blocks, scored_fast.size());
                if (k == 0) return;
                auto raw_desc = [](const std::pair<float, uint64_t>& a, const std::pair<float, uint64_t>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                };
                std::partial_sort(scored_fast.begin(),
                                  scored_fast.begin() + static_cast<std::ptrdiff_t>(k),
                                  scored_fast.end(), raw_desc);
                out_phys_ids[li].reserve(k);
                out_scores[li].reserve(k);
                for (size_t i = 0; i < k; ++i) {
                    out_scores[li].push_back(scored_fast[i].first);
                    out_phys_ids[li].push_back(scored_fast[i].second);
                }
            };

            auto run_task = [&](size_t tidx) {
                const auto& t = tasks[tidx];
                const auto& pids = *layer_pids[t.li];
                const float* q_idx = q_idx_all + t.li * q_per_layer;
                auto& scored_fast = layer_scored[t.li];
#if defined(__ARM_NEON)
                for (size_t i = t.lo; i < t.hi; ++i) {
                    const uint64_t pid = pids[i];
                    const uint8_t* krec = phys_qsa_q8_.data() + static_cast<size_t>(pid) * q8_row_b;
                    float32x4_t hacc[8];
                    for (uint32_t h = 0; h < n_idx_heads; ++h) hacc[h] = vdupq_n_f32(0.0f);
                    for (size_t sb = 0; sb < n_sb; ++sb) {
                        const uint8_t* sb_ptr = krec + sb * 34u;
                        uint16_t d16 = 0;
                        std::memcpy(&d16, sb_ptr, 2u);
                        const float d = vkv_f16_to_f32(d16);
                        const int8x16_t k0 = vld1q_s8(reinterpret_cast<const int8_t*>(sb_ptr + 2u));
                        const int8x16_t k1 = vld1q_s8(reinterpret_cast<const int8_t*>(sb_ptr + 18u));
                        const int16x8_t k0_lo = vmovl_s8(vget_low_s8(k0));
                        const int16x8_t k0_hi = vmovl_s8(vget_high_s8(k0));
                        const int16x8_t k1_lo = vmovl_s8(vget_low_s8(k1));
                        const int16x8_t k1_hi = vmovl_s8(vget_high_s8(k1));
                        const float32x4_t kf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0_lo)));
                        const float32x4_t kf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0_lo)));
                        const float32x4_t kf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0_hi)));
                        const float32x4_t kf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0_hi)));
                        const float32x4_t kf4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1_lo)));
                        const float32x4_t kf5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1_lo)));
                        const float32x4_t kf6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1_hi)));
                        const float32x4_t kf7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1_hi)));
                        const float32x4_t dv = vdupq_n_f32(d);
                        const size_t q_off = sb * 32u;
                        for (uint32_t h = 0; h < n_idx_heads; ++h) {
                            const float* qv = q_idx + static_cast<size_t>(h) * idx_dim + q_off;
                            float32x4_t s = vmulq_f32(vld1q_f32(qv + 0u), kf0);
                            s = vfmaq_f32(s, vld1q_f32(qv + 4u), kf1);
                            s = vfmaq_f32(s, vld1q_f32(qv + 8u), kf2);
                            s = vfmaq_f32(s, vld1q_f32(qv + 12u), kf3);
                            s = vfmaq_f32(s, vld1q_f32(qv + 16u), kf4);
                            s = vfmaq_f32(s, vld1q_f32(qv + 20u), kf5);
                            s = vfmaq_f32(s, vld1q_f32(qv + 24u), kf6);
                            s = vfmaq_f32(s, vld1q_f32(qv + 28u), kf7);
                            hacc[h] = vfmaq_f32(hacc[h], s, dv);
                        }
                    }
                    float sum_h = 0.0f;
                    for (uint32_t h = 0; h < n_idx_heads; ++h) {
                        const float dot = vaddvq_f32(hacc[h]);
                        if (dot > 0.0f) sum_h += dot;
                    }
                    scored_fast[i] = {sum_h * inv_sqrt_d, pid};
                }
#else
                if (vkv_cpu_has_avx2_fma()) {
                    vkv_score_qsa_single_range_avx2_fma(
                        pids.data(), t.lo, t.hi, phys_qsa_q8_.data(), q8_row_b,
                        q_idx, n_idx_heads, idx_dim, inv_sqrt_d, scored_fast.data());
                } else {
                    for (size_t i = t.lo; i < t.hi; ++i) {
                        const uint64_t pid = pids[i];
                        const uint8_t* krec = phys_qsa_q8_.data() + static_cast<size_t>(pid) * q8_row_b;
                        float hacc[8] = {};
                        for (size_t sb = 0; sb < n_sb; ++sb) {
                            const uint8_t* sb_ptr = krec + sb * 34u;
                            uint16_t d16 = 0;
                            std::memcpy(&d16, sb_ptr, 2u);
                            const float d = vkv_f16_to_f32(d16);
                            const int8_t* qs = reinterpret_cast<const int8_t*>(sb_ptr + 2u);
                            const size_t q_off = sb * 32u;
                            for (uint32_t h = 0; h < n_idx_heads; ++h) {
                                const float* qv = q_idx + static_cast<size_t>(h) * idx_dim + q_off;
                                float s = 0.0f;
                                for (size_t j = 0; j < 32u; ++j) s += qv[j] * static_cast<float>(qs[j]);
                                hacc[h] += s * d;
                            }
                        }
                        float sum_h = 0.0f;
                        for (uint32_t h = 0; h < n_idx_heads; ++h) {
                            if (hacc[h] > 0.0f) sum_h += hacc[h];
                        }
                        scored_fast[i] = {sum_h * inv_sqrt_d, pid};
                    }
                }
#endif
                if (t.do_sort) {
                    run_sort(t.li);
                }
            };

            const bool need_sort_pass = [&]() {
                for (const auto& t : tasks) {
                    if (!t.do_sort) return true;
                }
                return false;
            }();

            if (do_parallel && tasks.size() > 1u && cpu_budget) {
                const size_t n_conc = std::min(tasks.size(), cpu_budget->granted);
                if (n_conc > 1u) {
#if defined(__APPLE__)
                    struct SliceCtx {
                        decltype(run_task)* fn;
                        size_t n_tasks;
                        size_t n_slices;
                    };
                    SliceCtx tctx{&run_task, tasks.size(), n_conc};
                    dispatch_apply_f(n_conc,
                                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                     &tctx,
                                     [](void* raw, size_t s) {
                                         auto* ctx = static_cast<SliceCtx*>(raw);
                                         for (size_t i = s; i < ctx->n_tasks; i += ctx->n_slices) {
                                             (*ctx->fn)(i);
                                         }
                                     });
                    if (need_sort_pass) {
                        const size_t s_conc = std::min(n_layers, cpu_budget->granted);
                        struct SortCtx {
                            decltype(run_sort)* fn;
                            size_t n_layers;
                            size_t n_slices;
                        };
                        SortCtx sctx{&run_sort, n_layers, s_conc};
                        dispatch_apply_f(s_conc,
                                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                         &sctx,
                                         [](void* raw, size_t s) {
                                             auto* ctx = static_cast<SortCtx*>(raw);
                                             for (size_t li = s; li < ctx->n_layers; li += ctx->n_slices) {
                                                 (*ctx->fn)(li);
                                             }
                                         });
                    }
#else
                    if (worker_pool_) {
                        worker_pool_->parallel_for(tasks.size(), run_task, n_conc);
                        if (need_sort_pass) {
                            worker_pool_->parallel_for(n_layers, run_sort, n_conc);
                        }
                    } else {
                        for (size_t i = 0; i < tasks.size(); ++i) run_task(i);
                        if (need_sort_pass) {
                            for (size_t li = 0; li < n_layers; ++li) run_sort(li);
                        }
                    }
#endif
                } else {
                    for (size_t i = 0; i < tasks.size(); ++i) run_task(i);
                    if (need_sort_pass) {
                        for (size_t li = 0; li < n_layers; ++li) run_sort(li);
                    }
                }
            } else {
                for (size_t i = 0; i < tasks.size(); ++i) run_task(i);
                if (need_sort_pass) {
                    for (size_t li = 0; li < n_layers; ++li) run_sort(li);
                }
            }
            return true;
        }
    }
#endif

    // Fallback: per-layer score_qsa_index
    for (size_t li = 0; li < n_layers; ++li) {
        if (layers[li] < 0) return false;
        if (!score_qsa_index(seq_id, static_cast<uint32_t>(layers[li]),
                             q_idx_all + li * q_per_layer, n_idx_heads, 1u, 0u,
                             top_k_blocks, out_phys_ids[li], out_scores[li])) {
            return false;
        }
    }
    return true;
}

bool NvmeKvStore::read_qsa_pooled_keys(const std::vector<uint64_t>& physical_ids,
                                       std::vector<float>& out_flat_f32) const {
    out_flat_f32.clear();
    if (physical_ids.empty()) return true;
    std::shared_lock<std::shared_mutex> lock(mu_);
    if (!is_open_ || cfg_.index_kind != VkvIndexKind::QsaPooledKey || cfg_.idx_dim == 0) return false;
    out_flat_f32.resize(physical_ids.size() * cfg_.idx_dim, 0.0f);
    const size_t q8_row_b = vkv_q8_0_row_bytes(cfg_.idx_dim);
    const size_t q8_cache_elems = phys_qsa_q8_.size() / q8_row_b;
    std::vector<uint8_t> irec(static_cast<size_t>(idx_record_bytes_));
    const int ifd =
#if defined(_WIN32)
        1;
#else
        idx_fd_;
#endif
    for (size_t i = 0; i < physical_ids.size(); ++i) {
        const uint64_t pid = physical_ids[i];
        auto it = phys_table_.find(pid);
        if (it == phys_table_.end() || !it->second.alive) return false;
        if (pid < q8_cache_elems) {
            vkv_dequantize_q8_0(phys_qsa_q8_.data() + static_cast<size_t>(pid) * q8_row_b,
                                cfg_.idx_dim, out_flat_f32.data() + i * cfg_.idx_dim);
        } else {
            if (!pread_exact_locked(ifd, irec.data(), irec.size(), it->second.idx_offset)) return false;
            vkv_dequantize_q8_0(irec.data(), cfg_.idx_dim, out_flat_f32.data() + i * cfg_.idx_dim);
        }
    }
    return true;
}

void NvmeKvStore::rebuild_superboxes_locked(uint32_t seq_id, uint32_t layer) {
    auto sit = seq_blocks_.find(LayerSeqKey{seq_id, layer});
    if (sit == seq_blocks_.end()) return;
    const auto& pids = sit->second;
    const size_t fan = cfg_.superbox_fanout;

    for (uint32_t g = 0; g < cfg_.n_head_kv; ++g) {
        std::vector<SuperBoxEntry> sbs;
        for (size_t base = 0; base < pids.size(); base += fan) {
            const size_t end = std::min(base + fan, pids.size());
            std::vector<VkvMinMaxBox> leaves;
            std::vector<uint64_t> lpids;
            leaves.reserve(end - base);
            lpids.reserve(end - base);
            for (size_t i = base; i < end; ++i) {
                const uint64_t pid = pids[i];
                auto bit = leaf_box_cache_for_rollup_.find(pid);
                if (bit == leaf_box_cache_for_rollup_.end() || g >= bit->second.size()) continue;
                leaves.push_back(bit->second[g]);
                lpids.push_back(pid);
            }
            if (leaves.empty()) continue;
            SuperBoxEntry sb;
            sb.layer = layer;
            sb.kv_group = g;
            sb.leaf_phys_ids = std::move(lpids);
            sb.box = VkvMinMaxBox::merge(leaves.data(), leaves.size(), cfg_.head_dim_k);
            sbs.push_back(std::move(sb));
        }
        superboxes_[BoxGroupKey{seq_id, layer, g}] = std::move(sbs);
    }
}

bool NvmeKvStore::query_hierarchical_box(uint32_t seq_id,
                                         uint32_t layer,
                                         uint32_t kv_group,
                                         const float* q_vecs,
                                         uint32_t n_q,
                                         uint32_t top_superboxes,
                                         uint32_t top_leaf_boxes,
                                         std::vector<uint64_t>& out_phys_ids) {
    out_phys_ids.clear();
    if (!q_vecs || n_q == 0 || top_leaf_boxes == 0) return true;

    std::shared_lock<std::shared_mutex> lock(mu_);
    if (!is_open_ || cfg_.index_kind != VkvIndexKind::HierarchicalBox) return false;
    auto it = superboxes_.find(BoxGroupKey{seq_id, layer, kv_group});
    if (it == superboxes_.end() || it->second.empty()) return true;

    const auto& sbs = it->second;
    const size_t n_sb = sbs.size();
    stats_.l1_boxes_scanned += n_sb;

    // Stage 1: Scan in-RAM Level-1 superboxes (256-tok coarse envelopes).
    // Normalize per query peak so every query head gets fair representation.
    std::vector<float> best_sb_ub(n_sb, -std::numeric_limits<float>::infinity());
    std::vector<float> q_row_ub(n_sb);
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        const float* q = q_vecs + static_cast<size_t>(qi) * cfg_.head_dim_k;
        float q_max = -std::numeric_limits<float>::infinity();
        for (size_t s = 0; s < n_sb; ++s) {
            const float ub = sbs[s].box.upper_bound(q, cfg_.head_dim_k);
            q_row_ub[s] = ub;
            if (ub > q_max) q_max = ub;
        }
        for (size_t s = 0; s < n_sb; ++s) {
            const float norm_ub = q_row_ub[s] - q_max;
            if (norm_ub > best_sb_ub[s]) best_sb_ub[s] = norm_ub;
        }
    }

    std::vector<size_t> sb_order(n_sb);
    std::iota(sb_order.begin(), sb_order.end(), 0u);
    const size_t k_sb = (top_superboxes == 0) ? n_sb : std::min<size_t>(top_superboxes, n_sb);
    std::partial_sort(sb_order.begin(), sb_order.begin() + static_cast<std::ptrdiff_t>(k_sb), sb_order.end(),
                      [&](size_t a, size_t b) { return best_sb_ub[a] > best_sb_ub[b]; });

    // Collect candidate leaf physical IDs from surviving superboxes.
    std::vector<uint64_t> cand_leaves;
    size_t total_leaves = 0;
    for (size_t s = 0; s < n_sb; ++s) total_leaves += sbs[s].leaf_phys_ids.size();
    for (size_t i = 0; i < k_sb; ++i) {
        const auto& lvec = sbs[sb_order[i]].leaf_phys_ids;
        cand_leaves.insert(cand_leaves.end(), lvec.begin(), lvec.end());
    }
    stats_.l2_boxes_scanned += cand_leaves.size();
    if (total_leaves > cand_leaves.size()) {
        stats_.l2_boxes_pruned += (total_leaves - cand_leaves.size());
    }
    if (cand_leaves.empty()) return true;

    // Stage 2: Read exact Level-2 leaf boxes from .kvidx and score upper bounds.
    const uint64_t per_group = 4ULL + 2ULL * static_cast<uint64_t>(cfg_.head_dim_k);
    std::vector<uint8_t> irec(static_cast<size_t>(idx_record_bytes_));
    const int ifd =
#if defined(_WIN32)
        1;
#else
        idx_fd_;
#endif

    std::vector<VkvMinMaxBox> leaf_boxes(cand_leaves.size());
    for (size_t i = 0; i < cand_leaves.size(); ++i) {
        const uint64_t pid = cand_leaves[i];
        if (!pread_exact_locked(ifd, irec.data(), irec.size(),
                                kVkvSectorBytes + pid * idx_record_bytes_)) {
            return false;
        }
        const uint8_t* src = irec.data() + static_cast<size_t>(kv_group) * per_group;
        VkvMinMaxBox b;
        std::memcpy(&b.scale_f16, src, 2u);
        b.bmin.resize(cfg_.head_dim_k);
        b.bmax.resize(cfg_.head_dim_k);
        std::memcpy(b.bmin.data(), src + 4u, cfg_.head_dim_k);
        std::memcpy(b.bmax.data(), src + 4u + cfg_.head_dim_k, cfg_.head_dim_k);
        leaf_boxes[i] = std::move(b);
    }

    std::vector<float> best_leaf_ub(cand_leaves.size(), -std::numeric_limits<float>::infinity());
    std::vector<float> l_row_ub(cand_leaves.size());
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        const float* q = q_vecs + static_cast<size_t>(qi) * cfg_.head_dim_k;
        float q_max = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < cand_leaves.size(); ++i) {
            const float ub = leaf_boxes[i].upper_bound(q, cfg_.head_dim_k);
            l_row_ub[i] = ub;
            if (ub > q_max) q_max = ub;
        }
        for (size_t i = 0; i < cand_leaves.size(); ++i) {
            const float norm_ub = l_row_ub[i] - q_max;
            if (norm_ub > best_leaf_ub[i]) best_leaf_ub[i] = norm_ub;
        }
    }

    std::vector<size_t> order(cand_leaves.size());
    std::iota(order.begin(), order.end(), 0u);
    const size_t k_leaf = std::min<size_t>(top_leaf_boxes, cand_leaves.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_leaf), order.end(),
                      [&](size_t a, size_t b) { return best_leaf_ub[a] > best_leaf_ub[b]; });
    out_phys_ids.reserve(k_leaf);
    for (size_t i = 0; i < k_leaf; ++i) {
        out_phys_ids.push_back(cand_leaves[order[i]]);
    }
    return true;
}

void NvmeKvStore::record_refresh_result(bool is_hit) {
    if (is_hit) refresh_hits_.fetch_add(1u, std::memory_order_relaxed);
    else refresh_misses_.fetch_add(1u, std::memory_order_relaxed);
}

bool NvmeKvStore::persist_manifest(std::string* err_out) const {
    // Caller must hold mu_ when called internally; safe atomic .tmp -> rename write.
    VkvManifestHeader hdr{};
    std::memcpy(hdr.magic, kVkvManifestMagic, 8u);
    hdr.version = kVkvFormatVersion;
    hdr.quant = static_cast<uint32_t>(cfg_.quant);
    hdr.index_kind = static_cast<uint32_t>(cfg_.index_kind);
    hdr.hadamard = cfg_.hadamard_enabled ? 1u : 0u;
    hdr.model_fingerprint = cfg_.model_fingerprint;
    hdr.n_layers = cfg_.n_layers;
    hdr.n_head_kv = cfg_.n_head_kv;
    hdr.head_dim_k = cfg_.head_dim_k;
    hdr.head_dim_v = cfg_.head_dim_v;
    hdr.block_tokens = cfg_.block_tokens;
    hdr.idx_dim = cfg_.idx_dim;
    hdr.superbox_fanout = cfg_.superbox_fanout;
    std::vector<uint64_t> all_free;
    all_free.reserve(free_phys_ids_.size() + static_cast<size_t>(free_phys_count_));
    all_free.insert(all_free.end(), free_phys_ids_.begin(), free_phys_ids_.end());
    for (const auto& [l, vec] : free_phys_by_layer_) {
        (void)l;
        all_free.insert(all_free.end(), vec.begin(), vec.end());
    }

    hdr.next_phys_id = next_phys_id_;
    hdr.phys_count = phys_table_.size();
    hdr.free_count = all_free.size();
    hdr.seq_map_count = seq_blocks_.size();

    std::vector<uint8_t> body;
    body.reserve(1024);
    for (const auto& kv : phys_table_) {
        const auto& p = kv.second;
        append_pod(body, p.physical_id);
        append_pod(body, p.refcount);
        append_pod(body, p.layer);
        append_pod(body, p.start_pos);
        append_pod(body, p.n_valid);
        append_pod(body, p.blk_offset);
        append_pod(body, p.idx_offset);
        const uint8_t alive = p.alive ? 1u : 0u;
        append_pod(body, alive);
        const uint32_t npos = static_cast<uint32_t>(p.token_pos.size());
        append_pod(body, npos);
        for (int32_t tp : p.token_pos) append_pod(body, tp);
    }
    for (uint64_t fpid : all_free) append_pod(body, fpid);
    for (const auto& kv : seq_blocks_) {
        append_pod(body, kv.first.seq_id);
        append_pod(body, kv.first.layer);
        const uint32_t cnt = static_cast<uint32_t>(kv.second.size());
        append_pod(body, cnt);
        for (uint64_t pid : kv.second) append_pod(body, pid);
    }

    hdr.checksum = fnv1a64(body.data(), body.size());
    const std::filesystem::path man_p = path_from_utf8(man_path_);
    const std::filesystem::path tmp_p = path_from_utf8(man_path_ + ".tmp");
    {
        std::ofstream ofs(tmp_p, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err_out) *err_out = "NvmeKvStore: failed to create manifest temp file";
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
        if (!body.empty()) {
            ofs.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
        }
        ofs.flush();
        if (!ofs) {
            if (err_out) *err_out = "NvmeKvStore: failed to write manifest temp file";
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp_p, man_p, ec);
    if (ec) {
        std::filesystem::remove(tmp_p, ec);
        if (err_out) *err_out = "NvmeKvStore: manifest atomic rename failed: " + ec.message();
        return false;
    }
    return true;
}

bool NvmeKvStore::load_manifest(std::string* err_out) {
    std::ifstream ifs(path_from_utf8(man_path_), std::ios::binary);
    if (!ifs) {
        if (err_out) *err_out = "NvmeKvStore: manifest missing";
        return false;
    }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (raw.size() < sizeof(VkvManifestHeader)) {
        if (err_out) *err_out = "NvmeKvStore: manifest truncated";
        return false;
    }
    VkvManifestHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kVkvManifestMagic, 8u) != 0 || hdr.version != kVkvFormatVersion) {
        if (err_out) *err_out = "NvmeKvStore: manifest magic/version mismatch";
        return false;
    }
    // Invariant I4: strict format/model/hadamard compatibility check.
    if (hdr.model_fingerprint != cfg_.model_fingerprint ||
        hdr.quant != static_cast<uint32_t>(cfg_.quant) ||
        hdr.index_kind != static_cast<uint32_t>(cfg_.index_kind) ||
        hdr.hadamard != (cfg_.hadamard_enabled ? 1u : 0u) ||
        hdr.n_head_kv != cfg_.n_head_kv ||
        hdr.head_dim_k != cfg_.head_dim_k ||
        hdr.head_dim_v != cfg_.head_dim_v ||
        hdr.block_tokens != cfg_.block_tokens) {
        if (err_out) *err_out = "NvmeKvStore: manifest configuration mismatch";
        return false;
    }

    const uint8_t* body = raw.data() + sizeof(hdr);
    const size_t body_sz = raw.size() - sizeof(hdr);
    if (fnv1a64(body, body_sz) != hdr.checksum) {
        if (err_out) *err_out = "NvmeKvStore: manifest checksum mismatch";
        return false;
    }

    size_t off = 0;
    std::unordered_map<uint64_t, PhysBlockRecord> pt;
    for (uint64_t i = 0; i < hdr.phys_count; ++i) {
        PhysBlockRecord p;
        uint8_t alive = 0;
        uint32_t npos = 0;
        if (!read_pod(body, body_sz, off, p.physical_id) ||
            !read_pod(body, body_sz, off, p.refcount) ||
            !read_pod(body, body_sz, off, p.layer) ||
            !read_pod(body, body_sz, off, p.start_pos) ||
            !read_pod(body, body_sz, off, p.n_valid) ||
            !read_pod(body, body_sz, off, p.blk_offset) ||
            !read_pod(body, body_sz, off, p.idx_offset) ||
            !read_pod(body, body_sz, off, alive) ||
            !read_pod(body, body_sz, off, npos)) {
            if (err_out) *err_out = "NvmeKvStore: corrupt phys table";
            return false;
        }
        p.alive = (alive != 0);
        p.token_pos.resize(npos);
        for (uint32_t t = 0; t < npos; ++t) {
            if (!read_pod(body, body_sz, off, p.token_pos[t])) return false;
        }
        pt[p.physical_id] = std::move(p);
    }

    std::vector<uint64_t> free_ids(static_cast<size_t>(hdr.free_count));
    for (uint64_t i = 0; i < hdr.free_count; ++i) {
        if (!read_pod(body, body_sz, off, free_ids[static_cast<size_t>(i)])) return false;
    }

    std::unordered_map<LayerSeqKey, std::vector<uint64_t>, LayerSeqKeyHash> sm;
    for (uint64_t i = 0; i < hdr.seq_map_count; ++i) {
        uint32_t seq_id = 0, layer = 0, cnt = 0;
        if (!read_pod(body, body_sz, off, seq_id) ||
            !read_pod(body, body_sz, off, layer) ||
            !read_pod(body, body_sz, off, cnt)) {
            return false;
        }
        std::vector<uint64_t> vec(cnt);
        for (uint32_t j = 0; j < cnt; ++j) {
            if (!read_pod(body, body_sz, off, vec[j])) return false;
        }
        sm[LayerSeqKey{seq_id, layer}] = std::move(vec);
    }

    next_phys_id_ = hdr.next_phys_id;
    phys_table_ = std::move(pt);
    free_phys_ids_ = std::move(free_ids);
    free_phys_by_layer_.clear();
    layer_slabs_.clear();
    free_slab_ranges_.clear();
    allocated_phys_blocks_ = phys_table_.size();
    free_phys_count_ = free_phys_ids_.size();
    seq_blocks_ = std::move(sm);
    phys_qsa_q8_.clear();
    superboxes_.clear();
    leaf_box_cache_for_rollup_.clear();

    // Repopulate physical-ID-indexed Q8_0 cache for QSA pooled-key sequences.
    if (cfg_.index_kind == VkvIndexKind::QsaPooledKey && cfg_.idx_dim > 0 && next_phys_id_ > 0) {
        const size_t q8_row_b = vkv_q8_0_row_bytes(cfg_.idx_dim);
        phys_qsa_q8_.assign(static_cast<size_t>(next_phys_id_) * q8_row_b, 0);
        std::vector<uint8_t> irec(static_cast<size_t>(idx_record_bytes_));
        const int ifd =
#if defined(_WIN32)
            1;
#else
            idx_fd_;
#endif
        for (const auto& kv : phys_table_) {
            if (!kv.second.alive || kv.first >= next_phys_id_) continue;
            if (!pread_exact_locked(ifd, irec.data(), irec.size(), kv.second.idx_offset)) continue;
            std::memcpy(phys_qsa_q8_.data() + static_cast<size_t>(kv.first) * q8_row_b, irec.data(), q8_row_b);
        }
    }

    // Reload leaf boxes from .kvidx and rebuild L1 superboxes if in HierarchicalBox mode.
    if (cfg_.index_kind == VkvIndexKind::HierarchicalBox) {
        const uint64_t per_group = 4ULL + 2ULL * static_cast<uint64_t>(cfg_.head_dim_k);
        std::vector<uint8_t> irec(static_cast<size_t>(idx_record_bytes_));
        const int ifd =
#if defined(_WIN32)
            1;
#else
            idx_fd_;
#endif
        for (const auto& kv : phys_table_) {
            if (!kv.second.alive) continue;
            if (!pread_exact_locked(ifd, irec.data(), irec.size(), kv.second.idx_offset)) continue;
            std::vector<VkvMinMaxBox> boxes;
            boxes.reserve(cfg_.n_head_kv);
            for (uint32_t g = 0; g < cfg_.n_head_kv; ++g) {
                const uint8_t* src = irec.data() + static_cast<size_t>(g) * per_group;
                VkvMinMaxBox b;
                std::memcpy(&b.scale_f16, src, 2u);
                b.bmin.resize(cfg_.head_dim_k);
                b.bmax.resize(cfg_.head_dim_k);
                std::memcpy(b.bmin.data(), src + 4u, cfg_.head_dim_k);
                std::memcpy(b.bmax.data(), src + 4u + cfg_.head_dim_k, cfg_.head_dim_k);
                boxes.push_back(std::move(b));
            }
            leaf_box_cache_for_rollup_[kv.first] = std::move(boxes);
        }
        for (const auto& kv : seq_blocks_) {
            rebuild_superboxes_locked(kv.first.seq_id, kv.first.layer);
        }
    }

    stats_.total_kv_bytes = kVkvSectorBytes + next_phys_id_ * blk_record_bytes_;
    stats_.total_idx_bytes = kVkvSectorBytes + next_phys_id_ * idx_record_bytes_;
    return true;
}

// ---------------------------------------------------------------------------
// VkvPrefetchWorker (asynchronous NVMe-VKV decode prefetch)
// ---------------------------------------------------------------------------

namespace {

size_t vkv_gpu_kv_row_bytes(VkvGpuKvFormat fmt, size_t elems) {
    switch (fmt) {
        case VkvGpuKvFormat::F32:  return elems * sizeof(float);
        case VkvGpuKvFormat::F16:  return elems * sizeof(uint16_t);
        case VkvGpuKvFormat::Q8_0: return vkv_q8_0_row_bytes(elems);
        case VkvGpuKvFormat::Q4_0: return vkv_q4_0_row_bytes(elems);
    }
    return 0u;
}

void vkv_pack_f32_to_gpu_kv(const float* src, VkvGpuKvFormat fmt, size_t n, uint8_t* dst) {
    switch (fmt) {
        case VkvGpuKvFormat::F32:
            std::memcpy(dst, src, n * sizeof(float));
            break;
        case VkvGpuKvFormat::F16: {
            auto* h = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < n; ++i) {
                h[i] = vkv_f32_to_f16(src[i]);
            }
            break;
        }
        case VkvGpuKvFormat::Q8_0:
            vkv_quantize_q8_0(src, n, dst);
            break;
        case VkvGpuKvFormat::Q4_0:
            vkv_quantize_q4_0(src, n, dst);
            break;
    }
}

bool vkv_env_profile_enabled() {
    const char* ev = std::getenv("PHOLLAMA_VKV_PROFILE");
    if (!ev || *ev == '\0') return false;
    return std::strcmp(ev, "0") != 0 && std::strcmp(ev, "false") != 0 && std::strcmp(ev, "off") != 0;
}

} // namespace

VkvPrefetchWorker::VkvPrefetchWorker(NvmeKvStore* store, SnapshotFn snapshot_fn, size_t max_workers)
    : store_(store),
      snapshot_fn_(std::move(snapshot_fn)),
      max_workers_(std::clamp<size_t>(max_workers, 1u, 16u)),
      profile_log_(vkv_env_profile_enabled()) {}

VkvPrefetchWorker::~VkvPrefetchWorker() {
    shutdown();
}

void VkvPrefetchWorker::ensure_workers_locked(size_t desired) {
    const size_t target = std::clamp<size_t>(desired, 1u, max_workers_);
    while (workers_.size() < target) {
        workers_.emplace_back(&VkvPrefetchWorker::worker_loop, this);
    }
}

void VkvPrefetchWorker::recycle_buffer_locked(std::vector<uint8_t>&& buf) {
    if (buf.capacity() == 0u) return;
    buf.clear();
    const size_t cap_limit = max_workers_ + 1u;
    if (recycle_kv_bufs_.size() < cap_limit) {
        recycle_kv_bufs_.push_back(std::move(buf));
    } else {
        auto it = std::min_element(
            recycle_kv_bufs_.begin(), recycle_kv_bufs_.end(),
            [](const auto& a, const auto& b) { return a.capacity() < b.capacity(); });
        if (it != recycle_kv_bufs_.end() && buf.capacity() > it->capacity()) {
            *it = std::move(buf);
        }
    }
}

bool VkvPrefetchWorker::submit(VkvPrefetchJob&& job) {
    if (!store_ || !snapshot_fn_ || job.layers.empty() || job.max_ws_blocks == 0u || job.demand_blocks == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) {
        return false;
    }
    const uint32_t sid = job.seq_id;
    SeqSlot& slot = slots_[sid];
    if (slot.state == VkvPrefetchState::Prefetching || slot.queued || slot.running) {
        return false;
    }
    size_t active_count = 0;
    for (const auto& [k, s] : slots_) {
        (void)k;
        if (s.queued || s.running) ++active_count;
    }
    ensure_workers_locked(active_count + 1u);

    job.epoch = slot.epoch;
    slot.staged = VkvPrefetchStagedBatch{};
    slot.pending_job = std::move(job);
    slot.cancel_token = std::make_shared<std::atomic<bool>>(false);
    slot.state = VkvPrefetchState::Prefetching;
    slot.queued = true;
    last_state_ = VkvPrefetchState::Prefetching;
    ready_queue_.push_back(sid);
    ++stats_.submitted;
    cv_work_.notify_one();
    return true;
}

bool VkvPrefetchWorker::wait_and_take_staged(uint32_t expected_seq_id, VkvPrefetchStagedBatch& out) {
    out = VkvPrefetchStagedBatch{};
    std::unique_lock<std::mutex> lk(mu_);
    auto it = slots_.find(expected_seq_id);
    if (it == slots_.end()) {
        // Backwards compatibility for single-worker callers/tests that wait with a mismatched seq_id.
        if (max_workers_ == 1u) {
            for (auto& [sid, sl] : slots_) {
                (void)sid;
                if (sl.state == VkvPrefetchState::Prefetching || sl.state == VkvPrefetchState::Staged) {
                    const uint32_t other_sid = sid;
                    if (sl.state == VkvPrefetchState::Prefetching) {
                        const uint64_t t_wait0 = now_us();
                        cv_done_.wait(lk, [&]() {
                            auto oit = slots_.find(other_sid);
                            return oit == slots_.end() || (!oit->second.queued && !oit->second.running);
                        });
                        stats_.total_wait_us += (now_us() - t_wait0);
                    }
                    auto oit = slots_.find(other_sid);
                    if (oit != slots_.end() && oit->second.state == VkvPrefetchState::Staged) {
                        ++stats_.stale_discarded;
                        recycle_buffer_locked(std::move(oit->second.staged.flat_kv_buf));
                        oit->second.staged = VkvPrefetchStagedBatch{};
                        oit->second.state = VkvPrefetchState::Cancelled;
                        last_state_ = VkvPrefetchState::Cancelled;
                    }
                    break;
                }
            }
        }
        return false;
    }

    if (it->second.queued || it->second.running) {
        const uint64_t t_wait0 = now_us();
        cv_done_.wait(lk, [&]() {
            auto wit = slots_.find(expected_seq_id);
            return wit == slots_.end() || (!wit->second.queued && !wit->second.running);
        });
        stats_.total_wait_us += (now_us() - t_wait0);
        it = slots_.find(expected_seq_id);
        if (it == slots_.end()) return false;
    }

    SeqSlot& slot = it->second;
    if (slot.state == VkvPrefetchState::Staged &&
        slot.staged.valid &&
        slot.staged.ok &&
        slot.staged.epoch == slot.epoch &&
        slot.staged.seq_id == expected_seq_id) {
        out = std::move(slot.staged);
        slot.staged = VkvPrefetchStagedBatch{};
        slot.state = VkvPrefetchState::Committed;
        last_state_ = VkvPrefetchState::Committed;
        ++stats_.committed;
        return true;
    }
    if (slot.state == VkvPrefetchState::Staged) {
        ++stats_.stale_discarded;
        recycle_buffer_locked(std::move(slot.staged.flat_kv_buf));
        slot.staged = VkvPrefetchStagedBatch{};
        slot.state = VkvPrefetchState::Cancelled;
        last_state_ = VkvPrefetchState::Cancelled;
    } else if (slot.staged.valid) {
        recycle_buffer_locked(std::move(slot.staged.flat_kv_buf));
        slot.staged = VkvPrefetchStagedBatch{};
    }
    return false;
}

void VkvPrefetchWorker::recycle_buffer(std::vector<uint8_t>&& buf) {
    if (buf.capacity() == 0u) return;
    std::lock_guard<std::mutex> lk(mu_);
    recycle_buffer_locked(std::move(buf));
}

void VkvPrefetchWorker::cancel_sequence(uint32_t seq_id, bool bump_epoch) {
    std::unique_lock<std::mutex> lk(mu_);
    if (bump_epoch) {
        ++global_epoch_;
    }
    auto it = slots_.find(seq_id);
    if (it == slots_.end()) {
        if (bump_epoch) {
            slots_[seq_id].epoch = global_epoch_;
        }
        return;
    }
    SeqSlot& slot = it->second;
    if (bump_epoch) {
        ++slot.epoch;
    }
    if (slot.cancel_token) {
        slot.cancel_token->store(true, std::memory_order_release);
    }
    if (slot.queued) {
        ready_queue_.erase(
            std::remove(ready_queue_.begin(), ready_queue_.end(), seq_id),
            ready_queue_.end());
        slot.queued = false;
        slot.pending_job = VkvPrefetchJob{};
        slot.staged = VkvPrefetchStagedBatch{};
        slot.state = VkvPrefetchState::Cancelled;
        last_state_ = VkvPrefetchState::Cancelled;
        ++stats_.cancelled;
    }
    if (slot.running) {
        cv_done_.wait(lk, [&]() {
            auto wit = slots_.find(seq_id);
            return wit == slots_.end() || !wit->second.running;
        });
        it = slots_.find(seq_id);
        if (it == slots_.end()) return;
    }
    SeqSlot& after = it->second;
    if (after.staged.valid) {
        ++stats_.stale_discarded;
        recycle_buffer_locked(std::move(after.staged.flat_kv_buf));
        after.staged = VkvPrefetchStagedBatch{};
    }
    if (after.state != VkvPrefetchState::Idle) {
        after.state = VkvPrefetchState::Cancelled;
        last_state_ = VkvPrefetchState::Cancelled;
    }
}

void VkvPrefetchWorker::cancel_and_drain(bool bump_epoch) {
    std::unique_lock<std::mutex> lk(mu_);
    if (bump_epoch) {
        ++global_epoch_;
    }
    ready_queue_.clear();
    for (auto& [sid, slot] : slots_) {
        (void)sid;
        if (bump_epoch) {
            ++slot.epoch;
        }
        if (slot.cancel_token) {
            slot.cancel_token->store(true, std::memory_order_release);
        }
        if (slot.queued) {
            slot.queued = false;
            slot.pending_job = VkvPrefetchJob{};
            slot.staged = VkvPrefetchStagedBatch{};
            slot.state = VkvPrefetchState::Cancelled;
            ++stats_.cancelled;
        }
    }
    cv_done_.wait(lk, [this]() {
        for (const auto& [sid, slot] : slots_) {
            (void)sid;
            if (slot.running) return false;
        }
        return true;
    });
    for (auto& [sid, slot] : slots_) {
        (void)sid;
        if (slot.staged.valid) {
            ++stats_.stale_discarded;
            recycle_buffer_locked(std::move(slot.staged.flat_kv_buf));
            slot.staged = VkvPrefetchStagedBatch{};
        }
        if (slot.state != VkvPrefetchState::Idle) {
            slot.state = VkvPrefetchState::Cancelled;
            last_state_ = VkvPrefetchState::Cancelled;
        }
    }
}

void VkvPrefetchWorker::shutdown() {
    std::vector<std::thread> to_join;
    VkvPrefetchStats snap{};
    size_t n_workers = 0;
    bool do_print = false;
    {
        std::unique_lock<std::mutex> lk(mu_);
        ++global_epoch_;
        ready_queue_.clear();
        for (auto& [sid, slot] : slots_) {
            (void)sid;
            ++slot.epoch;
            if (slot.cancel_token) {
                slot.cancel_token->store(true, std::memory_order_release);
            }
            if (slot.queued) {
                slot.queued = false;
                slot.pending_job = VkvPrefetchJob{};
            }
            slot.staged = VkvPrefetchStagedBatch{};
        }
        stop_ = true;
        cv_work_.notify_all();
        to_join = std::move(workers_);
        n_workers = to_join.size();
    }
    for (auto& t : to_join) {
        if (t.joinable()) t.join();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& [sid, slot] : slots_) {
            (void)sid;
            slot.state = VkvPrefetchState::Idle;
            slot.running = false;
            slot.queued = false;
            slot.staged = VkvPrefetchStagedBatch{};
        }
        last_state_ = VkvPrefetchState::Idle;
        recycle_kv_bufs_.clear();
        if (profile_log_ && !profile_printed_ && stats_.submitted > 0) {
            profile_printed_ = true;
            snap = stats_;
            do_print = true;
        }
    }
    if (do_print) {
        const double avg_bg_ms = (static_cast<double>(snap.total_bg_us) / 1000.0) /
                                 static_cast<double>(std::max<uint64_t>(1u, snap.submitted));
        const double avg_wait_ms = (static_cast<double>(snap.total_wait_us) / 1000.0) /
                                   static_cast<double>(std::max<uint64_t>(1u, snap.committed));
        std::fprintf(stderr,
                     "[vkv-async-prof] submitted=%llu staged=%llu committed=%llu cancelled=%llu "
                     "stale_discarded=%llu failed=%llu avg_bg_ms=%.2f avg_wait_ms=%.2f workers=%zu\n",
                     static_cast<unsigned long long>(snap.submitted),
                     static_cast<unsigned long long>(snap.staged),
                     static_cast<unsigned long long>(snap.committed),
                     static_cast<unsigned long long>(snap.cancelled),
                     static_cast<unsigned long long>(snap.stale_discarded),
                     static_cast<unsigned long long>(snap.failed),
                     avg_bg_ms, avg_wait_ms, n_workers);
    }
}

VkvPrefetchState VkvPrefetchWorker::state() const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [sid, slot] : slots_) {
        (void)sid;
        if (slot.state == VkvPrefetchState::Prefetching) return VkvPrefetchState::Prefetching;
    }
    for (const auto& [sid, slot] : slots_) {
        (void)sid;
        if (slot.state == VkvPrefetchState::Staged) return VkvPrefetchState::Staged;
    }
    return last_state_;
}

VkvPrefetchState VkvPrefetchWorker::state(uint32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(seq_id);
    return (it == slots_.end()) ? VkvPrefetchState::Idle : it->second.state;
}

uint64_t VkvPrefetchWorker::epoch() const {
    std::lock_guard<std::mutex> lk(mu_);
    return global_epoch_;
}

uint64_t VkvPrefetchWorker::epoch(uint32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(seq_id);
    return (it == slots_.end()) ? global_epoch_ : it->second.epoch;
}

VkvPrefetchStats VkvPrefetchWorker::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

bool VkvPrefetchWorker::execute_job_sync(const VkvPrefetchJob& job, VkvPrefetchStagedBatch& out) const {
    std::vector<uint8_t> tmp;
    return execute_job_impl(job, out, tmp, nullptr);
}

bool VkvPrefetchWorker::execute_job_impl(const VkvPrefetchJob& job,
                                         VkvPrefetchStagedBatch& out,
                                         std::vector<uint8_t>& reusable_buf,
                                         const std::atomic<bool>* cancel_token) const {
    out = VkvPrefetchStagedBatch{};
    out.epoch = job.epoch;
    out.seq_id = job.seq_id;

    if (!store_ || !snapshot_fn_ || job.layers.empty() || job.n_idx_heads == 0u || job.idx_dim == 0u) {
        return false;
    }
    const size_t q_per_layer = static_cast<size_t>(job.n_idx_heads) * static_cast<size_t>(job.idx_dim);
    if (job.q_idx_all.size() < job.layers.size() * q_per_layer) {
        return false;
    }

    auto cancelled = [&]() -> bool {
        return cancel_token != nullptr && cancel_token->load(std::memory_order_acquire);
    };

    if (cancelled()) return false;

    std::vector<VkvPrefetchLayerSnapshot> snaps;
    if (!snapshot_fn_(job.seq_id, job.layers, job.max_ws_blocks, snaps) || snaps.size() != job.layers.size()) {
        return false;
    }

    struct LayerPlan {
        int32_t layer = 0;
        bool is_hit = false;
        uint32_t active_slots = 0;
        VkvWorkingSetTracker::SlotState next_state;
        std::vector<uint64_t> next_slot_phys;
        std::vector<uint64_t> delta_pids;
        std::vector<uint32_t> free_slots;
    };

    if (cancelled()) return false;

#if defined(__APPLE__)
    const bool use_multi_layer_score = false;
#else
    const bool use_multi_layer_score = (max_workers_ > 1u);
#endif

    std::vector<std::vector<uint64_t>> all_top_pids;
    std::vector<std::vector<float>> all_top_sc;
    if (use_multi_layer_score) {
        if (!store_->score_qsa_index_multi_layer(
                job.seq_id, job.layers.data(), job.layers.size(),
                job.q_idx_all.data(), job.n_idx_heads, job.demand_blocks,
                all_top_pids, all_top_sc)) {
            return false;
        }
    }

    std::vector<LayerPlan> plans(job.layers.size());
    std::vector<uint64_t> unique_pids;
    unique_pids.reserve(job.layers.size() * job.demand_blocks);

    std::vector<uint64_t> single_top_pids;
    std::vector<float> single_top_sc;
    for (size_t i = 0; i < job.layers.size(); ++i) {
        if (cancelled()) return false;
        const int32_t layer = job.layers[i];
        const std::vector<uint64_t>* top_pids_ptr = nullptr;
        if (use_multi_layer_score) {
            top_pids_ptr = &all_top_pids[i];
        } else {
            const float* q_il = job.q_idx_all.data() + i * q_per_layer;
            single_top_pids.clear();
            single_top_sc.clear();
            if (!store_->score_qsa_index(job.seq_id, static_cast<uint32_t>(layer),
                                         q_il, job.n_idx_heads, 1u, 0u,
                                         job.demand_blocks, single_top_pids, single_top_sc)) {
                return false;
            }
            top_pids_ptr = &single_top_pids;
        }
        const auto& top_pids = *top_pids_ptr;

        auto planned = VkvWorkingSetTracker::preview_refresh_with_config(
            job.tracker_cfg, snaps[i].tracker_state, top_pids, job.max_ws_blocks);

        LayerPlan lp;
        lp.layer = layer;
        lp.is_hit = planned.is_hit;
        lp.active_slots = static_cast<uint32_t>(top_pids.size());
        lp.next_state = std::move(planned.next_state);
        lp.next_slot_phys = snaps[i].slot_phys;
        if (lp.next_slot_phys.size() < job.max_ws_blocks) {
            lp.next_slot_phys.resize(job.max_ws_blocks, UINT64_MAX);
        }

        if (!lp.is_hit && !planned.decision.delta_fetch_ids.empty()) {
            std::unordered_set<uint64_t> evict_set(
                planned.decision.evict_ids.begin(), planned.decision.evict_ids.end());
            lp.free_slots.reserve(planned.decision.delta_fetch_ids.size());
            for (uint32_t sl = 0;
                 sl < job.max_ws_blocks && lp.free_slots.size() < planned.decision.delta_fetch_ids.size();
                 ++sl) {
                if (lp.next_slot_phys[sl] == UINT64_MAX || evict_set.count(lp.next_slot_phys[sl]) != 0u) {
                    lp.free_slots.push_back(sl);
                }
            }
            for (uint32_t sl = 0; sl < job.max_ws_blocks; ++sl) {
                if (lp.next_slot_phys[sl] != UINT64_MAX && evict_set.count(lp.next_slot_phys[sl]) != 0u) {
                    lp.next_slot_phys[sl] = UINT64_MAX;
                }
            }
            lp.delta_pids = std::move(planned.decision.delta_fetch_ids);
            unique_pids.insert(unique_pids.end(), lp.delta_pids.begin(), lp.delta_pids.end());
        }
        plans[i] = std::move(lp);
    }

    if (cancelled()) return false;

    std::sort(unique_pids.begin(), unique_pids.end());
    unique_pids.erase(std::unique(unique_pids.begin(), unique_pids.end()), unique_pids.end());

    const auto& scfg = store_->config();
    const bool disk_k_is_q8 = (scfg.quant != VkvQuantType::Hq4_0);
    const bool disk_v_is_q8 = (scfg.quant == VkvQuantType::Q8_0);
    const bool fast_raw = !scfg.hadamard_enabled &&
                          ((job.head_dim_k % 32u) == 0u) &&
                          ((job.head_dim_v % 32u) == 0u) &&
                          (job.gpu_type_k == VkvGpuKvFormat::Q8_0 || job.gpu_type_k == VkvGpuKvFormat::Q4_0) &&
                          (job.gpu_type_v == VkvGpuKvFormat::Q8_0 || job.gpu_type_v == VkvGpuKvFormat::Q4_0) &&
                          !(job.gpu_type_k == VkvGpuKvFormat::Q4_0 && disk_k_is_q8) &&
                          !(job.gpu_type_v == VkvGpuKvFormat::Q4_0 && disk_v_is_q8);

    std::vector<float> unique_pooled;
    std::vector<VkvRawBlock> raw_blocks;
    std::vector<VkvDecodedBlock> decoded_blocks;
    std::unordered_map<uint64_t, size_t> pid_to_idx;

    if (!unique_pids.empty()) {
        if (!store_->read_qsa_pooled_keys(unique_pids, unique_pooled)) {
            return false;
        }
        if (cancelled()) return false;
        if (fast_raw) {
            if (!store_->read_blocks_raw(unique_pids, raw_blocks)) {
                return false;
            }
            if (raw_blocks.size() != unique_pids.size()) {
                return false;
            }
            pid_to_idx.reserve(raw_blocks.size());
            for (size_t i = 0; i < raw_blocks.size(); ++i) {
                pid_to_idx[raw_blocks[i].physical_id] = i;
            }
        } else {
            if (!store_->read_blocks_f32(unique_pids, decoded_blocks)) {
                return false;
            }
            if (decoded_blocks.size() != unique_pids.size()) {
                return false;
            }
            pid_to_idx.reserve(decoded_blocks.size());
            for (size_t i = 0; i < decoded_blocks.size(); ++i) {
                pid_to_idx[decoded_blocks[i].physical_id] = i;
            }
        }
    }

    if (cancelled()) return false;

    const size_t n_rows = static_cast<size_t>(job.block_tokens);
    const size_t k_elems_row = static_cast<size_t>(job.n_head_kv) * static_cast<size_t>(job.head_dim_k);
    const size_t v_elems_row = static_cast<size_t>(job.n_head_kv) * static_cast<size_t>(job.head_dim_v);
    const size_t k_row_b = vkv_gpu_kv_row_bytes(job.gpu_type_k, k_elems_row);
    const size_t v_row_b = vkv_gpu_kv_row_bytes(job.gpu_type_v, v_elems_row);
    const size_t k_total_elems = n_rows * k_elems_row;
    const size_t v_total_elems = n_rows * v_elems_row;

    // Precompute total flat staging buffer bytes so every layer points into one contiguous buffer.
    size_t total_kv_bytes = 0u;
    std::vector<size_t> k_offs(plans.size(), 0u);
    std::vector<size_t> v_offs(plans.size(), 0u);
    for (size_t i = 0; i < plans.size(); ++i) {
        const size_t n_d = std::min(plans[i].delta_pids.size(), plans[i].free_slots.size());
        if (n_d == 0u) continue;
        k_offs[i] = total_kv_bytes;
        total_kv_bytes += n_d * job.k_block_bytes;
        v_offs[i] = total_kv_bytes;
        total_kv_bytes += n_d * job.v_block_bytes;
    }

    reusable_buf.resize(total_kv_bytes);
    out.layers.resize(plans.size());

    for (size_t i = 0; i < plans.size(); ++i) {
        if (cancelled()) return false;
        auto& lp = plans[i];
        auto& ls = out.layers[i];
        ls.layer = lp.layer;
        ls.is_hit = lp.is_hit;
        ls.active_slots = lp.active_slots;
        ls.next_tracker_state = std::move(lp.next_state);
        ls.k_buf_offset = k_offs[i];
        ls.v_buf_offset = v_offs[i];
        ls.k_block_bytes = job.k_block_bytes;
        ls.v_block_bytes = job.v_block_bytes;
        ls.idx_dim = job.idx_dim;

        const size_t n_d = std::min(lp.delta_pids.size(), lp.free_slots.size());
        if (n_d > 0u) {
            ls.delta_slot_indices.reserve(n_d);
            ls.pooled_slot_bufs.resize(n_d * static_cast<size_t>(job.idx_dim), 0.0f);
            for (size_t d = 0; d < n_d; ++d) {
                const uint64_t pid = lp.delta_pids[d];
                const auto pit = pid_to_idx.find(pid);
                if (pit == pid_to_idx.end()) return false;
                const size_t uidx = pit->second;
                const uint32_t sl = lp.free_slots[d];
                lp.next_slot_phys[sl] = pid;

                uint8_t* kd = reusable_buf.data() + ls.k_buf_offset + d * job.k_block_bytes;
                uint8_t* vd = reusable_buf.data() + ls.v_buf_offset + d * job.v_block_bytes;

                if (fast_raw) {
                    const auto& rb = raw_blocks[uidx];
                    if (job.gpu_type_k == VkvGpuKvFormat::Q8_0 && !disk_k_is_q8) {
                        vkv_repack_q4_0_to_q8_0(rb.k_bytes.data(), k_total_elems, kd);
                    } else {
                        std::memcpy(kd, rb.k_bytes.data(), std::min(rb.k_bytes.size(), job.k_block_bytes));
                    }
                    if (job.gpu_type_v == VkvGpuKvFormat::Q8_0 && !disk_v_is_q8) {
                        vkv_repack_q4_0_to_q8_0(rb.v_bytes.data(), v_total_elems, vd);
                    } else {
                        std::memcpy(vd, rb.v_bytes.data(), std::min(rb.v_bytes.size(), job.v_block_bytes));
                    }
                } else {
                    const auto& db = decoded_blocks[uidx];
                    for (size_t t = 0; t < n_rows; ++t) {
                        vkv_pack_f32_to_gpu_kv(db.k_f32.data() + t * k_elems_row,
                                               job.gpu_type_k, k_elems_row, kd + t * k_row_b);
                        vkv_pack_f32_to_gpu_kv(db.v_f32.data() + t * v_elems_row,
                                               job.gpu_type_v, v_elems_row, vd + t * v_row_b);
                    }
                }

                if ((uidx + 1u) * static_cast<size_t>(job.idx_dim) <= unique_pooled.size()) {
                    std::memcpy(ls.pooled_slot_bufs.data() + d * static_cast<size_t>(job.idx_dim),
                                unique_pooled.data() + uidx * static_cast<size_t>(job.idx_dim),
                                static_cast<size_t>(job.idx_dim) * sizeof(float));
                }
                ls.delta_slot_indices.push_back(sl);
            }
            ls.n_delta = static_cast<uint32_t>(ls.delta_slot_indices.size());
        }
        ls.next_slot_phys = std::move(lp.next_slot_phys);
    }

    out.flat_kv_buf = std::move(reusable_buf);
    out.valid = true;
    out.ok = true;
    return true;
}

void VkvPrefetchWorker::worker_loop() {
    while (true) {
        uint32_t sid = 0;
        VkvPrefetchJob job;
        std::shared_ptr<std::atomic<bool>> cancel_token;
        std::vector<uint8_t> buf;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [this]() { return stop_ || !ready_queue_.empty(); });
            if (stop_) {
                return;
            }
            sid = ready_queue_.front();
            ready_queue_.pop_front();
            auto it = slots_.find(sid);
            if (it == slots_.end() || !it->second.queued) {
                continue;
            }
            SeqSlot& slot = it->second;
            job = std::move(slot.pending_job);
            slot.pending_job = VkvPrefetchJob{};
            cancel_token = slot.cancel_token;
            slot.queued = false;
            slot.running = true;
            if (!recycle_kv_bufs_.empty()) {
                buf = std::move(recycle_kv_bufs_.back());
                recycle_kv_bufs_.pop_back();
            }
        }

        const uint64_t t0 = now_us();
        VkvPrefetchStagedBatch local_res;
        const bool ok = execute_job_impl(job, local_res, buf, cancel_token.get());
        const uint64_t elapsed_us = now_us() - t0;

        std::lock_guard<std::mutex> lk(mu_);
        stats_.total_bg_us += elapsed_us;
        auto it = slots_.find(sid);
        if (it == slots_.end()) {
            recycle_buffer_locked(std::move(local_res.flat_kv_buf));
            recycle_buffer_locked(std::move(buf));
            cv_done_.notify_all();
            continue;
        }
        SeqSlot& slot = it->second;
        slot.running = false;
        const bool was_cancelled = stop_ ||
                                   (cancel_token && cancel_token->load(std::memory_order_acquire)) ||
                                   (job.epoch != slot.epoch);
        if (was_cancelled) {
            ++stats_.cancelled;
            recycle_buffer_locked(std::move(local_res.flat_kv_buf));
            recycle_buffer_locked(std::move(buf));
            slot.staged = VkvPrefetchStagedBatch{};
            slot.state = VkvPrefetchState::Cancelled;
            last_state_ = VkvPrefetchState::Cancelled;
        } else if (!ok || !local_res.ok) {
            ++stats_.failed;
            recycle_buffer_locked(std::move(local_res.flat_kv_buf));
            recycle_buffer_locked(std::move(buf));
            slot.staged = VkvPrefetchStagedBatch{};
            slot.state = VkvPrefetchState::Cancelled;
            last_state_ = VkvPrefetchState::Cancelled;
        } else {
            slot.staged = std::move(local_res);
            slot.state = VkvPrefetchState::Staged;
            last_state_ = VkvPrefetchState::Staged;
            ++stats_.staged;
        }
        cv_done_.notify_all();
    }
}

// ---------------------------------------------------------------------------
// VkvSessionCore / VkvSnapshotHandle / VkvSessionManager
// ---------------------------------------------------------------------------

class VkvSessionCore {
public:
    explicit VkvSessionCore(std::shared_ptr<NvmeKvStore> store)
        : store_(std::move(store)) {}

    static uint64_t make_key(uint32_t seq_id, uint32_t layer) {
        return (static_cast<uint64_t>(seq_id) << 32) | static_cast<uint64_t>(layer);
    }

    NvmeKvStore* store() const { return store_.get(); }
    std::shared_ptr<NvmeKvStore> shared_store() const { return store_; }

    void drop_snapshot(uint32_t snap_seq_id) {
        if (store_) {
            store_->drop_sequence(snap_seq_id);
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = ws_.begin(); it != ws_.end();) {
            if ((it->first >> 32) == static_cast<uint64_t>(snap_seq_id)) {
                it = ws_.erase(it);
            } else {
                ++it;
            }
        }
        if (live_snapshots_ > 0u) --live_snapshots_;
    }

    std::shared_ptr<NvmeKvStore> store_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, VkvSeqLayerWorkingSet> ws_;
    std::atomic<uint32_t> next_snap_seq_id_{kVkvSnapshotSeqBase};
    size_t live_snapshots_ = 0u;
};

VkvSnapshotHandle::~VkvSnapshotHandle() {
    reset();
}

VkvSnapshotHandle::VkvSnapshotHandle(VkvSnapshotHandle&& other) noexcept
    : core_(std::move(other.core_)), seq_id_(other.seq_id_) {
    other.seq_id_ = UINT32_MAX;
}

VkvSnapshotHandle& VkvSnapshotHandle::operator=(VkvSnapshotHandle&& other) noexcept {
    if (this != &other) {
        reset();
        core_ = std::move(other.core_);
        seq_id_ = other.seq_id_;
        other.seq_id_ = UINT32_MAX;
    }
    return *this;
}

void VkvSnapshotHandle::reset() {
    if (core_ && seq_id_ != UINT32_MAX) {
        const uint32_t sid = seq_id_;
        auto core = std::move(core_);
        seq_id_ = UINT32_MAX;
        core->drop_snapshot(sid);
    } else {
        core_.reset();
        seq_id_ = UINT32_MAX;
    }
}

namespace {

bool vkv_fetch_and_pack_delta_blocks(NvmeKvStore* store,
                                     const std::vector<uint64_t>& delta_pids,
                                     const std::vector<uint32_t>& free_slots,
                                     VkvGpuKvFormat gpu_type_k,
                                     VkvGpuKvFormat gpu_type_v,
                                     uint32_t n_head_kv,
                                     uint32_t head_dim_k,
                                     uint32_t head_dim_v,
                                     uint32_t block_tokens,
                                     uint32_t idx_dim,
                                     size_t k_block_bytes,
                                     size_t v_block_bytes,
                                     uint8_t* out_k,
                                     uint8_t* out_v,
                                     float* out_pooled,
                                     uint32_t* out_delta_slots,
                                     std::vector<uint64_t>& io_slot_phys,
                                     uint32_t& out_written) {
    out_written = 0u;
    if (!store || delta_pids.empty() || free_slots.empty()) return true;
    const auto& scfg = store->config();
    const bool disk_k_is_q8 = (scfg.quant != VkvQuantType::Hq4_0);
    const bool disk_v_is_q8 = (scfg.quant == VkvQuantType::Q8_0);
    const bool fast_raw = !scfg.hadamard_enabled &&
                          ((head_dim_k % 32u) == 0u) &&
                          ((head_dim_v % 32u) == 0u) &&
                          (gpu_type_k == VkvGpuKvFormat::Q8_0 || gpu_type_k == VkvGpuKvFormat::Q4_0) &&
                          (gpu_type_v == VkvGpuKvFormat::Q8_0 || gpu_type_v == VkvGpuKvFormat::Q4_0) &&
                          !(gpu_type_k == VkvGpuKvFormat::Q4_0 && disk_k_is_q8) &&
                          !(gpu_type_v == VkvGpuKvFormat::Q4_0 && disk_v_is_q8);

    std::vector<float> pooled;
    if (!store->read_qsa_pooled_keys(delta_pids, pooled)) {
        return false;
    }

    const size_t n_rows = static_cast<size_t>(block_tokens);
    const size_t k_elems_row = static_cast<size_t>(n_head_kv) * head_dim_k;
    const size_t v_elems_row = static_cast<size_t>(n_head_kv) * head_dim_v;
    const size_t k_row_b = vkv_gpu_kv_row_bytes(gpu_type_k, k_elems_row);
    const size_t v_row_b = vkv_gpu_kv_row_bytes(gpu_type_v, v_elems_row);
    const size_t k_total_elems = n_rows * k_elems_row;
    const size_t v_total_elems = n_rows * v_elems_row;

    if (fast_raw) {
        std::vector<VkvRawBlock> raw_blocks;
        if (!store->read_blocks_raw(delta_pids, raw_blocks)) {
            return false;
        }
        const size_t count = std::min(raw_blocks.size(), free_slots.size());
        for (size_t d = 0; d < count; ++d) {
            const uint32_t sl = free_slots[d];
            if (sl < io_slot_phys.size()) io_slot_phys[sl] = raw_blocks[d].physical_id;
            uint8_t* kd = out_k + d * k_block_bytes;
            uint8_t* vd = out_v + d * v_block_bytes;
            if (gpu_type_k == VkvGpuKvFormat::Q8_0 && !disk_k_is_q8) {
                vkv_repack_q4_0_to_q8_0(raw_blocks[d].k_bytes.data(), k_total_elems, kd);
            } else {
                std::memcpy(kd, raw_blocks[d].k_bytes.data(), std::min(raw_blocks[d].k_bytes.size(), k_block_bytes));
            }
            if (gpu_type_v == VkvGpuKvFormat::Q8_0 && !disk_v_is_q8) {
                vkv_repack_q4_0_to_q8_0(raw_blocks[d].v_bytes.data(), v_total_elems, vd);
            } else {
                std::memcpy(vd, raw_blocks[d].v_bytes.data(), std::min(raw_blocks[d].v_bytes.size(), v_block_bytes));
            }
            if (out_pooled && (d + 1u) * idx_dim <= pooled.size()) {
                std::memcpy(out_pooled + d * idx_dim,
                            pooled.data() + d * idx_dim,
                            static_cast<size_t>(idx_dim) * sizeof(float));
            }
            if (out_delta_slots) out_delta_slots[out_written] = sl;
            ++out_written;
        }
        return true;
    }

    std::vector<VkvDecodedBlock> decoded;
    if (!store->read_blocks_f32(delta_pids, decoded)) {
        return false;
    }
    const size_t count = std::min(decoded.size(), free_slots.size());
    for (size_t d = 0; d < count; ++d) {
        const uint32_t sl = free_slots[d];
        if (sl < io_slot_phys.size()) io_slot_phys[sl] = decoded[d].physical_id;
        uint8_t* kd = out_k + d * k_block_bytes;
        uint8_t* vd = out_v + d * v_block_bytes;
        for (size_t t = 0; t < n_rows; ++t) {
            vkv_pack_f32_to_gpu_kv(decoded[d].k_f32.data() + t * k_elems_row,
                                   gpu_type_k, k_elems_row, kd + t * k_row_b);
            vkv_pack_f32_to_gpu_kv(decoded[d].v_f32.data() + t * v_elems_row,
                                   gpu_type_v, v_elems_row, vd + t * v_row_b);
        }
        if (out_pooled && (d + 1u) * idx_dim <= pooled.size()) {
            std::memcpy(out_pooled + d * idx_dim,
                        pooled.data() + d * idx_dim,
                        static_cast<size_t>(idx_dim) * sizeof(float));
        }
        if (out_delta_slots) out_delta_slots[out_written] = sl;
        ++out_written;
    }
    return true;
}

} // namespace

VkvSessionManager::VkvSessionManager(std::shared_ptr<NvmeKvStore> store, const Config& cfg)
    : core_(std::make_shared<VkvSessionCore>(std::move(store))), cfg_(cfg) {
    if (core_->store()) {
        std::weak_ptr<VkvSessionCore> weak_core = core_;
        prefetch_worker_ = std::make_unique<VkvPrefetchWorker>(
            core_->store(),
            [weak_core](uint32_t seq_id,
                        const std::vector<int32_t>& layers,
                        uint32_t max_ws_blocks,
                        std::vector<VkvPrefetchLayerSnapshot>& out_snaps) -> bool {
                auto core = weak_core.lock();
                if (!core) return false;
                out_snaps.clear();
                out_snaps.reserve(layers.size());
                std::lock_guard<std::mutex> lk(core->mu_);
                for (int32_t layer : layers) {
                    if (layer < 0) return false;
                    VkvPrefetchLayerSnapshot snap;
                    snap.layer = layer;
                    const uint64_t key = VkvSessionCore::make_key(seq_id, static_cast<uint32_t>(layer));
                    auto it = core->ws_.find(key);
                    if (it != core->ws_.end()) {
                        snap.tracker_state = it->second.tracker_state;
                        snap.slot_phys = it->second.slot_phys;
                    }
                    if (snap.slot_phys.size() < max_ws_blocks) {
                        snap.slot_phys.resize(max_ws_blocks, UINT64_MAX);
                    }
                    out_snaps.push_back(std::move(snap));
                }
                return true;
            },
            std::clamp<size_t>(cfg_.max_prefetch_workers, 1u, 16u));
    }
}

VkvSessionManager::~VkvSessionManager() {
    shutdown_prefetch();
}

NvmeKvStore* VkvSessionManager::store() const {
    return core_ ? core_->store() : nullptr;
}

std::shared_ptr<NvmeKvStore> VkvSessionManager::shared_store() const {
    return core_ ? core_->shared_store() : std::shared_ptr<NvmeKvStore>{};
}

void VkvSessionManager::seed_ws_slot(uint32_t seq_id,
                                     uint32_t layer,
                                     uint32_t slot,
                                     uint64_t phys_id,
                                     uint32_t max_ws_blocks) {
    if (!core_ || slot >= max_ws_blocks) return;
    cancel_sequence(static_cast<int64_t>(seq_id), true);
    const uint64_t key = VkvSessionCore::make_key(seq_id, layer);
    std::lock_guard<std::mutex> lk(core_->mu_);
    auto& entry = core_->ws_[key];
    if (entry.slot_phys.size() < max_ws_blocks) {
        entry.slot_phys.resize(max_ws_blocks, UINT64_MAX);
    }
    const uint64_t old_pid = entry.slot_phys[slot];
    if (old_pid != UINT64_MAX && old_pid != phys_id) {
        entry.tracker_state.resident_last_step.erase(old_pid);
    }
    entry.slot_phys[slot] = phys_id;
    entry.tracker_state.initialized = true;
    ++entry.tracker_state.step;
    entry.tracker_state.resident_last_step[phys_id] = entry.tracker_state.step;
    // Maintain strict bijection if phys_id was previously mapped to another slot index.
    for (uint32_t s = 0; s < entry.slot_phys.size(); ++s) {
        if (s != slot && entry.slot_phys[s] == phys_id) {
            entry.slot_phys[s] = UINT64_MAX;
        }
    }
}

bool VkvSessionManager::snapshot_layers(uint32_t seq_id,
                                        const std::vector<int32_t>& layers,
                                        uint32_t max_ws_blocks,
                                        std::vector<VkvPrefetchLayerSnapshot>& out_snaps) const {
    if (!core_) return false;
    out_snaps.clear();
    out_snaps.reserve(layers.size());
    std::lock_guard<std::mutex> lk(core_->mu_);
    for (int32_t layer : layers) {
        if (layer < 0) return false;
        VkvPrefetchLayerSnapshot snap;
        snap.layer = layer;
        const uint64_t key = VkvSessionCore::make_key(seq_id, static_cast<uint32_t>(layer));
        auto it = core_->ws_.find(key);
        if (it != core_->ws_.end()) {
            snap.tracker_state = it->second.tracker_state;
            snap.slot_phys = it->second.slot_phys;
        }
        if (snap.slot_phys.size() < max_ws_blocks) {
            snap.slot_phys.resize(max_ws_blocks, UINT64_MAX);
        }
        out_snaps.push_back(std::move(snap));
    }
    return true;
}

bool VkvSessionManager::fork_sequence(uint32_t src_seq_id, uint32_t dst_seq_id) {
    if (!core_ || !core_->store()) return false;
    if (src_seq_id == dst_seq_id) return true;
    cancel_sequence(static_cast<int64_t>(src_seq_id), false);
    cancel_sequence(static_cast<int64_t>(dst_seq_id), true);
    if (!core_->store()->fork_sequence(src_seq_id, dst_seq_id)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(core_->mu_);
    for (auto it = core_->ws_.begin(); it != core_->ws_.end();) {
        if ((it->first >> 32) == static_cast<uint64_t>(dst_seq_id)) {
            it = core_->ws_.erase(it);
        } else {
            ++it;
        }
    }
    std::vector<std::pair<uint64_t, VkvSeqLayerWorkingSet>> copies;
    for (const auto& [key, entry] : core_->ws_) {
        if ((key >> 32) == static_cast<uint64_t>(src_seq_id)) {
            copies.emplace_back(VkvSessionCore::make_key(dst_seq_id, static_cast<uint32_t>(key & 0xFFFFFFFFULL)), entry);
        }
    }
    for (auto& [dkey, entry] : copies) {
        core_->ws_[dkey] = std::move(entry);
    }
    return true;
}

void VkvSessionManager::remove_sequence(int64_t seq_id, int64_t p0, int64_t p1) {
    if (!core_ || !core_->store()) return;
    cancel_sequence(seq_id, true);
    const bool drop_whole = (p0 <= 0 && p1 < 0);
    if (seq_id < 0) {
        if (drop_whole) {
            core_->store()->drop_sequences_below(kVkvSnapshotSeqBase, -1);
            std::lock_guard<std::mutex> lk(core_->mu_);
            for (auto it = core_->ws_.begin(); it != core_->ws_.end();) {
                if ((it->first >> 32) < static_cast<uint64_t>(kVkvSnapshotSeqBase)) {
                    it = core_->ws_.erase(it);
                } else {
                    ++it;
                }
            }
        } else if (p0 > 0) {
            core_->store()->truncate_sequences_below(kVkvSnapshotSeqBase, static_cast<int32_t>(p0 - 1));
            std::vector<uint64_t> keys;
            {
                std::lock_guard<std::mutex> lk(core_->mu_);
                for (const auto& [key, entry] : core_->ws_) {
                    (void)entry;
                    if ((key >> 32) < static_cast<uint64_t>(kVkvSnapshotSeqBase)) keys.push_back(key);
                }
            }
            std::unordered_map<uint64_t, std::unordered_set<uint64_t>> live_by_key;
            for (uint64_t key : keys) {
                const auto vec = core_->store()->sequence_physical_blocks(
                    static_cast<uint32_t>(key >> 32), static_cast<uint32_t>(key & 0xFFFFFFFFULL));
                live_by_key[key].insert(vec.begin(), vec.end());
            }
            std::lock_guard<std::mutex> lk(core_->mu_);
            for (uint64_t key : keys) {
                auto it = core_->ws_.find(key);
                if (it == core_->ws_.end()) continue;
                const auto& live = live_by_key[key];
                auto& ws = it->second;
                for (auto& pid : ws.slot_phys) {
                    if (pid != UINT64_MAX && live.count(pid) == 0u) pid = UINT64_MAX;
                }
                for (auto rit = ws.tracker_state.resident_last_step.begin();
                     rit != ws.tracker_state.resident_last_step.end();) {
                    if (live.count(rit->first) == 0u) rit = ws.tracker_state.resident_last_step.erase(rit);
                    else ++rit;
                }
            }
        }
        return;
    }

    const uint32_t sid_u = static_cast<uint32_t>(seq_id);
    if (drop_whole) {
        core_->store()->drop_sequence(sid_u);
        std::lock_guard<std::mutex> lk(core_->mu_);
        for (auto it = core_->ws_.begin(); it != core_->ws_.end();) {
            if ((it->first >> 32) == static_cast<uint64_t>(sid_u)) {
                it = core_->ws_.erase(it);
            } else {
                ++it;
            }
        }
    } else if (p0 > 0) {
        core_->store()->truncate_sequence(sid_u, static_cast<int32_t>(p0 - 1));
        std::vector<uint32_t> layers;
        {
            std::lock_guard<std::mutex> lk(core_->mu_);
            for (const auto& [key, entry] : core_->ws_) {
                (void)entry;
                if ((key >> 32) == static_cast<uint64_t>(sid_u)) {
                    layers.push_back(static_cast<uint32_t>(key & 0xFFFFFFFFULL));
                }
            }
        }
        std::unordered_map<uint32_t, std::unordered_set<uint64_t>> live_by_layer;
        for (uint32_t l : layers) {
            const auto vec = core_->store()->sequence_physical_blocks(sid_u, l);
            live_by_layer[l].insert(vec.begin(), vec.end());
        }
        std::lock_guard<std::mutex> lk(core_->mu_);
        for (uint32_t l : layers) {
            auto it = core_->ws_.find(VkvSessionCore::make_key(sid_u, l));
            if (it == core_->ws_.end()) continue;
            const auto& live = live_by_layer[l];
            auto& ws = it->second;
            for (auto& pid : ws.slot_phys) {
                if (pid != UINT64_MAX && live.count(pid) == 0u) pid = UINT64_MAX;
            }
            for (auto rit = ws.tracker_state.resident_last_step.begin();
                 rit != ws.tracker_state.resident_last_step.end();) {
                if (live.count(rit->first) == 0u) rit = ws.tracker_state.resident_last_step.erase(rit);
                else ++rit;
            }
        }
    }
}

void VkvSessionManager::keep_only_sequence(int64_t keep_seq_id) {
    if (!core_ || !core_->store()) return;
    cancel_all(true);
    core_->store()->drop_sequences_below(kVkvSnapshotSeqBase, keep_seq_id);
    std::lock_guard<std::mutex> lk(core_->mu_);
    for (auto it = core_->ws_.begin(); it != core_->ws_.end();) {
        const uint64_t sid = it->first >> 32;
        if (sid < static_cast<uint64_t>(kVkvSnapshotSeqBase) && static_cast<int64_t>(sid) != keep_seq_id) {
            it = core_->ws_.erase(it);
        } else {
            ++it;
        }
    }
}

void VkvSessionManager::clear_live_sequences() {
    if (!core_ || !core_->store()) return;
    cancel_all(true);
    core_->store()->drop_sequences_below(kVkvSnapshotSeqBase, -1);
    std::lock_guard<std::mutex> lk(core_->mu_);
    for (auto it = core_->ws_.begin(); it != core_->ws_.end();) {
        if ((it->first >> 32) < static_cast<uint64_t>(kVkvSnapshotSeqBase)) {
            it = core_->ws_.erase(it);
        } else {
            ++it;
        }
    }
}

VkvSnapshotHandle VkvSessionManager::create_snapshot(uint32_t src_seq_id) {
    if (!core_ || !core_->store()) return {};
    cancel_sequence(static_cast<int64_t>(src_seq_id), false);
    uint32_t snap_seq = core_->next_snap_seq_id_.fetch_add(1u, std::memory_order_relaxed);
    if (snap_seq < kVkvSnapshotSeqBase) {
        snap_seq = kVkvSnapshotSeqBase;
        core_->next_snap_seq_id_.store(kVkvSnapshotSeqBase + 1u, std::memory_order_relaxed);
    }
    if (!core_->store()->fork_sequence(src_seq_id, snap_seq)) {
        return {};
    }
    {
        std::lock_guard<std::mutex> lk(core_->mu_);
        std::vector<std::pair<uint64_t, VkvSeqLayerWorkingSet>> copies;
        for (const auto& [key, entry] : core_->ws_) {
            if ((key >> 32) == static_cast<uint64_t>(src_seq_id)) {
                copies.emplace_back(VkvSessionCore::make_key(snap_seq, static_cast<uint32_t>(key & 0xFFFFFFFFULL)), entry);
            }
        }
        for (auto& [dkey, entry] : copies) {
            core_->ws_[dkey] = std::move(entry);
        }
        ++core_->live_snapshots_;
    }
    return VkvSnapshotHandle(core_, snap_seq);
}

bool VkvSessionManager::restore_snapshot(const VkvSnapshotHandle& snap, uint32_t dst_seq_id) {
    if (!core_ || !core_->store() || !snap.valid()) return false;
    cancel_sequence(static_cast<int64_t>(dst_seq_id), true);
    if (!core_->store()->fork_sequence(snap.snap_seq_id(), dst_seq_id)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(core_->mu_);
    for (auto it = core_->ws_.begin(); it != core_->ws_.end();) {
        if ((it->first >> 32) == static_cast<uint64_t>(dst_seq_id)) {
            it = core_->ws_.erase(it);
        } else {
            ++it;
        }
    }
    std::vector<std::pair<uint64_t, VkvSeqLayerWorkingSet>> copies;
    for (const auto& [key, entry] : core_->ws_) {
        if ((key >> 32) == static_cast<uint64_t>(snap.snap_seq_id())) {
            copies.emplace_back(VkvSessionCore::make_key(dst_seq_id, static_cast<uint32_t>(key & 0xFFFFFFFFULL)), entry);
        }
    }
    for (auto& [dkey, entry] : copies) {
        core_->ws_[dkey] = std::move(entry);
    }
    return true;
}

bool VkvSessionManager::score_and_fetch_sync(uint32_t layer,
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
                                             uint32_t* out_n_delta) {
    if (!core_ || !core_->store()) return false;
    std::vector<uint64_t> top_pids;
    std::vector<float> top_sc;
    if (!core_->store()->score_qsa_index(seq_id, layer, q_idx_f32, n_idx_heads, n_tokens, 0u, demand_blocks, top_pids, top_sc)) {
        return false;
    }

    const uint64_t key = VkvSessionCore::make_key(seq_id, layer);
    VkvRefreshDecision dec;
    VkvWorkingSetTracker::SlotState planned_next_state;
    std::vector<uint64_t> updated_slots;
    bool is_hit = false;
    std::vector<uint32_t> free_slots;
    {
        std::lock_guard<std::mutex> lk(core_->mu_);
        auto& ws = core_->ws_[key];
        if (ws.slot_phys.size() < max_ws_blocks) {
            ws.slot_phys.resize(max_ws_blocks, UINT64_MAX);
        }
        auto planned = VkvWorkingSetTracker::preview_refresh_with_config(
            cfg_.tracker_cfg, ws.tracker_state, top_pids, max_ws_blocks);
        dec = std::move(planned.decision);
        is_hit = planned.is_hit;
        planned_next_state = std::move(planned.next_state);
        if (out_active_slots) *out_active_slots = static_cast<uint32_t>(top_pids.size());
        if (out_reused) *out_reused = is_hit;
        if (out_n_delta) *out_n_delta = 0u;
        if (is_hit || dec.delta_fetch_ids.empty()) {
            ws.tracker_state = std::move(planned_next_state);
        } else {
            updated_slots = ws.slot_phys;
            std::unordered_set<uint64_t> evict_set(dec.evict_ids.begin(), dec.evict_ids.end());
            free_slots.reserve(dec.delta_fetch_ids.size());
            for (uint32_t sl = 0; sl < max_ws_blocks && free_slots.size() < dec.delta_fetch_ids.size(); ++sl) {
                if (updated_slots[sl] == UINT64_MAX || evict_set.count(updated_slots[sl]) != 0u) {
                    free_slots.push_back(sl);
                }
            }
            for (uint32_t sl = 0; sl < max_ws_blocks; ++sl) {
                if (updated_slots[sl] != UINT64_MAX && evict_set.count(updated_slots[sl]) != 0u) {
                    updated_slots[sl] = UINT64_MAX;
                }
            }
        }
    }
    core_->store()->record_refresh_result(is_hit);
    if (is_hit || dec.delta_fetch_ids.empty()) return true;

    uint32_t written = 0u;
    if (!vkv_fetch_and_pack_delta_blocks(
            core_->store(), dec.delta_fetch_ids, free_slots,
            cfg_.gpu_type_k, cfg_.gpu_type_v,
            cfg_.n_head_kv, cfg_.head_dim_k, cfg_.head_dim_v,
            cfg_.block_tokens, idx_dim, k_block_bytes, v_block_bytes,
            static_cast<uint8_t*>(out_k_slot_bufs),
            static_cast<uint8_t*>(out_v_slot_bufs),
            out_pooled_slot_bufs, out_delta_slot_indices,
            updated_slots, written)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(core_->mu_);
        auto& ws = core_->ws_[key];
        ws.tracker_state = std::move(planned_next_state);
        ws.slot_phys = std::move(updated_slots);
    }
    if (out_n_delta) *out_n_delta = written;
    return true;
}

bool VkvSessionManager::submit_prefetch(uint32_t seq_id,
                                        const int32_t* layers,
                                        uint32_t n_layers,
                                        const float* q_idx_all_f32,
                                        uint32_t n_idx_heads,
                                        uint32_t idx_dim,
                                        uint32_t demand_blocks,
                                        uint32_t max_ws_blocks,
                                        size_t k_block_bytes,
                                        size_t v_block_bytes) {
    if (!prefetch_worker_ || !layers || n_layers == 0u || !q_idx_all_f32) return false;
    VkvPrefetchJob job;
    job.seq_id = seq_id;
    job.layers.assign(layers, layers + n_layers);
    const size_t q_elems = static_cast<size_t>(n_layers) * n_idx_heads * idx_dim;
    job.q_idx_all.assign(q_idx_all_f32, q_idx_all_f32 + q_elems);
    job.n_idx_heads = n_idx_heads;
    job.idx_dim = idx_dim;
    job.demand_blocks = demand_blocks;
    job.max_ws_blocks = max_ws_blocks;
    job.k_block_bytes = k_block_bytes;
    job.v_block_bytes = v_block_bytes;
    job.gpu_type_k = cfg_.gpu_type_k;
    job.gpu_type_v = cfg_.gpu_type_v;
    job.n_head_kv = cfg_.n_head_kv;
    job.head_dim_k = cfg_.head_dim_k;
    job.head_dim_v = cfg_.head_dim_v;
    job.block_tokens = cfg_.block_tokens;
    job.tracker_cfg = cfg_.tracker_cfg;
    return prefetch_worker_->submit(std::move(job));
}

bool VkvSessionManager::commit_prefetch(uint32_t expected_seq_id, VkvPrefetchStagedBatch& out_batch) {
    if (!prefetch_worker_ || !core_ || !core_->store()) return false;
    if (!prefetch_worker_->wait_and_take_staged(expected_seq_id, out_batch)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(core_->mu_);
        for (auto& ls : out_batch.layers) {
            const uint64_t key = VkvSessionCore::make_key(out_batch.seq_id, static_cast<uint32_t>(ls.layer));
            auto& ws = core_->ws_[key];
            ws.tracker_state = ls.next_tracker_state;
            ws.slot_phys = ls.next_slot_phys;
        }
    }
    for (const auto& ls : out_batch.layers) {
        core_->store()->record_refresh_result(ls.is_hit);
    }
    return true;
}

void VkvSessionManager::recycle_buffer(std::vector<uint8_t>&& buf) {
    if (prefetch_worker_) {
        prefetch_worker_->recycle_buffer(std::move(buf));
    }
}

void VkvSessionManager::cancel_sequence(int64_t seq_id, bool bump_epoch) {
    if (!prefetch_worker_) return;
    if (seq_id < 0) {
        prefetch_worker_->cancel_and_drain(bump_epoch);
    } else {
        prefetch_worker_->cancel_sequence(static_cast<uint32_t>(seq_id), bump_epoch);
    }
}

void VkvSessionManager::cancel_all(bool bump_epoch) {
    if (prefetch_worker_) {
        prefetch_worker_->cancel_and_drain(bump_epoch);
    }
}

void VkvSessionManager::shutdown_prefetch() {
    if (prefetch_worker_) {
        prefetch_worker_->shutdown();
    }
}

bool VkvSessionManager::get_working_set(uint32_t seq_id, uint32_t layer, VkvSeqLayerWorkingSet& out) const {
    if (!core_) return false;
    std::lock_guard<std::mutex> lk(core_->mu_);
    auto it = core_->ws_.find(VkvSessionCore::make_key(seq_id, layer));
    if (it == core_->ws_.end()) return false;
    out = it->second;
    return true;
}

size_t VkvSessionManager::tracked_working_set_count() const {
    if (!core_) return 0u;
    std::lock_guard<std::mutex> lk(core_->mu_);
    return core_->ws_.size();
}

size_t VkvSessionManager::live_snapshot_count() const {
    if (!core_) return 0u;
    std::lock_guard<std::mutex> lk(core_->mu_);
    return core_->live_snapshots_;
}

} // namespace phollama
