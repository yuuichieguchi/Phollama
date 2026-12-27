#include "phollama/nvme_kv_store.hpp"
#include "phollama/disk_cache_guard.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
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

namespace {

constexpr uint64_t kVkvSectorBytes = static_cast<uint64_t>(kVkvDirectIoAlign);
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
    const size_t nb = (n + 31u) / 32u;
    for (size_t b = 0; b < nb; ++b) {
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

VkvRefreshDecision VkvWorkingSetTracker::plan_refresh(uint32_t seq_id,
                                                      uint32_t layer,
                                                      const std::vector<uint64_t>& selected_ids,
                                                      size_t max_resident_blocks) {
    VkvRefreshDecision dec;
    // Preserve score ordering when deduplicating and truncating to max_resident_blocks.
    std::vector<uint64_t> wanted;
    wanted.reserve(max_resident_blocks > 0 ? std::min(selected_ids.size(), max_resident_blocks)
                                         : selected_ids.size());
    std::unordered_set<uint64_t> wanted_set;
    wanted_set.reserve(selected_ids.size());
    std::vector<uint64_t> priority_ids;
    priority_ids.reserve(std::min(priority_top_k_, selected_ids.size()));
    for (uint64_t id : selected_ids) {
        if (!wanted_set.insert(id).second) continue;
        if (max_resident_blocks > 0 && wanted.size() >= max_resident_blocks) break;
        if (priority_ids.size() < priority_top_k_) {
            priority_ids.push_back(id);
        }
        wanted.push_back(id);
    }

    auto& st = slots_[make_key(seq_id, layer)];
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
        ++misses_;
        return dec;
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
        (top_priority_resident && coverage >= jaccard_threshold_ && st.age < max_age_steps_)) {
        dec.action = VkvRefreshAction::ReuseCached;
        ++st.age;
        ++hits_;
        return dec;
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
    ++misses_;
    return dec;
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
    if (cfg_.io_queue_depth == 0) cfg_.io_queue_depth = 16;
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
    std::lock_guard<std::mutex> lock(mu_);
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
    std::lock_guard<std::mutex> lock(mu_);
    VkvStoreStats out = stats_;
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
    std::lock_guard<std::mutex> lock(mu_);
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
    const std::wstring w_idx_path = utf8_to_wide(idx_path_);
    const std::wstring w_blk_path = utf8_to_wide(blk_path_);
    HANDLE hidx = CreateFileW(w_idx_path.c_str(), GENERIC_READ | GENERIC_WRITE, share_mode,
                              nullptr, disp, idx_flags, nullptr);
    if (hidx == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = "NvmeKvStore: CreateFileW failed for .kvidx";
        return false;
    }
    HANDLE hblk = CreateFileW(w_blk_path.c_str(), GENERIC_READ | GENERIC_WRITE, share_mode,
                              nullptr, disp, idx_flags | FILE_FLAG_NO_BUFFERING, nullptr);
    if (hblk != INVALID_HANDLE_VALUE) {
        bool probe_ok = false;
        if (had_manifest) {
            VkvAlignedBuffer probe;
            if (probe.resize_zero(static_cast<size_t>(kVkvSectorBytes))) {
                OVERLAPPED ov{};
                DWORD got = 0;
                if (ReadFile(hblk, probe.data(), static_cast<DWORD>(kVkvSectorBytes), &got, &ov) &&
                    got == static_cast<DWORD>(kVkvSectorBytes)) {
                    probe_ok = true;
                }
            }
        } else {
            OVERLAPPED ov{};
            DWORD put = 0;
            if (WriteFile(hblk, bhdr.data(), static_cast<DWORD>(kVkvSectorBytes), &put, &ov) &&
                put == static_cast<DWORD>(kVkvSectorBytes)) {
                probe_ok = true;
                blk_hdr_written = true;
            }
        }
        if (probe_ok) {
            blk_direct_io_ = true;
        } else {
            CloseHandle(hblk);
            hblk = INVALID_HANDLE_VALUE;
            blk_hdr_written = false;
        }
    }
    if (hblk == INVALID_HANDLE_VALUE) {
        hblk = CreateFileW(w_blk_path.c_str(), GENERIC_READ | GENERIC_WRITE, share_mode,
                           nullptr, disp, idx_flags, nullptr);
        blk_direct_io_ = false;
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

    if (had_manifest) {
        std::string merr;
        if (load_manifest(&merr)) {
            return true;
        }
        // Incompatible manifest: truncate and start fresh (Invariant I4).
        next_phys_id_ = 0;
        allocated_phys_blocks_ = 0;
        free_phys_count_ = 0;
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
        if (blk_handle_) {
            LARGE_INTEGER zero{};
            SetFilePointerEx(static_cast<HANDLE>(blk_handle_), zero, nullptr, FILE_BEGIN);
            SetEndOfFile(static_cast<HANDLE>(blk_handle_));
        }
        if (idx_handle_) {
            LARGE_INTEGER zero{};
            SetFilePointerEx(static_cast<HANDLE>(idx_handle_), zero, nullptr, FILE_BEGIN);
            SetEndOfFile(static_cast<HANDLE>(idx_handle_));
        }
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

void NvmeKvStore::close() {
    std::lock_guard<std::mutex> lock(mu_);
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
    if (!h) return false;
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        OVERLAPPED ov{};
        const uint64_t cur = offset + done;
        ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        DWORD got = 0;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 64ULL << 20));
        if (!ReadFile(h, out + done, chunk, &got, &ov) || got == 0) return false;
        done += got;
    }
    return true;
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
    if (!h) return false;
    const auto* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
        OVERLAPPED ov{};
        const uint64_t cur = offset + done;
        ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        DWORD put = 0;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 64ULL << 20));
        if (!WriteFile(h, in + done, chunk, &put, &ov) || put == 0) return false;
        done += put;
    }
    return true;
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
        struct io_uring ring{};
        const unsigned qd = static_cast<unsigned>(std::min<size_t>(cfg_.io_queue_depth, runs_off_len.size()));
        if (io_uring_queue_init(qd, &ring, 0) == 0) {
            bool all_ok = true;
            for (size_t base = 0; base < runs_off_len.size() && all_ok; base += qd) {
                const size_t cnt = std::min<size_t>(qd, runs_off_len.size() - base);
                for (size_t k = 0; k < cnt; ++k) {
                    const uint64_t len = runs_off_len[base + k].second;
                    if (len > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                        !out_bufs[base + k].resize(static_cast<size_t>(len))) {
                        all_ok = false;
                        break;
                    }
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                    if (!sqe) {
                        all_ok = false;
                        break;
                    }
                    io_uring_prep_read(sqe, blk_fd_, out_bufs[base + k].data(),
                                       static_cast<unsigned>(len),
                                       runs_off_len[base + k].first);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(base + k));
                }
                if (!all_ok) break;
                if (io_uring_submit(&ring) < 0) {
                    all_ok = false;
                    break;
                }
                for (size_t k = 0; k < cnt; ++k) {
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_wait_cqe(&ring, &cqe) < 0) {
                        all_ok = false;
                        break;
                    }
                    const size_t idx = static_cast<size_t>(io_uring_cqe_get_data64(cqe));
                    const int res = cqe->res;
                    io_uring_cqe_seen(&ring, cqe);
                    if (res != static_cast<int>(runs_off_len[idx].second)) {
                        all_ok = false;
                    }
                }
            }
            io_uring_queue_exit(&ring);
            if (all_ok) return true;
        }
    }
#endif

    // QD=16 parallel pread on macOS / POSIX / Windows (or single-run direct read).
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

#if defined(__APPLE__)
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
#else
    const size_t n_workers = std::min<size_t>(cfg_.io_queue_depth, runs_off_len.size());
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        workers.emplace_back([&]() {
            while (ok.load(std::memory_order_relaxed)) {
                const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= runs_off_len.size()) break;
                if (!pread_exact_locked(fd_arg, out_bufs[i].data(), out_bufs[i].size(), runs_off_len[i].first)) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }
    for (auto& t : workers) t.join();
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
        if (!check_runtime_disk_floor(cfg_.dir, blk_record_bytes_ + idx_record_bytes_)) {
            ++stats_.guard_blocked_writes;
            return false;
        }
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

    std::lock_guard<std::mutex> lock(mu_);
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
    std::lock_guard<std::mutex> lock(mu_);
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
    std::lock_guard<std::mutex> lock(mu_);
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
    std::lock_guard<std::mutex> lock(mu_);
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

void NvmeKvStore::drop_sequence(uint32_t seq_id) {
    std::lock_guard<std::mutex> lock(mu_);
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
        stats_.total_kv_bytes = is_open_ ? kVkvSectorBytes : 0;
        stats_.total_idx_bytes = is_open_ ? kVkvSectorBytes : 0;
#if defined(_WIN32)
        if (is_open_ && blk_handle_) {
            LARGE_INTEGER sz{};
            sz.QuadPart = static_cast<LONGLONG>(kVkvSectorBytes);
            SetFilePointerEx(static_cast<HANDLE>(blk_handle_), sz, nullptr, FILE_BEGIN);
            SetEndOfFile(static_cast<HANDLE>(blk_handle_));
        }
        if (is_open_ && idx_handle_) {
            LARGE_INTEGER sz{};
            sz.QuadPart = static_cast<LONGLONG>(kVkvSectorBytes);
            SetFilePointerEx(static_cast<HANDLE>(idx_handle_), sz, nullptr, FILE_BEGIN);
            SetEndOfFile(static_cast<HANDLE>(idx_handle_));
        }
#else
        if (is_open_ && blk_fd_ >= 0) (void)::ftruncate(blk_fd_, static_cast<off_t>(kVkvSectorBytes));
        if (is_open_ && idx_fd_ >= 0) (void)::ftruncate(idx_fd_, static_cast<off_t>(kVkvSectorBytes));
#endif
    }
}

void NvmeKvStore::clear_all() {
    std::lock_guard<std::mutex> lock(mu_);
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
    stats_.total_kv_bytes = is_open_ ? kVkvSectorBytes : 0;
    stats_.total_idx_bytes = is_open_ ? kVkvSectorBytes : 0;
#if defined(_WIN32)
    if (is_open_ && blk_handle_) {
        LARGE_INTEGER sz{};
        sz.QuadPart = static_cast<LONGLONG>(kVkvSectorBytes);
        SetFilePointerEx(static_cast<HANDLE>(blk_handle_), sz, nullptr, FILE_BEGIN);
        SetEndOfFile(static_cast<HANDLE>(blk_handle_));
    }
    if (is_open_ && idx_handle_) {
        LARGE_INTEGER sz{};
        sz.QuadPart = static_cast<LONGLONG>(kVkvSectorBytes);
        SetFilePointerEx(static_cast<HANDLE>(idx_handle_), sz, nullptr, FILE_BEGIN);
        SetEndOfFile(static_cast<HANDLE>(idx_handle_));
    }
#else
    if (is_open_ && blk_fd_ >= 0) (void)::ftruncate(blk_fd_, static_cast<off_t>(kVkvSectorBytes));
    if (is_open_ && idx_fd_ >= 0) (void)::ftruncate(idx_fd_, static_cast<off_t>(kVkvSectorBytes));
#endif
}

size_t NvmeKvStore::sequence_block_count(uint32_t seq_id, uint32_t layer) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_blocks_.find(LayerSeqKey{seq_id, layer});
    return (it == seq_blocks_.end()) ? 0u : it->second.size();
}

std::vector<uint64_t> NvmeKvStore::sequence_physical_blocks(uint32_t seq_id, uint32_t layer) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_blocks_.find(LayerSeqKey{seq_id, layer});
    return (it == seq_blocks_.end()) ? std::vector<uint64_t>{} : it->second;
}

bool NvmeKvStore::get_block_meta(uint64_t physical_id, VkvBlockMeta& out) const {
    std::lock_guard<std::mutex> lock(mu_);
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

    std::lock_guard<std::mutex> lock(mu_);
    if (!is_open_) return false;
    const uint64_t t0 = now_us();

    // Sort & deduplicate physical IDs for run coalescing (bridge gaps <= 4 blocks).
    std::vector<uint64_t> sorted = physical_ids;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    std::vector<PhysBlockRecord> metas;
    metas.reserve(sorted.size());
    for (uint64_t pid : sorted) {
        auto it = phys_table_.find(pid);
        if (it == phys_table_.end() || !it->second.alive) return false;
        metas.push_back(it->second);
    }

    struct Run {
        size_t m_start = 0;
        size_t m_end = 0;
        uint64_t pid_lo = 0;
        uint64_t pid_hi = 0;
    };
    std::vector<Run> runs;
    std::vector<std::pair<uint64_t, uint64_t>> off_lens;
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

    std::vector<VkvAlignedBuffer> bufs;
    if (!read_coalesced_bytes_locked(off_lens, bufs)) return false;

    out_blocks.reserve(metas.size());
    for (size_t r = 0; r < runs.size(); ++r) {
        const auto& run = runs[r];
        for (size_t m = run.m_start; m < run.m_end; ++m) {
            const uint64_t rel = metas[m].physical_id - run.pid_lo;
            const uint8_t* rec = bufs[r].data() + rel * blk_record_bytes_;
            VkvRawBlock rb;
            rb.physical_id = metas[m].physical_id;
            rb.layer = metas[m].layer;
            rb.start_pos = metas[m].start_pos;
            rb.n_valid = metas[m].n_valid;
            rb.token_pos = metas[m].token_pos;
            rb.k_bytes.assign(rec + sizeof(VkvBlkRecordHeader),
                              rec + sizeof(VkvBlkRecordHeader) + k_payload_bytes_);
            rb.v_bytes.assign(rec + sizeof(VkvBlkRecordHeader) + k_payload_bytes_,
                              rec + sizeof(VkvBlkRecordHeader) + k_payload_bytes_ + v_payload_bytes_);
            out_blocks.push_back(std::move(rb));
        }
    }

    stats_.pread_ops += runs.size();
    stats_.pread_blocks += metas.size();
    stats_.pread_us += (now_us() - t0);
    return true;
}

bool NvmeKvStore::read_blocks_f32(const std::vector<uint64_t>& physical_ids,
                                  std::vector<VkvDecodedBlock>& out_blocks) {
    out_blocks.clear();
    if (physical_ids.empty()) return true;

    std::lock_guard<std::mutex> lock(mu_);
    if (!is_open_) return false;
    const uint64_t t0 = now_us();

    std::vector<uint64_t> sorted = physical_ids;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    std::vector<PhysBlockRecord> metas;
    metas.reserve(sorted.size());
    for (uint64_t pid : sorted) {
        auto it = phys_table_.find(pid);
        if (it == phys_table_.end() || !it->second.alive) return false;
        metas.push_back(it->second);
    }

    struct Run {
        size_t m_start = 0;
        size_t m_end = 0;
        uint64_t pid_lo = 0;
        uint64_t pid_hi = 0;
    };
    std::vector<Run> runs;
    std::vector<std::pair<uint64_t, uint64_t>> off_lens;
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

    std::vector<VkvAlignedBuffer> bufs;
    if (!read_coalesced_bytes_locked(off_lens, bufs)) return false;

    out_blocks.reserve(metas.size());
    for (size_t r = 0; r < runs.size(); ++r) {
        const auto& run = runs[r];
        for (size_t m = run.m_start; m < run.m_end; ++m) {
            const uint64_t rel = metas[m].physical_id - run.pid_lo;
            const uint8_t* rec = bufs[r].data() + rel * blk_record_bytes_;
            VkvDecodedBlock db;
            if (!decode_payload_to_f32(rec, metas[m].layer, metas[m], db)) return false;
            out_blocks.push_back(std::move(db));
        }
    }

    stats_.pread_ops += runs.size();
    stats_.pread_blocks += metas.size();
    stats_.pread_us += (now_us() - t0);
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
                                  std::vector<float>& out_scores) {
    out_phys_ids.clear();
    out_scores.clear();
    if (!q_idx || n_idx_heads == 0 || n_tokens == 0 || top_k_blocks == 0 || cfg_.idx_dim == 0) {
        return true;
    }

    std::lock_guard<std::mutex> lock(mu_);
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

#if defined(__ARM_NEON)
    if (n_tokens == 1u && (idx_dim % 32u) == 0u && n_idx_heads <= 8u) {
        bool all_cached = true;
        for (size_t i = 0; i < n_avail; ++i) {
            if (pids[i] >= q8_cache_elems) {
                all_cached = false;
                break;
            }
        }
        if (all_cached) {
            std::vector<std::pair<float, uint64_t>> scored_neon(n_avail);
            const size_t n_sb = idx_dim / 32u;
            auto score_range = [&](size_t lo, size_t hi) {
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
                    scored_neon[i] = {sum_h * inv_sqrt_d, pid};
                }
            };

#if defined(__APPLE__)
            if (n_avail >= 4096u) {
                constexpr size_t kChunks = 8u;
                struct ScoreCtx {
                    decltype(score_range)* fn;
                    size_t n_avail;
                };
                ScoreCtx sctx{&score_range, n_avail};
                dispatch_apply_f(kChunks,
                                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                 &sctx,
                                 [](void* raw, size_t c) {
                                     auto* ctx = static_cast<ScoreCtx*>(raw);
                                     const size_t lo = (c * ctx->n_avail) / kChunks;
                                     const size_t hi = ((c + 1u) * ctx->n_avail) / kChunks;
                                     (*ctx->fn)(lo, hi);
                                 });
            } else {
                score_range(0u, n_avail);
            }
#else
            score_range(0u, n_avail);
#endif

            std::partial_sort(scored_neon.begin(),
                              scored_neon.begin() + static_cast<std::ptrdiff_t>(k),
                              scored_neon.end(), raw_desc);
            out_phys_ids.reserve(k);
            out_scores.reserve(k);
            for (size_t i = 0; i < k; ++i) {
                out_scores.push_back(scored_neon[i].first);
                out_phys_ids.push_back(scored_neon[i].second);
            }
            return true;
        }
    }
#endif

    // Multi-token path uses shift-invariant per-token peak normalization (sc - m_t)
    // so high-magnitude boilerplate queries cannot drown out needle queries.
    const size_t kChunk = (n_tokens == 1u) ? 4096u : 2048u;
    const size_t k_tok = std::clamp<size_t>(
        (static_cast<size_t>(top_k_blocks) * 4u) / std::max<size_t>(1u, n_tokens),
        16u, 64u);

    std::vector<std::pair<float, uint64_t>> scored;
    std::vector<std::vector<std::pair<float, uint64_t>>> per_tok_top;
    std::vector<std::pair<float, uint64_t>> global_best_raw;
    std::vector<float> chunk_best;
    if (n_tokens == 1u) {
        scored.reserve(n_avail);
    } else {
        per_tok_top.resize(n_tokens);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            per_tok_top[t].reserve(std::min(kChunk, n_avail) + k_tok);
        }
        global_best_raw.reserve(std::min(kChunk, n_avail) + k);
        chunk_best.resize(std::min(kChunk, n_avail));
    }

    std::vector<float> k_mat(std::min(kChunk, n_avail) * idx_dim);
    std::vector<float> scores_mat(static_cast<size_t>(M) * std::min(kChunk, n_avail));
    std::vector<uint8_t> irec(static_cast<size_t>(idx_record_bytes_));
    std::vector<uint8_t> chunk_buf;

    for (size_t base = 0; base < n_avail; base += kChunk) {
        const size_t cnt = std::min(kChunk, n_avail - base);
        bool all_cached = true;
        for (size_t i = 0; i < cnt; ++i) {
            if (pids[base + i] >= q8_cache_elems) { all_cached = false; break; }
        }
        if (all_cached) {
            for (size_t i = 0; i < cnt; ++i) {
                vkv_dequantize_q8_0(phys_qsa_q8_.data() + static_cast<size_t>(pids[base + i]) * q8_row_b,
                                    idx_dim, k_mat.data() + i * idx_dim);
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
        for (uint32_t m = 0; m < M; ++m) {
            const float* qv = q_idx + static_cast<size_t>(m) * idx_dim;
            float* out_row = scores_mat.data() + static_cast<size_t>(m) * cnt;
            for (size_t i = 0; i < cnt; ++i) {
                const float* kv = k_mat.data() + i * idx_dim;
                float dot = 0.0f;
                for (size_t d = 0; d < idx_dim; ++d) dot += qv[d] * kv[d];
                out_row[i] = dot;
            }
        }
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
            std::fill(chunk_best.begin(), chunk_best.begin() + static_cast<std::ptrdiff_t>(cnt),
                      -std::numeric_limits<float>::infinity());
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const size_t t_base = static_cast<size_t>(t) * n_idx_heads;
                auto& top_t = per_tok_top[t];
                for (size_t i = 0; i < cnt; ++i) {
                    float sum_h = 0.0f;
                    for (uint32_t h = 0; h < n_idx_heads; ++h) {
                        const float dot = scores_mat[(t_base + h) * cnt + i];
                        if (dot > 0.0f) sum_h += dot;
                    }
                    const float sc = sum_h * inv_sqrt_d;
                    if (sc > chunk_best[i]) chunk_best[i] = sc;
                    top_t.emplace_back(sc, pids[base + i]);
                }
                if (top_t.size() > k_tok) {
                    std::partial_sort(top_t.begin(),
                                      top_t.begin() + static_cast<std::ptrdiff_t>(k_tok),
                                      top_t.end(), raw_desc);
                    top_t.resize(k_tok);
                }
            }
            for (size_t i = 0; i < cnt; ++i) {
                global_best_raw.emplace_back(chunk_best[i], pids[base + i]);
            }
            if (global_best_raw.size() > k) {
                std::partial_sort(global_best_raw.begin(),
                                  global_best_raw.begin() + static_cast<std::ptrdiff_t>(k),
                                  global_best_raw.end(), raw_desc);
                global_best_raw.resize(k);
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
        const auto& top_t = per_tok_top[t];
        if (top_t.empty()) continue;
        float m_t = top_t[0].first;
        for (size_t j = 1; j < top_t.size(); ++j) {
            if (top_t[j].first > m_t) m_t = top_t[j].first;
        }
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

bool NvmeKvStore::read_qsa_pooled_keys(const std::vector<uint64_t>& physical_ids,
                                       std::vector<float>& out_flat_f32) const {
    out_flat_f32.clear();
    if (physical_ids.empty()) return true;
    std::lock_guard<std::mutex> lock(mu_);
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

    std::lock_guard<std::mutex> lock(mu_);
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
    std::lock_guard<std::mutex> lock(mu_);
    if (is_hit) ++stats_.refresh_hits;
    else ++stats_.refresh_misses;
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

} // namespace phollama
