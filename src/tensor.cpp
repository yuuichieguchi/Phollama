#include "phollama/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#if defined(PHOLLAMA_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PHOLLAMA_HAS_NEON 1
#else
#define PHOLLAMA_HAS_NEON 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define PHOLLAMA_HAS_AVX2 1
#else
#define PHOLLAMA_HAS_AVX2 0
#endif

namespace phollama {

uint16_t fp32_to_fp16_portable(float f) {
    // IEEE 754 binary32 -> binary16, round to nearest, ties to even.
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t biased = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (biased == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    }
    const int32_t exp = static_cast<int32_t>(biased) - 127 + 15;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);

    uint32_t shift = 13;
    uint32_t out = 0;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        shift = static_cast<uint32_t>(14 - exp);
    } else {
        out = static_cast<uint32_t>(exp) << 10;
    }
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rem = mant & ((1u << shift) - 1u);
    out += mant >> shift;
    // Adding (not OR-ing) lets mantissa rounding overflow carry cleanly into the exponent.
    if (rem > half || (rem == half && (out & 1u) != 0)) ++out;
    return static_cast<uint16_t>(sign | out);
}

uint16_t fp32_to_fp16(float f) {
#if PHOLLAMA_HAS_NEON
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    return fp32_to_fp16_portable(f);
#endif
}

float fp16_to_fp32(uint16_t h) {
#if PHOLLAMA_HAS_NEON
    __fp16 fh;
    std::memcpy(&fh, &h, sizeof(h));
    return static_cast<float>(fh);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

size_t dtype_row_bytes(DType dtype, size_t cols) {
    switch (dtype) {
        case DType::F32: return cols * sizeof(float);
        case DType::F16: return cols * sizeof(uint16_t);
        case DType::Q8_0:
            if (cols % Q8_BLOCK_SIZE != 0) {
                throw std::runtime_error("Q8_0 requires column count divisible by 32");
            }
            return (cols / Q8_BLOCK_SIZE) * sizeof(BlockQ8_0);
    }
    throw std::runtime_error("Unknown DType");
}

const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::Q8_0: return "q8_0";
    }
    return "unknown";
}

namespace {

inline void quantize_rows_q8_0_into(const float* src, size_t rows, size_t cols, BlockQ8_0* dst_all) {
    const size_t blocks_per_row = cols / Q8_BLOCK_SIZE;
    for (size_t r = 0; r < rows; ++r) {
        const float* row_src = src + r * cols;
        BlockQ8_0* row_dst = dst_all + r * blocks_per_row;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float* blk = row_src + b * Q8_BLOCK_SIZE;
#if PHOLLAMA_HAS_NEON
            float32x4_t v0 = vld1q_f32(blk + 0);
            float32x4_t v1 = vld1q_f32(blk + 4);
            float32x4_t v2 = vld1q_f32(blk + 8);
            float32x4_t v3 = vld1q_f32(blk + 12);
            float32x4_t v4 = vld1q_f32(blk + 16);
            float32x4_t v5 = vld1q_f32(blk + 20);
            float32x4_t v6 = vld1q_f32(blk + 24);
            float32x4_t v7 = vld1q_f32(blk + 28);

            float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            row_dst[b].d_fp16 = fp32_to_fp16(d);

            int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v0, id))),
                                         vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v1, id))));
            int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v2, id))),
                                         vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v3, id))));
            int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v4, id))),
                                         vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v5, id))));
            int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v6, id))),
                                         vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(v7, id))));

            int8x16_t b0 = vmaxq_s8(vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)), vdupq_n_s8(-127));
            int8x16_t b1 = vmaxq_s8(vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)), vdupq_n_s8(-127));
            vst1q_s8(row_dst[b].qs, b0);
            vst1q_s8(row_dst[b].qs + 16, b1);
#else
            float amax = 0.0f;
            for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
                amax = std::max(amax, std::fabs(blk[i]));
            }
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            row_dst[b].d_fp16 = fp32_to_fp16(d);
            for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
                int q = static_cast<int>(std::round(blk[i] * id));
                q = std::clamp(q, -127, 127);
                row_dst[b].qs[i] = static_cast<int8_t>(q);
            }
#endif
        }
    }
}

} // namespace

std::vector<uint8_t> encode_weights(const float* src, size_t rows, size_t cols, DType target_dtype) {
    size_t row_bytes = dtype_row_bytes(target_dtype, cols);
    std::vector<uint8_t> out(rows * row_bytes);
    if (target_dtype == DType::F32) {
        std::memcpy(out.data(), src, out.size());
        return out;
    }
    if (target_dtype == DType::F16) {
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        size_t total = rows * cols;
        size_t i = 0;
#if PHOLLAMA_HAS_NEON
        for (; i + 8 <= total; i += 8) {
            float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
            float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
            vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
        }
#endif
        for (; i < total; ++i) {
            dst[i] = fp32_to_fp16(src[i]);
        }
        return out;
    }
    if (target_dtype == DType::Q8_0) {
        quantize_rows_q8_0_into(src, rows, cols, reinterpret_cast<BlockQ8_0*>(out.data()));
        return out;
    }
    throw std::runtime_error("Unsupported target DType in encode_weights");
}

void decode_weight_row(const WeightView& w, size_t row, float* dst) {
    const uint8_t* row_ptr = w.data + row * dtype_row_bytes(w.dtype, w.cols);
    if (w.dtype == DType::F32) {
        std::memcpy(dst, row_ptr, w.cols * sizeof(float));
        return;
    }
    if (w.dtype == DType::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(row_ptr);
        size_t i = 0;
#if PHOLLAMA_HAS_NEON
        for (; i + 8 <= w.cols; i += 8) {
            float16x8_t hv = vreinterpretq_f16_u16(vld1q_u16(h + i));
            vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(hv)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(hv)));
        }
#endif
        for (; i < w.cols; ++i) {
            dst[i] = fp16_to_fp32(h[i]);
        }
        return;
    }
    if (w.dtype == DType::Q8_0) {
        size_t n_blocks = w.cols / Q8_BLOCK_SIZE;
        const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
        for (size_t b = 0; b < n_blocks; ++b) {
            const float d = fp16_to_fp32(blocks[b].d_fp16);
            float* out_b = dst + b * Q8_BLOCK_SIZE;
#if PHOLLAMA_HAS_NEON
            float32x4_t vd = vdupq_n_f32(d);
            int8x16_t q0 = vld1q_s8(blocks[b].qs);
            int8x16_t q1 = vld1q_s8(blocks[b].qs + 16);
            int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
            int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
            int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
            int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
            vst1q_f32(out_b + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vd));
            vst1q_f32(out_b + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
            vst1q_f32(out_b + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vd));
            vst1q_f32(out_b + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
            vst1q_f32(out_b + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))), vd));
            vst1q_f32(out_b + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
            vst1q_f32(out_b + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))), vd));
            vst1q_f32(out_b + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
#else
            for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
                out_b[i] = d * static_cast<float>(blocks[b].qs[i]);
            }
#endif
        }
        return;
    }
}

float dot_f32_fast(const float* a, const float* b, size_t k) {
#if PHOLLAMA_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 16 <= k; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= k; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; i < k; ++i) sum += a[i] * b[i];
    return sum;
#elif PHOLLAMA_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= k; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < k; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < k; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

void axpy_f32_fast(float alpha, const float* x, float* y, size_t k) {
    size_t i = 0;
#if PHOLLAMA_HAS_NEON
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 16 <= k; i += 16) {
        vst1q_f32(y + i,      vfmaq_f32(vld1q_f32(y + i),      vld1q_f32(x + i),      va));
        vst1q_f32(y + i + 4,  vfmaq_f32(vld1q_f32(y + i + 4),  vld1q_f32(x + i + 4),  va));
        vst1q_f32(y + i + 8,  vfmaq_f32(vld1q_f32(y + i + 8),  vld1q_f32(x + i + 8),  va));
        vst1q_f32(y + i + 12, vfmaq_f32(vld1q_f32(y + i + 12), vld1q_f32(x + i + 12), va));
    }
    for (; i + 4 <= k; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), va));
    }
#elif PHOLLAMA_HAS_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= k; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_mul_ps(_mm256_loadu_ps(x + i), va)));
    }
#endif
    for (; i < k; ++i) {
        y[i] += alpha * x[i];
    }
}

void add_inplace_f32_fast(float* dst, const float* src, size_t k) {
    size_t i = 0;
#if PHOLLAMA_HAS_NEON
    for (; i + 16 <= k; i += 16) {
        vst1q_f32(dst + i,      vaddq_f32(vld1q_f32(dst + i),      vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4,  vaddq_f32(vld1q_f32(dst + i + 4),  vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8,  vaddq_f32(vld1q_f32(dst + i + 8),  vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
    }
    for (; i + 4 <= k; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#elif PHOLLAMA_HAS_AVX2
    for (; i + 8 <= k; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
#endif
    for (; i < k; ++i) {
        dst[i] += src[i];
    }
}

namespace {

float dot_f16_f32(const uint16_t* w, const float* x, size_t k) {
#if PHOLLAMA_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        float16x8_t wh = vreinterpretq_f16_u16(vld1q_u16(w + i));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(wh)), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(wh)), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < k; ++i) sum += fp16_to_fp32(w[i]) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < k; ++i) sum += fp16_to_fp32(w[i]) * x[i];
    return sum;
#endif
}

inline int32_t dot_i8x32(const int8_t* wq, const int8_t* xq) {
#if PHOLLAMA_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    int8x16_t w0 = vld1q_s8(wq);
    int8x16_t w1 = vld1q_s8(wq + 16);
    int8x16_t x0 = vld1q_s8(xq);
    int8x16_t x1 = vld1q_s8(xq + 16);
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
    acc = vdotq_s32(acc, w1, x1);
    return vaddvq_s32(acc);
#elif PHOLLAMA_HAS_NEON
    int8x16_t w0 = vld1q_s8(wq);
    int8x16_t w1 = vld1q_s8(wq + 16);
    int8x16_t x0 = vld1q_s8(xq);
    int8x16_t x1 = vld1q_s8(xq + 16);
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#else
    int32_t isum = 0;
    for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
        isum += static_cast<int32_t>(wq[i]) * static_cast<int32_t>(xq[i]);
    }
    return isum;
#endif
}

float dot_q8_0_q8_0(const BlockQ8_0* wb, const BlockQ8_0* xb, size_t n_blocks) {
    float sum = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float scale = fp16_to_fp32(wb[b].d_fp16) * fp16_to_fp32(xb[b].d_fp16);
        sum += scale * static_cast<float>(dot_i8x32(wb[b].qs, xb[b].qs));
    }
    return sum;
}

// 4-row register-blocked F32 GEMV: loads activation vector x once for 4 weight rows
void gemv_f32_rows(const float* xm, const float* wf, size_t K, const float* bias, float* ym, size_t n0, size_t n1) {
    size_t n = n0;
#if PHOLLAMA_HAS_NEON
    for (; n + 4 <= n1; n += 4) {
        const float* w0 = wf + (n + 0) * K;
        const float* w1 = wf + (n + 1) * K;
        const float* w2 = wf + (n + 2) * K;
        const float* w3 = wf + (n + 3) * K;
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 8 <= K; i += 8) {
            float32x4_t x0 = vld1q_f32(xm + i);
            float32x4_t x1 = vld1q_f32(xm + i + 4);
            a00 = vfmaq_f32(a00, vld1q_f32(w0 + i), x0); a01 = vfmaq_f32(a01, vld1q_f32(w0 + i + 4), x1);
            a10 = vfmaq_f32(a10, vld1q_f32(w1 + i), x0); a11 = vfmaq_f32(a11, vld1q_f32(w1 + i + 4), x1);
            a20 = vfmaq_f32(a20, vld1q_f32(w2 + i), x0); a21 = vfmaq_f32(a21, vld1q_f32(w2 + i + 4), x1);
            a30 = vfmaq_f32(a30, vld1q_f32(w3 + i), x0); a31 = vfmaq_f32(a31, vld1q_f32(w3 + i + 4), x1);
        }
        float s0 = vaddvq_f32(vaddq_f32(a00, a01));
        float s1 = vaddvq_f32(vaddq_f32(a10, a11));
        float s2 = vaddvq_f32(vaddq_f32(a20, a21));
        float s3 = vaddvq_f32(vaddq_f32(a30, a31));
        for (; i < K; ++i) {
            const float xv = xm[i];
            s0 += w0[i] * xv;
            s1 += w1[i] * xv;
            s2 += w2[i] * xv;
            s3 += w3[i] * xv;
        }
        ym[n + 0] = s0 + (bias ? bias[n + 0] : 0.0f);
        ym[n + 1] = s1 + (bias ? bias[n + 1] : 0.0f);
        ym[n + 2] = s2 + (bias ? bias[n + 2] : 0.0f);
        ym[n + 3] = s3 + (bias ? bias[n + 3] : 0.0f);
    }
#endif
    for (; n < n1; ++n) {
        ym[n] = dot_f32_fast(xm, wf + n * K, K) + (bias ? bias[n] : 0.0f);
    }
}

// 4-row register-blocked F16 GEMV
void gemv_f16_rows(const float* xm, const uint16_t* wh, size_t K, const float* bias, float* ym, size_t n0, size_t n1) {
    size_t n = n0;
#if PHOLLAMA_HAS_NEON
    for (; n + 4 <= n1; n += 4) {
        const uint16_t* w0 = wh + (n + 0) * K;
        const uint16_t* w1 = wh + (n + 1) * K;
        const uint16_t* w2 = wh + (n + 2) * K;
        const uint16_t* w3 = wh + (n + 3) * K;
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 8 <= K; i += 8) {
            float32x4_t x0 = vld1q_f32(xm + i);
            float32x4_t x1 = vld1q_f32(xm + i + 4);
            float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(w0 + i));
            float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(w1 + i));
            float16x8_t h2 = vreinterpretq_f16_u16(vld1q_u16(w2 + i));
            float16x8_t h3 = vreinterpretq_f16_u16(vld1q_u16(w3 + i));
            a00 = vfmaq_f32(a00, vcvt_f32_f16(vget_low_f16(h0)), x0); a01 = vfmaq_f32(a01, vcvt_f32_f16(vget_high_f16(h0)), x1);
            a10 = vfmaq_f32(a10, vcvt_f32_f16(vget_low_f16(h1)), x0); a11 = vfmaq_f32(a11, vcvt_f32_f16(vget_high_f16(h1)), x1);
            a20 = vfmaq_f32(a20, vcvt_f32_f16(vget_low_f16(h2)), x0); a21 = vfmaq_f32(a21, vcvt_f32_f16(vget_high_f16(h2)), x1);
            a30 = vfmaq_f32(a30, vcvt_f32_f16(vget_low_f16(h3)), x0); a31 = vfmaq_f32(a31, vcvt_f32_f16(vget_high_f16(h3)), x1);
        }
        float s0 = vaddvq_f32(vaddq_f32(a00, a01));
        float s1 = vaddvq_f32(vaddq_f32(a10, a11));
        float s2 = vaddvq_f32(vaddq_f32(a20, a21));
        float s3 = vaddvq_f32(vaddq_f32(a30, a31));
        for (; i < K; ++i) {
            const float xv = xm[i];
            s0 += fp16_to_fp32(w0[i]) * xv;
            s1 += fp16_to_fp32(w1[i]) * xv;
            s2 += fp16_to_fp32(w2[i]) * xv;
            s3 += fp16_to_fp32(w3[i]) * xv;
        }
        ym[n + 0] = s0 + (bias ? bias[n + 0] : 0.0f);
        ym[n + 1] = s1 + (bias ? bias[n + 1] : 0.0f);
        ym[n + 2] = s2 + (bias ? bias[n + 2] : 0.0f);
        ym[n + 3] = s3 + (bias ? bias[n + 3] : 0.0f);
    }
#endif
    for (; n < n1; ++n) {
        ym[n] = dot_f16_f32(wh + n * K, xm, K) + (bias ? bias[n] : 0.0f);
    }
}

// 4-row register-blocked Q8_0 GEMV
void gemv_q8_0_rows(const BlockQ8_0* xb, const uint8_t* w_base, size_t n_blocks, size_t row_bytes,
                    const float* bias, float* ym, size_t n0, size_t n1) {
    size_t n = n0;
#if PHOLLAMA_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    for (; n + 4 <= n1; n += 4) {
        const auto* w0 = reinterpret_cast<const BlockQ8_0*>(w_base + (n + 0) * row_bytes);
        const auto* w1 = reinterpret_cast<const BlockQ8_0*>(w_base + (n + 1) * row_bytes);
        const auto* w2 = reinterpret_cast<const BlockQ8_0*>(w_base + (n + 2) * row_bytes);
        const auto* w3 = reinterpret_cast<const BlockQ8_0*>(w_base + (n + 3) * row_bytes);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            const float dx = fp16_to_fp32(xb[b].d_fp16);
            int8x16_t x0 = vld1q_s8(xb[b].qs);
            int8x16_t x1 = vld1q_s8(xb[b].qs + 16);

            int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0[b].qs), x0), vld1q_s8(w0[b].qs + 16), x1);
            int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1[b].qs), x0), vld1q_s8(w1[b].qs + 16), x1);
            int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2[b].qs), x0), vld1q_s8(w2[b].qs + 16), x1);
            int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3[b].qs), x0), vld1q_s8(w3[b].qs + 16), x1);

            s0 += (fp16_to_fp32(w0[b].d_fp16) * dx) * static_cast<float>(vaddvq_s32(i0));
            s1 += (fp16_to_fp32(w1[b].d_fp16) * dx) * static_cast<float>(vaddvq_s32(i1));
            s2 += (fp16_to_fp32(w2[b].d_fp16) * dx) * static_cast<float>(vaddvq_s32(i2));
            s3 += (fp16_to_fp32(w3[b].d_fp16) * dx) * static_cast<float>(vaddvq_s32(i3));
        }
        ym[n + 0] = s0 + (bias ? bias[n + 0] : 0.0f);
        ym[n + 1] = s1 + (bias ? bias[n + 1] : 0.0f);
        ym[n + 2] = s2 + (bias ? bias[n + 2] : 0.0f);
        ym[n + 3] = s3 + (bias ? bias[n + 3] : 0.0f);
    }
#endif
    for (; n < n1; ++n) {
        const auto* w_blk = reinterpret_cast<const BlockQ8_0*>(w_base + n * row_bytes);
        ym[n] = dot_q8_0_q8_0(w_blk, xb, n_blocks) + (bias ? bias[n] : 0.0f);
    }
}

template <typename Fn>
void maybe_parallel_rows(size_t N, size_t ops_estimate, Fn&& fn) {
    if (ops_estimate >= 524288ULL && N >= 64) {
        unsigned hw = std::thread::hardware_concurrency();
        size_t n_thr = std::min<size_t>({static_cast<size_t>(hw > 0 ? hw : 4u), 8ULL, N / 16ULL});
        if (n_thr > 1) {
            std::vector<std::thread> pool;
            pool.reserve(n_thr - 1);
            size_t chunk = ((N + n_thr - 1) / n_thr + 3) & ~size_t(3);
            for (size_t t = 1; t < n_thr; ++t) {
                size_t n0 = t * chunk;
                size_t n1 = std::min(N, n0 + chunk);
                if (n0 < n1) {
                    pool.emplace_back([=, &fn]() { fn(n0, n1); });
                }
            }
            fn(0, std::min(N, chunk));
            for (auto& th : pool) th.join();
            return;
        }
    }
    fn(0, N);
}

} // namespace

void linear_forward(const float* x, size_t M, size_t K, const WeightView& w, const float* bias, float* y) {
    if (w.cols != K) {
        throw std::runtime_error("linear_forward dimension mismatch: K=" + std::to_string(K) +
                                 " vs w.cols=" + std::to_string(w.cols));
    }
    const size_t N = w.rows;
    if (M == 0 || N == 0) return;

    if (w.dtype == DType::F32) {
        const auto* wf = reinterpret_cast<const float*>(w.data);
#if defined(PHOLLAMA_USE_ACCELERATE)
        if (M >= 2 || (M == 1 && N * K >= 32768)) {
            if (M == 1) {
                cblas_sgemv(CblasRowMajor, CblasNoTrans,
                            static_cast<int>(N), static_cast<int>(K),
                            1.0f, wf, static_cast<int>(K), x, 1,
                            0.0f, y, 1);
            } else {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                            1.0f, x, static_cast<int>(K), wf, static_cast<int>(K),
                            0.0f, y, static_cast<int>(N));
            }
            if (bias != nullptr) {
                for (size_t m = 0; m < M; ++m) {
                    add_inplace_f32_fast(y + m * N, bias, N);
                }
            }
            return;
        }
#endif
        maybe_parallel_rows(N, M * N * K, [&](size_t n0, size_t n1) {
            for (size_t m = 0; m < M; ++m) {
                gemv_f32_rows(x + m * K, wf, K, bias, y + m * N, n0, n1);
            }
        });
        return;
    }

    if (w.dtype == DType::F16) {
        const auto* wh = reinterpret_cast<const uint16_t*>(w.data);
        maybe_parallel_rows(N, M * N * K, [&](size_t n0, size_t n1) {
            for (size_t m = 0; m < M; ++m) {
                gemv_f16_rows(x + m * K, wh, K, bias, y + m * N, n0, n1);
            }
        });
        return;
    }

    if (w.dtype == DType::Q8_0) {
        const size_t n_blocks = K / Q8_BLOCK_SIZE;
        const size_t total_blocks = M * n_blocks;
        const size_t row_bytes = n_blocks * sizeof(BlockQ8_0);

        BlockQ8_0 stack_q8[256];
        static thread_local std::vector<BlockQ8_0> tls_q8;
        BlockQ8_0* x_q8_ptr = stack_q8;
        if (total_blocks > 256) {
            if (tls_q8.size() < total_blocks) {
                tls_q8.resize(total_blocks);
            }
            x_q8_ptr = tls_q8.data();
        }
        quantize_rows_q8_0_into(x, M, K, x_q8_ptr);

        maybe_parallel_rows(N, M * N * K, [&](size_t n0, size_t n1) {
            for (size_t m = 0; m < M; ++m) {
                gemv_q8_0_rows(x_q8_ptr + m * n_blocks, w.data, n_blocks, row_bytes, bias, y + m * N, n0, n1);
            }
        });
        return;
    }

    throw std::runtime_error("Unsupported WeightView dtype");
}

void rmsnorm_forward(const float* x, const float* weight, size_t M, size_t D, float eps, float* y) {
    const float inv_d = 1.0f / static_cast<float>(D);
    for (size_t m = 0; m < M; ++m) {
        const float* xm = x + m * D;
        float* ym = y + m * D;
        const float ss = dot_f32_fast(xm, xm, D) * inv_d;
        const float inv_rms = 1.0f / std::sqrt(ss + eps);
        size_t i = 0;
#if PHOLLAMA_HAS_NEON
        float32x4_t vr = vdupq_n_f32(inv_rms);
        for (; i + 8 <= D; i += 8) {
            vst1q_f32(ym + i,     vmulq_f32(vmulq_f32(vld1q_f32(xm + i),     vr), vld1q_f32(weight + i)));
            vst1q_f32(ym + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(xm + i + 4), vr), vld1q_f32(weight + i + 4)));
        }
        for (; i + 4 <= D; i += 4) {
            vst1q_f32(ym + i, vmulq_f32(vmulq_f32(vld1q_f32(xm + i), vr), vld1q_f32(weight + i)));
        }
#endif
        for (; i < D; ++i) {
            ym[i] = (xm[i] * inv_rms) * weight[i];
        }
    }
}

void rope_inplace_precomputed(float* x, size_t seq_len, size_t n_heads, size_t head_dim,
                              const float* cos_rows, const float* sin_rows) {
    const size_t half = head_dim / 2;
    for (size_t s = 0; s < seq_len; ++s) {
        const float* cos_s = cos_rows + s * half;
        const float* sin_s = sin_rows + s * half;
        for (size_t h = 0; h < n_heads; ++h) {
            float* hp = x + (s * n_heads + h) * head_dim;
            size_t i = 0;
#if PHOLLAMA_HAS_NEON
            for (; i + 4 <= half; i += 4) {
                float32x4_t x0 = vld1q_f32(hp + i);
                float32x4_t x1 = vld1q_f32(hp + i + half);
                float32x4_t c  = vld1q_f32(cos_s + i);
                float32x4_t sn = vld1q_f32(sin_s + i);
                vst1q_f32(hp + i,        vfmsq_f32(vmulq_f32(x0, c), x1, sn));
                vst1q_f32(hp + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, sn));
            }
#endif
            for (; i < half; ++i) {
                const float x0 = hp[i];
                const float x1 = hp[i + half];
                const float c = cos_s[i];
                const float sn = sin_s[i];
                hp[i] = x0 * c - x1 * sn;
                hp[i + half] = x0 * sn + x1 * c;
            }
        }
    }
}

void rope_inplace(float* x, size_t seq_len, size_t n_heads, size_t head_dim,
                  size_t start_pos, float rope_theta, float rope_scale) {
    if (seq_len == 0 || head_dim < 2) return;
    const size_t half = head_dim / 2;
    const float inv_scale = (rope_scale > 0.0f) ? (1.0f / rope_scale) : 1.0f;

    float freq_stack[256];
    std::vector<float> freq_heap;
    float* freqs = freq_stack;
    if (half > 256) {
        freq_heap.resize(half);
        freqs = freq_heap.data();
    }
    for (size_t i = 0; i < half; ++i) {
        freqs[i] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    }

    float cs_stack[512];
    std::vector<float> cs_heap;
    float* cos_s = cs_stack;
    float* sin_s = cs_stack + 256;
    if (half > 256) {
        cs_heap.resize(2 * half);
        cos_s = cs_heap.data();
        sin_s = cs_heap.data() + half;
    }

    for (size_t s = 0; s < seq_len; ++s) {
        const float pos = static_cast<float>(start_pos + s) * inv_scale;
        for (size_t i = 0; i < half; ++i) {
            const float angle = pos * freqs[i];
            cos_s[i] = std::cos(angle);
            sin_s[i] = std::sin(angle);
        }
        rope_inplace_precomputed(x + s * n_heads * head_dim, 1, n_heads, head_dim, cos_s, sin_s);
    }
}

void swiglu_forward(const float* gate, const float* up, size_t count, float* out) {
    for (size_t i = 0; i < count; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void softmax_inplace(float* x, size_t len) {
    if (len == 0) return;
    float max_v = x[0];
    size_t i = 1;
#if PHOLLAMA_HAS_NEON
    if (len >= 8) {
        float32x4_t vmax = vld1q_f32(x);
        i = 4;
        for (; i + 4 <= len; i += 4) {
            vmax = vmaxq_f32(vmax, vld1q_f32(x + i));
        }
        max_v = vmaxvq_f32(vmax);
    }
#endif
    for (; i < len; ++i) {
        if (x[i] > max_v) max_v = x[i];
    }
    float sum = 0.0f;
    for (size_t j = 0; j < len; ++j) {
        x[j] = std::exp(x[j] - max_v);
        sum += x[j];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    size_t j = 0;
#if PHOLLAMA_HAS_NEON
    float32x4_t vinv = vdupq_n_f32(inv);
    for (; j + 4 <= len; j += 4) {
        vst1q_f32(x + j, vmulq_f32(vld1q_f32(x + j), vinv));
    }
#endif
    for (; j < len; ++j) {
        x[j] *= inv;
    }
}

float cosine_similarity(const float* a, const float* b, size_t D) {
    float dot = dot_f32_fast(a, b, D);
    float na = std::sqrt(dot_f32_fast(a, a, D));
    float nb = std::sqrt(dot_f32_fast(b, b, D));
    if (na == 0.0f || nb == 0.0f) return 0.0f;
    return dot / (na * nb);
}

} // namespace phollama
