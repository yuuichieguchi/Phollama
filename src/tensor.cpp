#include "phollama/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(PHOLLAMA_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace phollama {

uint16_t fp32_to_fp16(float f) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp == 0xFF - 127 + 15) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    } else if (exp > 30) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

float fp16_to_fp32(uint16_t h) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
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
        for (size_t i = 0; i < total; ++i) {
            dst[i] = fp32_to_fp16(src[i]);
        }
        return out;
    }
    if (target_dtype == DType::Q8_0) {
        size_t blocks_per_row = cols / Q8_BLOCK_SIZE;
        for (size_t r = 0; r < rows; ++r) {
            const float* row_src = src + r * cols;
            auto* row_dst = reinterpret_cast<BlockQ8_0*>(out.data() + r * row_bytes);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* blk = row_src + b * Q8_BLOCK_SIZE;
                float amax = 0.0f;
                for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    amax = std::max(amax, std::fabs(blk[i]));
                }
                float d = amax / 127.0f;
                float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                row_dst[b].d_fp16 = fp32_to_fp16(d);
                for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    int q = static_cast<int>(std::round(blk[i] * id));
                    q = std::clamp(q, -127, 127);
                    row_dst[b].qs[i] = static_cast<int8_t>(q);
                }
            }
        }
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
        for (size_t i = 0; i < w.cols; ++i) {
            dst[i] = fp16_to_fp32(h[i]);
        }
        return;
    }
    if (w.dtype == DType::Q8_0) {
        size_t n_blocks = w.cols / Q8_BLOCK_SIZE;
        const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
        for (size_t b = 0; b < n_blocks; ++b) {
            float d = fp16_to_fp32(blocks[b].d_fp16);
            for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
                dst[b * Q8_BLOCK_SIZE + i] = d * static_cast<float>(blocks[b].qs[i]);
            }
        }
        return;
    }
}

namespace {

float dot_f32(const float* a, const float* b, size_t k) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < k; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < k; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

float dot_f16_f32(const uint16_t* w, const float* x, size_t k) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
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

float dot_q8_0_q8_0(const BlockQ8_0* wb, const BlockQ8_0* xb, size_t n_blocks) {
    float sum = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        float scale = fp16_to_fp32(wb[b].d_fp16) * fp16_to_fp32(xb[b].d_fp16);
#if defined(__ARM_NEON) || defined(__ARM_NEON__) && defined(__ARM_FEATURE_DOTPROD)
        int8x16_t w0 = vld1q_s8(wb[b].qs);
        int8x16_t w1 = vld1q_s8(wb[b].qs + 16);
        int8x16_t x0 = vld1q_s8(xb[b].qs);
        int8x16_t x1 = vld1q_s8(xb[b].qs + 16);
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
        acc = vdotq_s32(acc, w1, x1);
        int32_t isum = vaddvq_s32(acc);
        sum += scale * static_cast<float>(isum);
#else
        int32_t isum = 0;
        for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
            isum += static_cast<int32_t>(wb[b].qs[i]) * static_cast<int32_t>(xb[b].qs[i]);
        }
        sum += scale * static_cast<float>(isum);
#endif
    }
    return sum;
}

} // namespace

void linear_forward(const float* x, size_t M, size_t K, const WeightView& w, const float* bias, float* y) {
    if (w.cols != K) {
        throw std::runtime_error("linear_forward dimension mismatch: K=" + std::to_string(K) +
                                 " vs w.cols=" + std::to_string(w.cols));
    }
    const size_t N = w.rows;

    if (w.dtype == DType::F32) {
        const auto* wf = reinterpret_cast<const float*>(w.data);
#if defined(PHOLLAMA_USE_ACCELERATE)
        if (M >= 2) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                        1.0f, x, static_cast<int>(K), wf, static_cast<int>(K),
                        0.0f, y, static_cast<int>(N));
            if (bias != nullptr) {
                for (size_t m = 0; m < M; ++m) {
                    float* ym = y + m * N;
                    for (size_t n = 0; n < N; ++n) ym[n] += bias[n];
                }
            }
            return;
        }
#endif
        for (size_t m = 0; m < M; ++m) {
            const float* xm = x + m * K;
            float* ym = y + m * N;
            for (size_t n = 0; n < N; ++n) {
                ym[n] = dot_f32(xm, wf + n * K, K) + (bias ? bias[n] : 0.0f);
            }
        }
        return;
    }

    if (w.dtype == DType::F16) {
        size_t row_u16 = K;
        const auto* wh = reinterpret_cast<const uint16_t*>(w.data);
        for (size_t m = 0; m < M; ++m) {
            const float* xm = x + m * K;
            float* ym = y + m * N;
            for (size_t n = 0; n < N; ++n) {
                ym[n] = dot_f16_f32(wh + n * row_u16, xm, K) + (bias ? bias[n] : 0.0f);
            }
        }
        return;
    }

    if (w.dtype == DType::Q8_0) {
        // Quantize activations x [M, K] into Q8_0 on the fly for fast integer dot products
        std::vector<uint8_t> x_q8 = encode_weights(x, M, K, DType::Q8_0);
        size_t n_blocks = K / Q8_BLOCK_SIZE;
        size_t row_bytes = n_blocks * sizeof(BlockQ8_0);
        for (size_t m = 0; m < M; ++m) {
            const auto* x_blk = reinterpret_cast<const BlockQ8_0*>(x_q8.data() + m * row_bytes);
            float* ym = y + m * N;
            for (size_t n = 0; n < N; ++n) {
                const auto* w_blk = reinterpret_cast<const BlockQ8_0*>(w.data + n * row_bytes);
                ym[n] = dot_q8_0_q8_0(w_blk, x_blk, n_blocks) + (bias ? bias[n] : 0.0f);
            }
        }
        return;
    }

    throw std::runtime_error("Unsupported WeightView dtype");
}

void rmsnorm_forward(const float* x, const float* weight, size_t M, size_t D, float eps, float* y) {
    for (size_t m = 0; m < M; ++m) {
        const float* xm = x + m * D;
        float* ym = y + m * D;
        float ss = dot_f32(xm, xm, D) / static_cast<float>(D);
        float inv_rms = 1.0f / std::sqrt(ss + eps);
        for (size_t i = 0; i < D; ++i) {
            ym[i] = (xm[i] * inv_rms) * weight[i];
        }
    }
}

void rope_inplace(float* x, size_t seq_len, size_t n_heads, size_t head_dim,
                  size_t start_pos, float rope_theta, float rope_scale) {
    size_t half = head_dim / 2;
    float inv_scale = (rope_scale > 0.0f) ? (1.0f / rope_scale) : 1.0f;
    for (size_t s = 0; s < seq_len; ++s) {
        float pos = static_cast<float>(start_pos + s) * inv_scale;
        for (size_t i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            float angle = pos * freq;
            float cos_a = std::cos(angle);
            float sin_a = std::sin(angle);
            for (size_t h = 0; h < n_heads; ++h) {
                float* head_ptr = x + (s * n_heads + h) * head_dim;
                float x0 = head_ptr[i];
                float x1 = head_ptr[i + half];
                head_ptr[i] = x0 * cos_a - x1 * sin_a;
                head_ptr[i + half] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

void swiglu_forward(const float* gate, const float* up, size_t count, float* out) {
    for (size_t i = 0; i < count; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void softmax_inplace(float* x, size_t len) {
    if (len == 0) return;
    float max_v = x[0];
    for (size_t i = 1; i < len; ++i) {
        if (x[i] > max_v) max_v = x[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        x[i] = std::exp(x[i] - max_v);
        sum += x[i];
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0; i < len; ++i) {
        x[i] *= inv;
    }
}

float cosine_similarity(const float* a, const float* b, size_t D) {
    float dot = dot_f32(a, b, D);
    float na = std::sqrt(dot_f32(a, a, D));
    float nb = std::sqrt(dot_f32(b, b, D));
    if (na == 0.0f || nb == 0.0f) return 0.0f;
    return dot / (na * nb);
}

} // namespace phollama
