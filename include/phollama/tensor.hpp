#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace phollama {

enum class DType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2, // 32-element symmetric int8 block quantization (GGML-style)
};

constexpr size_t Q8_BLOCK_SIZE = 32;

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d_fp16;          // FP16 scale factor
    int8_t qs[Q8_BLOCK_SIZE]; // quantized int8 values
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

uint16_t fp32_to_fp16(float f);
uint16_t fp32_to_fp16_portable(float f);
float fp16_to_fp32(uint16_t h);

size_t dtype_row_bytes(DType dtype, size_t cols);
const char* dtype_name(DType dtype);

// Non-owning view into mmap'd or owned weight buffer [rows, cols]
struct WeightView {
    const uint8_t* data = nullptr;
    size_t rows = 0; // out_features
    size_t cols = 0; // in_features
    DType dtype = DType::F32;

    size_t byte_size() const { return rows * dtype_row_bytes(dtype, cols); }
    bool valid() const { return data != nullptr && rows > 0 && cols > 0; }
};

// Quantize / convert contiguous float32 [rows * cols] into target dtype bytes
std::vector<uint8_t> encode_weights(const float* src, size_t rows, size_t cols, DType target_dtype);

// Dequantize one row `r` into `dst` [cols]
void decode_weight_row(const WeightView& w, size_t row, float* dst);

// Fast SIMD vector primitives
float dot_f32_fast(const float* a, const float* b, size_t k);
void axpy_f32_fast(float alpha, const float* x, float* y, size_t k);
void add_inplace_f32_fast(float* dst, const float* src, size_t k);

// Compute Y = X * W^T (+ optional bias)
// X: [M, K] row-major float32
// W: [N, K] row-major in F32, F16, or Q8_0
// Y: [M, N] row-major float32
void linear_forward(const float* x, size_t M, size_t K, const WeightView& w, const float* bias, float* y);

// RMSNorm: y[i] = (x[i] / rms(x)) * weight[i] for each row in [M, D]
void rmsnorm_forward(const float* x, const float* weight, size_t M, size_t D, float eps, float* y);

// Apply Rotary Position Embedding (RoPE) in-place on [seq_len, n_heads, head_dim]
// `start_pos` is the starting causal position for row 0; effective position is (start_pos + s) / rope_scale.
void rope_inplace(float* x, size_t seq_len, size_t n_heads, size_t head_dim,
                  size_t start_pos, float rope_theta, float rope_scale = 1.0f);

// Apply precomputed RoPE cos/sin table ([seq_len, head_dim / 2] starting at start_pos) in-place
void rope_inplace_precomputed(float* x, size_t seq_len, size_t n_heads, size_t head_dim,
                              const float* cos_rows, const float* sin_rows);

// SwiGLU: out[i] = silu(gate[i]) * up[i]
void swiglu_forward(const float* gate, const float* up, size_t count, float* out);

// Numerically stable row-wise softmax in-place
void softmax_inplace(float* x, size_t len);

// Cosine similarity between two vectors of length D
float cosine_similarity(const float* a, const float* b, size_t D);

} // namespace phollama
