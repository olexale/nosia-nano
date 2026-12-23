#pragma once
#include "ops.cuh"
#include <cassert>

// Keep matvec's lane assignment, FP32 accumulation order and output rounding.
// One warp loads a weight row once for up to Tile independent input vectors.
// The router and the latent down projection share the pre-mixer shortcut.
namespace batched_bf16 {
template <int Tile, bool Expand, bool Tail>
__global__ void apply(const BF *__restrict__ first, const BF *__restrict__ down,
                      const float *__restrict__ x, float *__restrict__ out,
                      float *__restrict__ latent, int batch) {
    constexpr int width = Expand ? 768 : D;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int start = blockIdx.y * Tile;
    bool router = !Expand && row < 512;
    int rows = Expand ? D : router ? 512 : 768;
    const BF *weights = Expand || router ? first : down;
    float *result = Expand || router ? out : latent;
    if (!Expand && !router)
        row -= 512;
    float acc[Tile] = {};
#pragma unroll 1
    for (int i = lane * 8; i < width; i += 256) {
        alignas(16) BF w[8];
        memcpy(w, __builtin_assume_aligned(weights + row * width + i, 16), sizeof(w));
#pragma unroll
        for (int b = 0; b < Tile; ++b) {
            if (Tail && start + b >= batch)
                continue;
            alignas(16) float in[8];
            memcpy(in, __builtin_assume_aligned(x + (start + b) * width + i, 16), sizeof(in));
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[b] = fmaf(float(w[j]), in[j], acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < Tile; ++b) {
        float value = warp_sum(acc[b]);
        if (!lane && (!Tail || start + b < batch))
            result[(start + b) * rows + row] = router ? value : bf(value);
    }
}

// Lossless 12-bit copy of a weight matrix. Per row and 256 weight chunk: 256
// sign+mantissa bytes, then 256 nibbles, offset = row base - exponent, so a warp's
// chunk is three 128 byte lines. One base byte per row follows the rows. Nibble
// 15 (exponent 0, 255 or more than 14 below the base) reads the original matrix.
__host__ __device__ constexpr size_t row_bytes(int cols) { return size_t(cols) / 256 * 384; }
constexpr size_t plane_bytes(int rows, int cols) {
    return (size_t(rows) * (row_bytes(cols) + 1) + 127) & ~size_t(127);
}

// One block per row, one thread per 8 weights.
__global__ void pack_plane(const BF *__restrict__ w, uint8_t *__restrict__ plane, int rows,
                           int cols) {
    __shared__ int top;
    int row = blockIdx.x, t = threadIdx.x;
    if (!t)
        top = 0;
    uint16_t h[8];
    memcpy(h, __builtin_assume_aligned(w + size_t(row) * cols + t * 8, 16), sizeof(h));
    int most = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int e = (h[j] >> 7) & 255;
        if (e != 255)
            most = max(most, e);
    }
    __syncthreads();
    atomicMax(&top, most);
    __syncthreads();
    unsigned bytes[2] = {}, nibbles = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int e = (h[j] >> 7) & 255, offset = top - e;
        if (e == 0 || e == 255 || offset > 14)
            offset = 15;
        bytes[j / 4] |= (((h[j] >> 8) & 0x80u) | (h[j] & 0x7fu)) << (8 * (j % 4));
        nibbles |= unsigned(offset) << (4 * j);
    }
    uint8_t *chunk = plane + row * row_bytes(cols) + (t / 32) * 384;
    memcpy(chunk + (t % 32) * 8, bytes, sizeof(bytes));
    memcpy(chunk + 256 + (t % 32) * 4, &nibbles, sizeof(nibbles));
    if (!t)
        plane[rows * row_bytes(cols) + row] = top;
}

// plane holds plane_bytes(rows, cols); cols is a multiple of 256, at most 8192.
inline void pack(const BF *matrix, uint8_t *plane, int rows, int cols,
                 cudaStream_t stream = cudaStreamPerThread) {
    pack_plane<<<rows, cols / 8, 0, stream>>>(matrix, plane, rows, cols);
}

// apply with w[j] rebuilt from the planes: the same lanes, fmaf order and rounding.
template <int Tile, bool Expand, bool Tail>
__global__ void apply_packed(const BF *__restrict__ first, const BF *__restrict__ down,
                             const uint8_t *__restrict__ first_plane,
                             const uint8_t *__restrict__ down_plane, const float *__restrict__ x,
                             float *__restrict__ out, float *__restrict__ latent, int batch) {
    constexpr int width = Expand ? 768 : D;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int start = blockIdx.y * Tile;
    bool router = !Expand && row < 512;
    int rows = Expand ? D : router ? 512 : 768;
    const BF *weights = Expand || router ? first : down;
    const uint8_t *plane = Expand || router ? first_plane : down_plane;
    float *result = Expand || router ? out : latent;
    if (!Expand && !router)
        row -= 512;
    float acc[Tile] = {};
    // The row base in the exponent field.
    unsigned base = unsigned(plane[rows * row_bytes(width) + row]) << 23;
    const uint8_t *chunk = plane + row * row_bytes(width);
#pragma unroll 1
    for (int i = lane * 8; i < width; i += 256, chunk += 384) {
        uint2 packed;
        unsigned nibbles;
        memcpy(&packed, __builtin_assume_aligned(chunk + lane * 8, 8), sizeof(packed));
        memcpy(&nibbles, __builtin_assume_aligned(chunk + 256 + lane * 4, 4), sizeof(nibbles));
        float in[Tile][8];
#pragma unroll
        for (int b = 0; b < Tile; ++b) {
            if (Tail && start + b >= batch)
                continue;
            alignas(16) float row_in[8];
            memcpy(row_in, __builtin_assume_aligned(x + (start + b) * width + i, 16),
                   sizeof(row_in));
#pragma unroll
            for (int j = 0; j < 8; ++j)
                in[b][j] = row_in[j];
        }
        float w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned v = (j < 4 ? packed.x : packed.y) >> (8 * (j % 4));
            unsigned offset = (nibbles >> (4 * j)) & 15;
            w[j] = __uint_as_float((((v << 16) & 0x007f0000u) | ((v << 24) & 0x80000000u)) +
                                   (base - (offset << 23)));
        }
        if (__builtin_expect(
                nibbles & (nibbles >> 1) & (nibbles >> 2) & (nibbles >> 3) & 0x11111111u, 0)) {
            alignas(16) BF original[8];
            memcpy(original, __builtin_assume_aligned(weights + row * width + i, 16),
                   sizeof(original));
#pragma unroll
            for (int j = 0; j < 8; ++j)
                w[j] = float(original[j]);
        }
#pragma unroll
        for (int b = 0; b < Tile; ++b) {
            if (Tail && start + b >= batch)
                continue;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[b] = fmaf(w[j], in[b][j], acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < Tile; ++b) {
        float value = warp_sum(acc[b]);
        if (!lane && (!Tail || start + b < batch))
            result[(start + b) * rows + row] = router ? value : bf(value);
    }
}

// Packed when every plane the shape reads is given.
template <int Batch, int Limit, bool Expand>
inline void launch(const BF *first, const BF *down, const float *x, float *out, float *latent,
                   cudaStream_t stream = cudaStreamPerThread, const uint8_t *first_plane = nullptr,
                   const uint8_t *down_plane = nullptr) {
    constexpr int tile = std::min(Batch, Limit);
    constexpr int rows = Expand ? D : 512 + 768;
    constexpr int warps = 4;
    dim3 grid(rows / warps, (Batch + tile - 1) / tile);
    constexpr bool tail = Batch % tile != 0;
    if (first_plane && (Expand || down_plane)) {
        apply_packed<tile, Expand, tail><<<grid, warps * 32, 0, stream>>>(
            first, down, first_plane, down_plane, x, out, latent, Batch);
        return;
    }
    apply<tile, Expand, tail><<<grid, warps * 32, 0, stream>>>(first, down, x, out, latent, Batch);
}

template <int Batch, bool Expand>
inline void dispatch(int tile, const BF *first, const BF *down, const float *x, float *out,
                     float *latent) {
    static_assert(Batch >= 1 && Batch <= 8);
    switch (tile) {
    case 1:
        return launch<Batch, 1, Expand>(first, down, x, out, latent);
    case 2:
        return launch<Batch, 2, Expand>(first, down, x, out, latent);
    case 4:
        return launch<Batch, 4, Expand>(first, down, x, out, latent);
    case 8:
        return launch<Batch, 8, Expand>(first, down, x, out, latent);
    default:
        assert(false && "invalid BF16 projection tile");
    }
}

template <int Batch>
inline void project(int tile, const BF *router, const BF *down, const float *x, float *scores,
                    float *latent) {
    dispatch<Batch, false>(tile, router, down, x, scores, latent);
}

template <int Batch> inline void expand(int tile, const BF *up, const float *x, float *out) {
    dispatch<Batch, true>(tile, up, nullptr, x, out, nullptr);
}
} // namespace batched_bf16
