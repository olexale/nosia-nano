#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>

using BF = __nv_bfloat16;
constexpr int D = 3072, VOCAB = 262144, WINDOW = 2048;
#if defined(NANO_PAGED_CONTEXT) && defined(NANO_LONG_CONTEXT)
#error "select only one context profile"
#elif defined(NANO_PAGED_CONTEXT)
constexpr int CONTEXT = 1048576;
#elif defined(NANO_LONG_CONTEXT)
constexpr int CONTEXT = 524288;
#else
constexpr int CONTEXT = 270336;
#endif
// The MTP bank alone starts at BF16 element 2^31 with 512K positions.
__host__ __device__ constexpr size_t kv_offset(int layer, int capacity, int row = 0) {
    return (size_t(layer) * capacity + row) * 512;
}

constexpr int Q = 3072, K = 9216, V = 4608, CONV = Q + K + V;
constexpr int SLOTS = 8;
// Only the short profile can verify two dense rows for all eight sessions.
constexpr int DECODE_ROWS = CONTEXT == 270336 ? 2 * SLOTS : SLOTS;
constexpr int GDP_SIZE = 24 * 64 * 128, TAPS = 3 * CONV;
constexpr int GDP_BANK = 32 * GDP_SIZE, TAP_BANK = 32 * TAPS;
struct Workspace;
struct Lane {
    float *state, *history;
    BF *kv, *keys;
    Workspace *workspace;
    int capacity, position, allow_eos;
    // Draft bank 8 contains the preceding hidden state paired with this input.
    __host__ __device__ constexpr int decode_length(int layer) const {
        return position + (layer != 8);
    }
};

__device__ inline float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float warp_sum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
template <bool Max = false> __device__ inline float reduce(float x) {
    __shared__ float partial[32];
    int t = threadIdx.x;
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (!(t & 31))
        partial[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = t < blockDim.x / 32 ? partial[t] : (Max ? -INFINITY : 0.f);
        for (int d = 16; d; d >>= 1) {
            float y = __shfl_xor_sync(0xffffffff, x, d);
            x = Max ? fmaxf(x, y) : x + y;
        }
        if (!t)
            partial[0] = x;
    }
    __syncthreads();
    float result = partial[0];
    __syncthreads();
    return result;
}

// One warp per row. Weights stay BF16; FP32 accumulation and rounding
// at the output boundary. Only router logits and the vocabulary stay FP32.
template <bool Full = false>
__global__ void matvec(const BF *w, const float *x, float *out, int rows, int cols) {
    x += blockIdx.y * cols;
    out += blockIdx.y * rows;
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows)
        return;
    float acc = 0;
#pragma unroll 2
    for (int i = lane * 8; i < cols; i += 256) {
        // The upload aligns every matrix to 128 bytes and each row has a
        // multiple of eight BF16 values. Keep the 128-bit load alias-safe.
        alignas(16) BF p[8];
        alignas(16) float in[8];
        memcpy(p, __builtin_assume_aligned(w + size_t(r) * cols + i, 16), sizeof(p));
        memcpy(in, __builtin_assume_aligned(x + i, 16), sizeof(in));
#pragma unroll
        for (int j = 0; j < 8; j++)
            acc = fmaf(float(p[j]), in[j], acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        out[r] = Full ? acc : bf(acc);
}

__device__ inline float fp8(float v, float scale) {
    return scale == 0 ? 0.f : float(__nv_fp8_e4m3(v / scale)) * scale;
}

// Round once on loading per the supplied block scales. Keeping dequantized
// weight values in BF16 lets all non-expert layers share the same GEMV.
__global__ void prepare_mx(BF *weights, const float *scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        weights[i] = BF(fp8(float(weights[i]), scale[i / 32]));
}

// One warp per MXFP8 activation scale. Positive float bit patterns have
// the same ordering as unsigned integers.
__device__ inline float warp_mx(float x) {
    float a = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(fabsf(x)))) / 448.f;
    float scale = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
    return fp8(x, scale);
}

__global__ void dynamic_mx(float *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = warp_mx(x[i]);
}

template <bool Visual = false, class T>
__global__ void embed(const BF *table, T *streams, const uint32_t *ids,
                      const BF *const *images = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    streams += blockIdx.y * 3 * D;
    table += size_t(ids[blockIdx.y]) * D;
    if constexpr (Visual)
        if (images[blockIdx.y])
            table = images[blockIdx.y];
    if (i < D)
        streams[i] = streams[i + D] = streams[i + 2 * D] = T(table[i]);
}

// For routed latent vectors pass nullptr for read. Otherwise mix all three
// independent residuals *before* taking the norm.
template <int N, class In, class Out>
__device__ __forceinline__ void norm_row(const In *src, const BF *read, const BF *weight, Out *dst,
                                         bool mx) {
    src += blockIdx.x * (read ? 3 * N : N);
    dst += blockIdx.x * N;
    float x[N / 256], sum = 0;
#pragma unroll
    for (int j = 0; j < N / 256; j++) {
        int i = threadIdx.x + 256 * j;
        float v = float(src[i]);
        if (read) {
            v = 0;
#pragma unroll
            for (int s = 0; s < 3; s++)
                v = fmaf(bf(sigmoid(float(read[s]))), float(src[s * N + i]), v);
        }
        x[j] = bf(v);
        sum = fmaf(x[j], x[j], sum);
    }
    float inv = rsqrtf(reduce(sum) / N + 1.e-5f);
#pragma unroll
    for (int j = 0; j < N / 256; j++) {
        int i = threadIdx.x + 256 * j;
        float result = bf(x[j] * inv * float(weight[i]));
        dst[i] = Out(mx ? warp_mx(result) : result);
    }
}

template <int N, bool MX = false, class In, class Out>
__global__ void norm(const In *src, const BF *read, const BF *weight, Out *dst) {
    norm_row<N>(src, read, weight, dst, MX);
}

// Both readers see the streams as they were before the paired mixer.
// The shortcut always feeds full BF16 projections, even for an MXFP8 main input.
__global__ void norm_pair(const float *src, const BF *read, const BF *weight, float *dst, bool mx,
                          const BF *route, const BF *other, float *shortcut) {
    bool side = blockIdx.y != 0;
    norm_row<D>(src, side ? route : read, side ? other : weight, side ? shortcut : dst,
                mx && !side);
}

template <class T>
__global__ void write_stream(T *streams, const BF *write, const BF *keep, const float *update,
                             const float *extra) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int s = blockIdx.y;
    streams += blockIdx.z * 3 * D;
    update += blockIdx.z * D;
    if (extra)
        extra += blockIdx.z * D;
    float a = 2 * sigmoid(float(write[s])), b = 1 - 0.1f * sigmoid(-float(keep[s]));
    float u = update[i] + (extra ? extra[i] : 0.f);
    streams[s * D + i] = T(bf(fmaf(u, a, b * float(streams[s * D + i]))));
}

__global__ void conv(float *proj, float *history, const BF *w, int stride, int n = 1, int width = 0,
                     float *snapshots = nullptr, int pitch = 0, const Lane *lanes = nullptr,
                     int offset = 0) {
    if (lanes) {
        int first = blockIdx.y * n;
        history = lanes[first].history + offset;
        proj += first * width;
        snapshots = n > 1 ? history + pitch : nullptr;
    }
    int c = blockIdx.x * 256 + threadIdx.x;
    float a = history[c], b = history[stride + c], d = history[2 * stride + c];
    w += c * 4;
    for (int t = 0; t < n; t++) {
        float u = proj[c + t * width];
        float z = a * float(w[0]) + b * float(w[1]) + d * float(w[2]) + u * float(w[3]);
        proj[c + t * width] = bf(z * sigmoid(z));
        a = b;
        b = d;
        d = u;
        if (snapshots && t + 1 < n) {
            float *saved = snapshots + t * pitch;
            saved[c] = a;
            saved[stride + c] = b;
            saved[2 * stride + c] = d;
        }
    }
    history[c] = a;
    history[stride + c] = b;
    history[2 * stride + c] = d;
}

struct GdpCoefficients {
    float decay, query_inv, key_inv[3], gain[3];
};

__device__ inline float gdp_decay(float z, float a) {
    return expf(-expf(a) * (z > 20.f ? z : log1pf(expf(z))));
}

// One contiguous load per lane for the four coordinates used in the original
// FP32 dot product. The convolution has already rounded these values to BF16.
struct alignas(8) GdpVector {
    BF x[4];
};
struct GdpInput {
    GdpVector vectors[4][32];
};

// The previous block's taps are immutable until every row has read them.
__device__ inline float convolve_row(const BF *proj, int t, int c, int width, int n, const BF *w,
                                     float *history, const float *prev) {
    int idx = t * width + c;
    float a = t >= 3 ? float(proj[idx - 3 * width]) : prev ? prev[t * CONV + c] : 0.f;
    float b = t >= 2 ? float(proj[idx - 2 * width]) : prev ? prev[(t + 1) * CONV + c] : 0.f;
    float d = t >= 1 ? float(proj[idx - width]) : prev ? prev[2 * CONV + c] : 0.f;
    float u = float(proj[idx]);
    if (t >= n - 3)
        history[(t + 3 - n) * CONV + c] = u;
    if (prev && t == 0)
        for (int j = 0; j < 3 - n; ++j)
            history[j * CONV + c] = prev[(n + j) * CONV + c];
    return a * float(w[0]) + b * float(w[1]) + d * float(w[2]) + u * float(w[3]);
}

// Cold blocks are whole windows. Read the three preceding taps once,
// reuse them for adjacent V rows and save the last three raw projections.
template <int Width, int Rows, class Write>
__device__ inline void cold_convolution(const BF *__restrict__ proj, int t, int c, int n,
                                        const BF *__restrict__ weight, float *__restrict__ history,
                                        const float *__restrict__ prev, Write store) {
    static_assert(Rows == 1 || Rows == 2);
    GdpVector w;
    memcpy(&w, __builtin_assume_aligned(weight + 4 * c, 8), sizeof(w));
    auto *p = proj + t * Width + c;
    float x[Rows + 3];
#pragma unroll
    for (int j = 0; j < 3; j++)
        x[j] = t + j >= 3 ? float(p[(j - 3) * Width]) : prev ? prev[(t + j) * CONV + c] : 0.f;
#pragma unroll
    for (int j = 0; j < Rows; j++)
        x[j + 3] = float(p[j * Width]);
#pragma unroll
    for (int j = 0; j < Rows; j++) {
        float z = x[j] * float(w.x[0]) + x[j + 1] * float(w.x[1]) +
                  x[j + 2] * float(w.x[2]) + x[j + 3] * float(w.x[3]);
        store(j, bf(z * sigmoid(z)));
        if (t + j >= n - 3)
            history[(t + j + 3 - n) * CONV + c] = x[j + 3];
    }
}

__global__ void cold_values(const BF *__restrict__ proj, float *__restrict__ out,
                            float *__restrict__ history, const BF *__restrict__ weight, int n,
                            const float *__restrict__ prev) {
    int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y * 2;
    cold_convolution<V, 2>(proj, t, c, n, weight, history, prev,
                           [&](int i, float value) { out[(t + i) * V + c] = value; });
}

// The convolution already rounded V to BF16. Store two consecutive steps
// of each channel in one word of the existing V buffer, earlier step first.
__global__ void cold_value_pairs(const BF *__restrict__ proj, float *__restrict__ out,
                                 float *__restrict__ history, const BF *__restrict__ weight, int n,
                                 const float *__restrict__ prev) {
    int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y * 2;
    float row[2];
    cold_convolution<V, 2>(proj, t, c, n, weight, history, prev,
                           [&](int i, float value) { row[i] = value; });
    auto pair = __floats2bfloat162_rn(row[0], row[1]);
    static_assert(sizeof(pair) == sizeof(float));
    auto *dst = out + (t * (V / 2) + c);
    memcpy(__builtin_assume_aligned(dst, 4), &pair, sizeof(pair));
}

// Compute Q or K, the corresponding gate and the FP32 norm directly from
// the GEMM output. No full-size FP32 convolution output is needed.
template <bool Query, bool Cold = false>
__global__ void gdp_conv(const BF *proj, float *history, const BF *weight, int n, const float *gate,
                         const BF *a, const BF *bias, GdpCoefficients *out, GdpInput *packed,
                         const float *prev = nullptr) {
    constexpr int width = Query ? Q : K;
    int vec = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int row = Query ? vec : vec / 3, z = Query ? 3 : vec % 3;
    int t = row / 24;
    float sum = 0;
    GdpVector v;
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float x;
        if constexpr (Cold) {
            int c = vec % (width / 128) * 128 + 32 * i + lane;
            cold_convolution<width, 1>(proj, t, c, n, weight, history, prev,
                                       [&](int, float value) { x = value; });
        } else {
            int idx = vec * 128 + 32 * i + lane, c = idx % width;
            float f = convolve_row(proj, t, c, width, n, weight + 4 * c, history, prev);
            x = bf(f * sigmoid(f));
        }
        v.x[i] = BF(x);
        sum = fmaf(x, x, sum);
    }
    packed[row].vectors[z][lane] = v;
    float inv = rsqrtf(warp_sum(sum) + 1.e-6f);
    if (!lane) {
        if constexpr (Query) {
            int h = row % 24;
            out[row].decay = gdp_decay(gate[vec] + float(bias[h]), float(a[h]));
            out[row].query_inv = inv;
        } else {
            out[row].key_inv[z] = inv;
            out[row].gain[z] = sigmoid(gate[vec]);
        }
    }
}

template <bool Save = false, bool Pair = false>
__global__ void prompt_recurrent(const GdpInput *__restrict__ packed, const float *__restrict__ v,
                                 const GdpCoefficients *__restrict__ coeff,
                                 float *__restrict__ state, float *__restrict__ out, int n,
                                 float *first = nullptr, float *second = nullptr,
                                 float *third = nullptr) {
    int h = blockIdx.y, j = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    int row = h * 64 + j, lane = threadIdx.x % 8;
    float x[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            x[r][i] = state[row * 128 + lane + 8 * r + 32 * i];
    auto store = [&](float *dst) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 4; i++)
                dst[row * 128 + lane + 8 * r + 32 * i] = x[r][i];
    };
    struct Step {
        std::conditional_t<Pair, uint2, GdpVector> vec[4][4];
        GdpCoefficients c;
        float value[3];
    };
    unsigned values[3];
    auto load = [&](int t) {
        int idx = t * 24 + h;
        Step step;
        step.c = coeff[idx];
#pragma unroll
        for (int z = 0; z < 4; z++) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const auto *src = &packed[idx].vectors[z][lane + 8 * r];
                if constexpr (Pair) {
                    // Keep the 64-bit loads ahead of both dependent updates.
                    // The convolution has finished on the producing stream.
                    auto &bits = step.vec[r][z];
                    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                                 : "=r"(bits.x), "=r"(bits.y) : "l"(src));
                } else
                    step.vec[r][z] = *src;
            }
            if (z < 3) {
                if constexpr (Pair) {
                    // load(even) always precedes load(odd), including the wrap to zero.
                    if (!(t & 1)) {
                        int channel = (h * 3 + z) * 64 + j;
                        auto *word = v + ((t & ~1) * (V / 2) + channel);
                        memcpy(&values[z], __builtin_assume_aligned(word, 4), sizeof(unsigned));
                    }
                    step.value[z] =
                        __uint_as_float(t & 1 ? values[z] & 0xffff0000u : values[z] << 16);
                } else
                    step.value[z] = v[(idx * 3 + z) * 64 + j];
            }
        }
        return step;
    };
    auto advance = [&](const Step &step, int t) {
        auto c = step.c;
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 4; i++)
                x[r][i] *= c.decay;
#pragma unroll
        for (int z = 0; z < 4; z++) {
            float key[4][4], dots[4] = {};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (Pair) {
                    // Expand directly from the two packed registers. A BF16
                    // is the high half of the corresponding FP32 value.
                    uint2 u = step.vec[r][z];
                    key[r][0] = __uint_as_float(u.x << 16);
                    key[r][1] = __uint_as_float(u.x & 0xffff0000u);
                    key[r][2] = __uint_as_float(u.y << 16);
                    key[r][3] = __uint_as_float(u.y & 0xffff0000u);
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    if constexpr (!Pair)
                        key[r][i] = float(step.vec[r][z].x[i]);
                    dots[r] = fmaf(x[r][i], key[r][i], dots[r]);
                }
            }
            // Four original lanes per thread: perform XOR 16 and XOR 8 in
            // registers, then finish the same tree within each eight lanes.
            float pred = (dots[0] + dots[2]) + (dots[1] + dots[3]);
#pragma unroll
            for (int b = 4; b; b /= 2)
                pred += __shfl_xor_sync(0xffffffff, pred, b);
            if (z == 3) {
                if (!lane)
                    out[t * 1536 + row] = bf(pred * c.query_inv * 0.08838834765f);
            } else {
                float inv = c.key_inv[z];
                float delta = (step.value[z] - pred * inv) * c.gain[z];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        x[r][i] = fmaf(delta * inv, key[r][i], x[r][i]);
            }
        }
    };
    auto checkpoint = [&](int t) {
        if constexpr (Save) {
            // Each lane owns its slice of the state at every time step.
            // Save it before the next decay without rereading global memory.
            if ((t + 1) % WINDOW == 0 && t + 1 < n) {
                float *dst = t < WINDOW ? first : t < 2 * WINDOW ? second : third;
                if (dst)
                    store(dst);
            }
        }
    };
    Step next = load(0);
    if constexpr (Pair) {
        // Only whole cold windows use this path. All retained boundaries
        // follow an even number of rows. The last lookahead stays in bounds.
        static_assert(WINDOW % 2 == 0 && Save);
        Step second_step = load(1);
#pragma unroll 1
        for (int t = 0; t < n; t += 2) {
            int ahead = t + 2 < n ? t + 2 : 0;
            Step a = next;
            next = load(ahead);
            advance(a, t);
            Step b = second_step;
            second_step = load(ahead + 1);
            advance(b, t + 1);
            checkpoint(t + 1);
        }
    } else {
#pragma unroll 1
        for (int t = 0; t < n; t++) {
            Step step = next;
            next = load(min(t + 1, n - 1));
            advance(step, t);
            checkpoint(t);
        }
    }
    store(state);
}

// One vector of 128 recurrent values per warp.
// Each of the three updates sees the state left by the preceding one.
__global__ void recurrent(const float *q, const float *k, const float *v, const float *dt,
                          const float *beta, const BF *a, const BF *bias, float *state, float *out,
                          int n = 1, float *snapshots = nullptr, int pitch = 0,
                          const Lane *lanes = nullptr, int layer = 0) {
    if (lanes) {
        int i = blockIdx.z * n;
        state = lanes[i].state + layer * GDP_SIZE;
        snapshots = n > 1 ? state + pitch : nullptr;
        q += i * Q;
        k += i * K;
        v += i * V;
        dt += i * 24;
        beta += i * 72;
        out += i * 1536;
    }
    int h = blockIdx.y, j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32,
        lane = threadIdx.x & 31;
    int row = h * 64 + j;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        x[i] = state[row * 128 + lane + 32 * i];
#pragma unroll 1
    for (int token = 0; token < n; token++) {
        float decay = gdp_decay(dt[h] + float(bias[h]), float(a[h]));
#pragma unroll
        for (int i = 0; i < 4; i++)
            x[i] *= decay;
#pragma unroll
        for (int r = 0; r < 3; r++) {
            float key[4], kk = 0, pred = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                key[i] = k[(h * 3 + r) * 128 + lane + 32 * i];
                kk = fmaf(key[i], key[i], kk);
                pred = fmaf(x[i], key[i], pred);
            }
            float inv = rsqrtf(warp_sum(kk) + 1.e-6f);
            float gain = sigmoid(beta[h * 3 + r]);
            float delta = (v[(h * 3 + r) * 64 + j] - warp_sum(pred) * inv) * gain;
#pragma unroll
            for (int i = 0; i < 4; i++)
                x[i] = fmaf(delta * inv, key[i], x[i]);
        }
        float dot = 0, qq = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float t = q[h * 128 + lane + 32 * i];
            dot = fmaf(t, x[i], dot);
            qq = fmaf(t, t, qq);
        }
        float inv = rsqrtf(warp_sum(qq) + 1.e-6f);
        float y = warp_sum(dot) * inv * 0.08838834765f;
        if (!lane)
            out[row] = bf(y);
        if (snapshots && token + 1 < n) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                snapshots[token * pitch + row * 128 + lane + 32 * i] = x[i];
        }
        q += Q;
        k += K;
        v += V;
        dt += 24;
        beta += 72;
        out += 1536;
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        state[row * 128 + lane + 32 * i] = x[i];
}

__global__ void gate_norm(float *out, const float *gate, const BF *weight) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float y = out[i] * gate[i] * sigmoid(gate[i]);
    out[i] = bf(y * rsqrtf(reduce(y * y) / 64 + 1.e-5f) * float(weight[i % 1536]));
}

// Current position is device-side for CUDA graph replay. The cache uses a
// separate E4M3 scale per 128 values, including the current position.
template <class T>
__global__ void cache_rows(const float *k, const float *v, T *kv, int start, const int *position,
                           const Lane *lanes = nullptr, int layer = 0) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float value = (i < 256 ? k : v)[blockIdx.y * 256 + i % 256];
    float a = reduce<true>(fabsf(value)) / 448.f;
    float scale = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
    if constexpr (std::is_same_v<T, BF>) {
        if (lanes) {
            const auto &l = lanes[blockIdx.y];
            int row = l.position - (layer == 8);
            l.kv[kv_offset(layer, l.capacity, row) + i] = BF(fp8(value, scale));
            return;
        }
    }
    kv[((position ? *position : start) + blockIdx.y) * 512 + i] = fp8(value, scale);
}

// Up to WINDOW positions the DSA top-k includes the whole causal prefix.
// In longer sessions read only the causally selected rows of the E4M3 cache.
// During prefill one CTA shares K and V across four query heads. For a
// single token keep separate CTAs to spread the heads across more SMs.
template <int Heads = 1, class T>
__global__ void attention(const float *q, const T *kv, float *out, int length,
                          const int *position = nullptr, const int *selected = nullptr,
                          const Lane *lanes = nullptr, int layer = 0) {
    length = (position ? *position + 1 : length) + blockIdx.y;
    if constexpr (std::is_same_v<T, BF>) {
        if (lanes) {
            const auto &l = lanes[blockIdx.y];
            kv = l.kv + kv_offset(layer, l.capacity);
            length = l.position + 1;
        }
    }
    selected = length > WINDOW ? selected + blockIdx.y * WINDOW : nullptr;
    length = min(length, WINDOW);
    q += blockIdx.y * 4096 + blockIdx.x * Heads * 256;
    out += blockIdx.y * 4096 + blockIdx.x * Heads * 256;
    __shared__ float scores[Heads][WINDOW];
    int t = threadIdx.x;
    int lane = t & 31;
    float hi[Heads], sum[Heads] = {}, value[Heads] = {}, query[Heads][8];
#pragma unroll
    for (int h = 0; h < Heads; h++) {
        hi[h] = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; i++)
            query[h][i] = q[h * 256 + i * 32 + lane];
    }
#pragma unroll 1
    for (int s = t / 32; s < length; s += 8) {
        float dot[Heads] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float key = kv[(selected ? selected[s] : s) * 512 + i * 32 + lane];
#pragma unroll
            for (int h = 0; h < Heads; h++)
                dot[h] = fmaf(query[h][i], key, dot[h]);
        }
#pragma unroll
        for (int h = 0; h < Heads; h++) {
            float score = warp_sum(dot[h]) * 0.0625f;
            if (!lane)
                scores[h][s] = score;
            hi[h] = fmaxf(hi[h], score);
        }
    }
#pragma unroll
    for (int h = 0; h < Heads; h++)
        hi[h] = reduce<true>(hi[h]);
    for (int s = t; s < length; s += 256) {
#pragma unroll
        for (int h = 0; h < Heads; h++) {
            float p = expf(scores[h][s] - hi[h]);
            scores[h][s] = p;
            sum[h] += p;
        }
    }
#pragma unroll
    for (int h = 0; h < Heads; h++)
        sum[h] = reduce(sum[h]);
#pragma unroll 8
    for (int s = 0; s < length; s++) {
        float v = kv[(selected ? selected[s] : s) * 512 + 256 + t];
#pragma unroll
        for (int h = 0; h < Heads; h++)
            value[h] = fmaf(scores[h][s], v, value[h]);
    }
#pragma unroll
    for (int h = 0; h < Heads; h++)
        out[h * 256 + t] = bf(value[h] / sum[h]);
}

// A warp scores a key for four heads. Multiple CTAs can work on a
// single long prompt, without changing the order of the FP32 additions.
__global__ void score_keys(const float *q, const BF *kv, float *scores, int length,
                           const int *position, const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y;
    length = (position ? *position + 1 : length) + row;
    if (lanes) {
        const auto &l = lanes[row];
        kv = l.kv + kv_offset(layer, l.capacity);
        length = l.decode_length(layer);
    }
    int key = blockIdx.x * 8 + threadIdx.x / 32;
    if (key >= length)
        return;
    int lane = threadIdx.x % 32, first = row * 16 + blockIdx.z * 4;
    int idx = length > WINDOW ? selected[row * WINDOW + key] : key;
    float dot[4] = {};
#pragma unroll
    for (int d = lane; d < 256; d += 32) {
        float k = float(kv[idx * 512 + d]);
#pragma unroll
        for (int h = 0; h < 4; ++h)
            dot[h] = fmaf(q[(first + h) * 256 + d], k, dot[h]);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float s = warp_sum(dot[h]) * .0625f;
        if (!lane)
            scores[(first + h) * WINDOW + key] = s;
    }
}

__global__ void mix_values(const float *scores, const BF *kv, float *out, int length,
                           const int *position, const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y, head = row * 16 + blockIdx.x, t = threadIdx.x;
    length = (position ? *position + 1 : length) + row;
    if (lanes) {
        const auto &l = lanes[row];
        kv = l.kv + kv_offset(layer, l.capacity);
        length = l.decode_length(layer);
    }
    __shared__ float p[WINDOW];
    __shared__ int source[WINDOW];
    bool sparse = length > WINDOW;
    length = min(length, WINDOW);
    float hi = -INFINITY, sum = 0, acc = 0;
    for (int i = t; i < length; i += 256) {
        source[i] = (sparse ? selected[row * WINDOW + i] : i) * 512 + 256;
        p[i] = scores[head * WINDOW + i];
        hi = fmaxf(hi, p[i]);
    }
    hi = reduce<true>(hi);
    for (int i = t; i < length; i += 256) {
        p[i] = expf(p[i] - hi);
        sum += p[i];
    }
    sum = reduce(sum);
#pragma unroll 8
    for (int i = 0; i < length; i++)
        acc = fmaf(p[i], float(kv[source[i] + t]), acc);
    out[head * 256 + t] = bf(acc / sum);
}

inline void decode_attention(const float *q, const BF *kv, float *out, float *scores, int n,
                             int length, const int *position, const int *selected,
                             const Lane *lanes = nullptr, int layer = 0) {
    score_keys<<<dim3(WINDOW / 8, n, 4), 256>>>(q, kv, scores, length, position, selected, lanes,
                                                layer);
    mix_values<<<dim3(16, n), 256>>>(scores, kv, out, length, position, selected, lanes, layer);
}

struct Route {
    int id[10];
    float weight[10];
};
__global__ void top10(const float *logits, const float *bias, Route *route, int *invalid,
                      bool per_row = false) {
    int i = threadIdx.x;
    logits += blockIdx.x * 512;
    route += blockIdx.x;
    if (per_row)
        invalid += blockIdx.x;
    float score = sigmoid(logits[i]), key = score + bias[i];
    // A captured graph cannot exit early on the host. Always supply valid
    // expert indices and report a sticky failure at the next prediction.
    if (__syncthreads_or(!isfinite(logits[i]) || !isfinite(key))) {
        if (!i)
            atomicExch(invalid, 1);
        if (i < 10) {
            route->id[i] = i;
            route->weight[i] = 0;
        }
        return;
    }
    __shared__ int winner;
    for (int j = 0; j < 10; j++) {
        float best = reduce<true>(key);
        if (!i)
            winner = 512;
        __syncthreads();
        if (key == best)
            atomicMin(&winner, i);
        __syncthreads();
        if (i == winner) {
            route->id[j] = i;
            route->weight[j] = score;
            key = -INFINITY;
        }
        __syncthreads();
    }
    if (!i) {
        float sum = 0;
        for (int j = 0; j < 10; j++)
            sum += route->weight[j];
        float factor = 3.16f / sum;
        if (!isfinite(factor)) {
            atomicExch(invalid, 1);
            factor = 0;
        }
        for (int j = 0; j < 10; j++)
            route->weight[j] *= factor;
    }
}

// Direct E2M1 -> BF16x2. The two byte lookups encode the high and low
// bytes of {0, .5, 1, 1.5, 2, 3, 4, 6}; signs are inserted separately.
__device__ inline __nv_bfloat162 fp4_pair(uint8_t pair) {
    unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, pair);
    unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, pair);
    unsigned bits = __byte_perm(lo, hi, 0x5140) | ((pair & 8u) << 12) | ((pair & 128u) << 24);
    __nv_bfloat162 values;
    memcpy(&values, &bits, sizeof(values));
    return values;
}
__device__ inline float ue8m0(uint8_t scale) {
    return scale ? __uint_as_float(unsigned(scale) << 23) : 0x1p-127f;
}

// Transpose each 8-row panel in place at load: [row, K/128, 64 bytes]
// becomes [K/128, row, word in block, block, 4 bytes]. The FP4 tensor core
// reads its four MX groups in one load. Scales stay in logical group order.
template <int Cols> __global__ void pack_experts(uint8_t *w, uint8_t *scales) {
    constexpr int stripes = Cols / 128;
    __shared__ unsigned weights[8 * stripes * 16];
    __shared__ unsigned factors[8 * stripes];
    w += size_t(blockIdx.x) * 8 * (Cols / 2);
    scales += blockIdx.x * 8 * (Cols / 32);
    int t = threadIdx.x;
    for (int i = t; i < 8 * stripes * 16; i += blockDim.x)
        memcpy(&weights[i], __builtin_assume_aligned(w + 4 * i, 4), 4);
    if (t < 8 * stripes)
        memcpy(&factors[t], __builtin_assume_aligned(scales + 4 * t, 4), 4);
    __syncthreads();
    for (int i = t; i < 8 * stripes * 16; i += blockDim.x) {
        int src = ((i / 16 % 8) * stripes + i / 128) * 16 + (i % 4) * 4 + (i / 4 % 4);
        memcpy(__builtin_assume_aligned(w + 4 * i, 4), &weights[src], 4);
    }
    if (t < 8 * stripes)
        memcpy(__builtin_assume_aligned(scales + 4 * t, 4), &factors[(t % 8) * stripes + t / 8], 4);
}

// Packed copy of the UE8M0 scales of the native experts, one byte of base per
// row and a 2-bit offset per 32 weights. Row byte = base + offset. A row whose
// scales span more than 3 has base 255 (UE8M0 NaN, rejected as a scale at
// load) and is read from the original plane. Offsets are grouped by the lane
// group g = lane / 4 that reads them: block b = 8n + g.
//
// W1 (768 columns, 4096 rows): per expert, rows * 8 bytes. A row is one
// little-endian u64: base in bits 0..7, block b at bit 8 + 6g + 2n.
// W2 (4096 columns, 768 rows): per expert, rows * 32 bytes, then rows base
// bytes. A row is 8 words; block b is at bit 2n of word g.
constexpr __host__ __device__ int scale_code_rows(int cols) { return cols == 768 ? 4096 : 768; }
constexpr __host__ __device__ size_t scale_code_stride(int cols) {
    return size_t(scale_code_rows(cols)) * (cols == 768 ? 8 : 33);
}
constexpr __host__ __device__ int scale_code_bit(int cols, int block) {
    return cols == 768 ? 8 + 6 * (block % 8) + 2 * (block / 8) : 32 * (block % 8) + 2 * (block / 8);
}

// One warp per row, after pack_experts. Grid: experts * rows / 8 blocks of 256
// threads. Sets *invalid if any scale byte is 255.
template <int Cols>
__global__ void pack_scale_codes(const uint8_t *scales, uint8_t *codes, int *invalid) {
    static_assert(Cols == 768 || Cols == 4096);
    constexpr int stripes = Cols / 128, rows = scale_code_rows(Cols);
    int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    int expert = row / rows, r = row % rows;
    // Lane l owns stripe l: the four scales of blocks 4l..4l+3.
    uint8_t s[4] = {};
    unsigned lo = 255, hi = 0;
    if (lane < stripes) {
        memcpy(s,
               __builtin_assume_aligned(
                   scales + size_t(row & ~7) * (Cols / 32) + lane * 32 + (row & 7) * 4, 4),
               4);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            lo = min(lo, unsigned(s[j]));
            hi = max(hi, unsigned(s[j]));
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffff, lo, d));
        hi = max(hi, __shfl_xor_sync(0xffffffff, hi, d));
    }
    bool far = hi - lo > 3;
    unsigned base = far ? 255 : lo;
    if (!lane && hi == 255)
        atomicExch(invalid, 1);
    // Each word of the record is the OR of the lanes' disjoint bit fields.
    constexpr int words = Cols == 768 ? 2 : 8;
#pragma unroll
    for (int w = 0; w < words; w++) {
        unsigned bits = 0;
        if (lane < stripes && !far) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int at = scale_code_bit(Cols, 4 * lane + j) - 32 * w;
                if (at >= 0 && at < 32)
                    bits |= (s[j] - base) << at;
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            bits |= __shfl_xor_sync(0xffffffff, bits, d);
        if (!lane) {
            if (Cols == 768 && !w)
                bits |= base;
            uint8_t *out = codes + expert * scale_code_stride(Cols) + size_t(r) * (words * 4);
            memcpy(__builtin_assume_aligned(out + 4 * w, 4), &bits, 4);
        }
    }
    if (Cols == 4096 && !lane)
        codes[expert * scale_code_stride(Cols) + rows * 32 + r] = base;
}

// Fill experts * scale_code_stride(cols) bytes at codes (8-byte aligned) from
// the scales of W1 (cols 768) or W2 (cols 4096). Waits for completion.
inline const char *pack_scale_plane(const uint8_t *scales, uint8_t *codes, int experts, int cols,
                                    cudaStream_t stream = cudaStreamPerThread) {
    int *flag = nullptr, invalid = 0;
    cudaError_t rc = cudaMalloc(&flag, sizeof(int));
    if (!rc)
        rc = cudaMemsetAsync(flag, 0, sizeof(int), stream);
    if (!rc) {
        dim3 grid(experts * (scale_code_rows(cols) / 8));
        if (cols == 768)
            pack_scale_codes<768><<<grid, 256, 0, stream>>>(scales, codes, flag);
        else
            pack_scale_codes<4096><<<grid, 256, 0, stream>>>(scales, codes, flag);
        rc = cudaGetLastError();
    }
    if (!rc)
        rc = cudaMemcpyAsync(&invalid, flag, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (!rc)
        rc = cudaStreamSynchronize(stream);
    cudaFree(flag);
    if (rc)
        return cudaGetErrorString(rc);
    return invalid ? "expert scale byte 255 (UE8M0 NaN)" : nullptr;
}

// All E2M1 values, including signed zeros, are exactly representable in half.
__device__ inline float2 native_pair(uint8_t pair) {
    __half2 h = __nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1);
    return __half22float2(h);
}
template <bool Routed> __device__ inline float activation(float x);

// One lane's dot product of a weight word (8 E2M1 values) with its activations.
template <bool Native>
__device__ __forceinline__ float expert_dot(uint32_t bits, const float (&act)[8]) {
    float dot = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint8_t byte = bits >> (8 * j);
        float2 f = Native ? native_pair(byte) : __bfloat1622float2(fp4_pair(byte));
        dot = fmaf(f.x, act[2 * j], dot);
        dot = fmaf(f.y, act[2 * j + 1], dot);
    }
    return dot;
}

// The accumulation loop with packed scales: a scale byte is base + the next
// 2-bit offset in code, or the original byte on a far row (base 255). A body of
// Unroll chunks forms its dot products before the scales, so that its weight
// and activation loads do not wait for base and code. The fmaf order is that of
// the loop on the original plane.
template <int Rows, int Chunks, int Unroll>
__device__ __forceinline__ void expert_dots_packed(const uint32_t *p, const uint8_t *scales,
                                                   const float *x, int lane,
                                                   const unsigned (&base)[Rows],
                                                   unsigned (&code)[Rows], float (&acc)[Rows]) {
#pragma unroll 1
    for (int m = 0; m < Chunks; m += Unroll) {
        float dots[Unroll][Rows];
#pragma unroll
        for (int n = 0; n < Unroll; n++) {
            if (m + n >= Chunks)
                break;
            int i = lane + 32 * (m + n);
            alignas(16) float act[8];
            memcpy(act, __builtin_assume_aligned(x + i * 8, 16), sizeof(act));
#pragma unroll
            for (int k = 0; k < Rows; k++)
                dots[n][k] = expert_dot<true>(
                    p[(i / 16) * 128 + k * 16 + (lane % 4) * 4 + (lane / 4 % 4)], act);
        }
#pragma unroll
        for (int n = 0; n < Unroll; n++) {
            if (m + n >= Chunks)
                break;
#pragma unroll
            for (int k = 0; k < Rows; k++) {
                unsigned e = base[k] + (code[k] & 3);
                code[k] >>= 2;
                if (__builtin_expect(base[k] == 255, 0))
                    e = scales[((lane + 32 * (m + n)) / 16) * 32 + k * 4 + lane / 4 % 4];
                acc[k] = fmaf(dots[n][k], ue8m0(e), acc[k]);
            }
        }
    }
}

// The expert id selects a matrix on device. No expansion of the 512 banks
// to BF16 and no host/device round trip for routing.
//
// A warp computes Rows neighbouring rows of a panel from one set of activation
// loads. Each lane keeps the same words and columns of every row, so each row's
// partial sums and warp_sum tree are those of the one-row kernel.
//
// codes is the matrix's pack_scale_codes plane (Native only); nullptr reads the
// original scales.
template <bool Second, bool Native = false, int Rows = 1>
__global__ void expert_mv(const uint8_t *w, const uint8_t *scales, const float *x,
                          const Route *route, float *y, int rows, int cols,
                          const uint8_t *codes = nullptr) {
    static_assert(Rows == 1 || (Rows == 2 && Native && !Second));
    if constexpr (Native) {
        rows = Second ? 768 : 4096;
        cols = Second ? 4096 : 768;
    }
    int slot = blockIdx.y,
        r = ((blockIdx.z * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 32) * Rows,
        lane = threadIdx.x & 31;
    int id = route[slot / 10].id[slot % 10], row = id * rows + r;
    const uint32_t *p =
        reinterpret_cast<const uint32_t *>(w) + size_t(row & ~7) * (cols / 8) + (row & 7) * 16;
    scales += (row & ~7) * (cols / 32) + (row & 7) * 4;
    x += (Second ? slot : slot / 10) * cols;
    float acc[Rows] = {};
    if (Native && codes) {
        unsigned base[Rows], code[Rows];
        int g = lane / 4;
#pragma unroll
        for (int k = 0; k < Rows; k++) {
            if constexpr (Second) {
                const uint8_t *plane = codes + id * scale_code_stride(4096);
                memcpy(&code[k], __builtin_assume_aligned(plane + (r + k) * 32 + g * 4, 4), 4);
                base[k] = plane[768 * 32 + r + k];
            } else {
                unsigned long long record;
                memcpy(&record, __builtin_assume_aligned(codes + size_t(row + k) * 8, 8), 8);
                base[k] = record & 255;
                code[k] = record >> scale_code_bit(768, g);
            }
        }
        // W2 in bodies of 3 needs 44 registers.
        expert_dots_packed<Rows, Second ? 16 : 3, Second ? 2 : 3>(p, scales, x, lane, base, code,
                                                                  acc);
    } else {
#pragma unroll 3
        for (int i = lane; i < cols / 8; i += 32) {
            int stripe = (i / 16) * 128;
            // Two vector loads per lane rather than eight strided scalar loads.
            // Both the 768 and 4096 element activation rows are 16-byte aligned.
            alignas(16) float act[8];
            memcpy(act, __builtin_assume_aligned(x + i * 8, 16), sizeof(act));
#pragma unroll
            for (int k = 0; k < Rows; k++) {
                // The panel holds 16 words, or 4 scale bytes, of each row in turn.
                uint32_t bits = p[stripe + k * 16 + (lane % 4) * 4 + (lane / 4 % 4)];
                float coeff = ue8m0(scales[stripe / 4 + k * 4 + lane / 4 % 4]);
                acc[k] = fmaf(expert_dot<Native>(bits, act), coeff, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < Rows; k++) {
        float sum = warp_sum(acc[k]);
        if (!lane) {
            // Preserve the projection's BF16 rounding before the routed activation.
            y[slot * rows + r + k] = Native && !Second ? activation<true>(bf(sum)) : bf(sum);
        }
    }
}

template <bool Routed> __device__ inline float activation(float x) {
    float a = 16.f * tanhf(fmaxf(x, 0.f) / 16.f);
    if (Routed)
        a = bf(a);
    return bf(a * a);
}

template <bool Routed> __global__ void relu2(float *x) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = activation<Routed>(x[i]);
}

template <class T> __global__ void combine(const T *bank, const Route *route, float *latent) {
    int i = blockIdx.x * 256 + threadIdx.x;
    bank += blockIdx.y * 10 * 768;
    latent += blockIdx.y * 768;
    route += blockIdx.y;
    float sum = 0;
    for (int j = 0; j < 10; j++)
        sum = fmaf(route->weight[j], float(bank[j * 768 + i]), sum);
    latent[i] = bf(sum);
}
