#pragma once
#include "low.cuh"
#include <cassert>
#include <utility>
#include <vector>

namespace mixer_decode {
constexpr int mode(int rows) { return rows == 1 || rows == 7 ? 3 : 4; }

struct Matrices {
    low::Matrix q, k, v, gate;
};
struct Weights {
    const BF *beta, *dt, *q, *k, *v;
};
struct Outputs {
    float *q, *k, *v, *gate, *beta, *dt;
};

// Keep one warp per output row and the original BF16 accumulation order.
__global__ void coefficients(Weights weights, const float *x, Outputs y) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    bool dt = r >= 72;
    if (dt)
        r -= 72;
    auto *w = (dt ? weights.dt : weights.beta) + r * D;
    x += blockIdx.y * D;
    float acc = 0;
#pragma unroll 2
    for (int i = lane * 8; i < D; i += 256) {
        alignas(16) BF p[8];
        alignas(16) float in[8];
        memcpy(p, __builtin_assume_aligned(w + i, 16), sizeof(p));
        memcpy(in, __builtin_assume_aligned(x + i, 16), sizeof(in));
#pragma unroll
        for (int j = 0; j < 8; j++)
            acc = fmaf(float(p[j]), in[j], acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        (dt ? y.dt : y.beta)[blockIdx.y * (dt ? 24 : 72) + r] = bf(acc);
}

// All four matrices are D columns wide, with separate data/scale allocations.
// Boundaries fall between blocks for both launch geometries.
template <int B>
__global__ void project(Matrices w, const int8_t *__restrict__ x, const float *__restrict__ xs,
                        Outputs y) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    int offset = r < Q ? 0 : r < Q + K ? Q : r < CONV ? Q + K : CONV;
    auto matrix = r < Q ? w.q : r < Q + K ? w.k : r < CONV ? w.v : w.gate;
    float *out = r < Q ? y.q : r < Q + K ? y.k : r < CONV ? y.v : y.gate;
    int rows = r < Q ? Q : r < Q + K ? K : r < CONV ? V : 1536;
    r -= offset;
    auto data = reinterpret_cast<const uint4 *>(matrix.data) + r * (D / 32);
    auto scales = matrix.scales + r * (D / 32);
    float acc[B] = {};
#pragma unroll
    for (int base = 0; base < D; base += 1024) {
        int i = base + lane * 32;
        uint4 word = __ldcs(data + i / 32);
        float s = float(scales[i / 32]);
#pragma unroll
        for (int k = 0; k < B; ++k) {
            const int8_t *p = x + k * D + i;
            int4 a = q8::load16(p), b = q8::load16(p + 16);
            int dot = low::dot8(word.x, a.x, a.y, 0);
            dot = low::dot8(word.y, a.z, a.w, dot);
            dot = low::dot8(word.z, b.x, b.y, dot);
            dot = low::dot8(word.w, b.z, b.w, dot);
            acc[k] = fmaf(float(dot), s * xs[k * (D / 64) + i / 64], acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < B; ++k) {
        float sum = warp_sum(acc[k]);
        if (!lane)
            out[k * rows + r] = bf(sum);
    }
}

__global__ void convolve(Weights w, Outputs y, float *history, const Lane *lanes, int n,
                         int offset) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int first = blockIdx.y * n;
    int width = c < Q ? Q : c < Q + K ? K : V;
    int j = c < Q ? c : c < Q + K ? c - Q : c - Q - K;
    auto *weights = (c < Q ? w.q : c < Q + K ? w.k : w.v) + 4 * j;
    auto *proj = (c < Q ? y.q : c < Q + K ? y.k : y.v) + first * width + j;
    if (lanes)
        history = lanes[first].history + offset;
    history += c;
    float a = history[0], b = history[CONV], d = history[2 * CONV];
    for (int t = 0; t < n; ++t) {
        float u = proj[t * width];
        float z = a * float(weights[0]) + b * float(weights[1]) + d * float(weights[2]) +
                  u * float(weights[3]);
        proj[t * width] = bf(z * sigmoid(z));
        a = b;
        b = d;
        d = u;
        if (t + 1 < n) {
            float *saved = history + (t + 1) * TAP_BANK;
            saved[0] = a;
            saved[CONV] = b;
            saved[2 * CONV] = d;
        }
    }
    history[0] = a;
    history[CONV] = b;
    history[2 * CONV] = d;
}

template <int B>
inline void launch(int mode, Matrices w, Weights a, const float *x, const int8_t *in,
                   const float *scales, Outputs y, float *h, const Lane *lanes, int n, int offset) {
    static_assert(B >= 1 && B <= DECODE_ROWS && D == 3072);
    assert(mode >= 1 && mode <= 4 && n > 0 && B % n == 0 && (lanes || n == B));
    if (mode == 2) {
        matvec<<<dim3(9, B), 256>>>(a.beta, x, y.beta, 72, D);
        matvec<<<dim3(3, B), 256>>>(a.dt, x, y.dt, 24, D);
    } else {
        coefficients<<<dim3(12, B), 256>>>(a, x, y);
    }
    if (mode == 1) {
        low::gemv<false, B>(w.q, in, scales, y.q, Q, D);
        low::gemv<false, B>(w.k, in, scales, y.k, K, D);
        low::gemv<false, B>(w.v, in, scales, y.v, V, D);
        low::gemv<false, B>(w.gate, in, scales, y.gate, 1536, D);
    } else {
        int warps = mode == 4 ? 8 : 4;
        project<B><<<(CONV + 1536) / warps, warps * 32>>>(w, in, scales, y);
    }
    if (mode == 2) {
        auto reference = [&](float *dst, const BF *weight, int channels, int pos) {
            conv<<<dim3(channels / 256, B / n), 256>>>(
                dst, h + pos, weight, CONV, n, channels,
                !lanes && B > 1 ? h + pos + TAP_BANK : nullptr, TAP_BANK, lanes, offset + pos);
        };
        reference(y.q, a.q, Q, 0);
        reference(y.k, a.k, K, Q);
        reference(y.v, a.v, V, Q + K);
    } else {
        convolve<<<dim3(CONV / 256, B / n), 256>>>(a, y, h, lanes, n, offset);
    }
}
} // namespace mixer_decode

// Instantiate a captured decode graph so that free slots go to the short serial
// kernels before the two bulk weight streamers, expert_mv and the mixer
// projection. Only the priority differs; the dependencies are the captured ones.
// Kernels are told apart by function, not size: a one-row W2 expert grid (960
// blocks) is smaller than a 4096-row low::project (1024) that must stay high.
template <int... B>
inline bool bulk_streamer(const void *f, std::integer_sequence<int, B...>) {
    const void *bulk[] = {reinterpret_cast<const void *>(&expert_mv<false, false>),
                          reinterpret_cast<const void *>(&expert_mv<true, false>),
                          reinterpret_cast<const void *>(&expert_mv<false, true>),
                          reinterpret_cast<const void *>(&expert_mv<false, true, 2>),
                          reinterpret_cast<const void *>(&expert_mv<true, true>),
                          reinterpret_cast<const void *>(
                              &mixer_decode::project<(B < SLOTS ? B + 1 : DECODE_ROWS)>)...};
    for (const void *k : bulk)
        if (f == k)
            return true;
    return false;
}

// The B list is the launched mixer widths: 1..SLOTS and the wide verifier.
inline cudaError_t instantiate_prioritized(cudaGraphExec_t *exec, cudaGraph_t graph) {
    int least = 0, greatest = 0;
    size_t count = 0;
    cudaError_t rc = cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (!rc)
        rc = cudaGraphGetNodes(graph, nullptr, &count);
    std::vector<cudaGraphNode_t> nodes(count);
    if (!rc)
        rc = cudaGraphGetNodes(graph, nodes.data(), &count);
    for (size_t i = 0; !rc && i < count; ++i) {
        cudaGraphNodeType type;
        rc = cudaGraphNodeGetType(nodes[i], &type);
        if (rc || type != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeParams params{};
        rc = cudaGraphKernelNodeGetParams(nodes[i], &params);
        if (rc)
            break;
        cudaKernelNodeAttrValue value{};
        bool bulk = bulk_streamer(params.func, std::make_integer_sequence<int, SLOTS + 1>{});
        value.priority = bulk ? least : greatest;
        rc = cudaGraphKernelNodeSetAttribute(nodes[i], cudaKernelNodeAttributePriority, &value);
    }
    if (rc)
        return rc;
    return cudaGraphInstantiate(exec, graph, cudaGraphInstantiateFlagUseNodePriority);
}
