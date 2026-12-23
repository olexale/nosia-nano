#include "ops.cuh"
#include "batched_bf16.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int layers = 8, modes[] = {0, 1, 2, 4, 8};
constexpr int matrix = D * (512 + 768 + 768), results = 512 + 768 + D;
// The router, down and up matrices of one layer, and the guard after each plane.
constexpr int shapes[3][2] = {{512, D}, {768, D}, {D, 768}}, guard = 128;

template <typename T> T *allocate(size_t n) {
    T *d;
    assert(!cudaMalloc(&d, n * sizeof(T)));
    return d;
}

__global__ void fill(BF *weights, float *input, int n, int phase) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned bits = (unsigned(i) + phase * 7891u) * 0x9e3779b9u;
    bits ^= bits >> 14;
    float x = float(int(bits % 4095) - 2047) / 257.f;
    weights[i] = BF(x / (1 + (i / 3072) % 31));
    if (i < n)
        input[i] = i % 31 ? bf(x * (1 + i % 3)) : 0.f;
}

// CPU oracle for a few boundary rows of each projection. Accumulate in
// the reference warp's exact order, rounding only the two latent outputs.
float dot(const BF *w, const float *x, int cols, bool full) {
    float acc[32] = {};
    for (int i = 0; i < cols; ++i) {
        int lane = (i / 8) % 32;
        acc[lane] = std::fma(float(w[i]), x[i], acc[lane]);
    }
    for (int d = 16; d; d >>= 1)
        for (int i = 0; i < d; ++i)
            acc[i] += acc[i + d];
    return full ? acc[0] : float(BF(acc[0]));
}

struct Bits {
    size_t escaped = 0, packed = 0, clean_rows = 0, zero = 0, negative_zero = 0, subnormal = 0,
           far = 0, special = 0, boundary = 0;
};

uint16_t bits_of(BF value) {
    uint16_t h;
    memcpy(&h, &value, sizeof(h));
    return h;
}

// Rows cycle through: no escapes; every kind of escape among ordinary weights;
// one escape; zeros and subnormals only; and one large weight with all others
// more than 14 exponents below it, so only escaped weights reach the result.
void escapes(BF *out, int rows, int cols) {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            unsigned mix = (unsigned(r * cols + c) + 1u) * 0x9e3779b9u;
            mix ^= mix >> 14;
            unsigned sign = (mix >> 7 & 1) << 15, mantissa = mix & 127;
            unsigned exponent = 120 + (mix >> 8) % 8, h = sign | exponent << 7 | mantissa;
            int kind = r % 5;
            if (kind == 0)
                h = sign | (113 + (mix >> 8) % 15) << 7 | mantissa;
            if (kind == 1) {
                const unsigned special[] = {0,
                                            0x8000,
                                            sign | (1 + mantissa % 127),
                                            sign | 112u << 7 | mantissa,
                                            sign | 113u << 7 | mantissa,
                                            sign | (1 + (mix >> 16) % 100) << 7 | mantissa};
                if ((c + r) % 11 < 6)
                    h = special[(c + r) % 11];
            }
            if (kind == 2 && c == 1 + (r * 37) % (cols - 1))
                h = r % 2 ? 0x8000 : sign | 90u << 7 | mantissa;
            if (kind == 3)
                h = sign | (c % 3 ? mantissa : 0);
            if (kind == 4)
                h = sign | (100 + (mix >> 8) % 13) << 7 | mantissa;
            // The row base; kind 4 gives it a zero input.
            if (c == 0 && kind != 3)
                h = 127u << 7 | mantissa;
            uint16_t value = uint16_t(h);
            memcpy(out + size_t(r) * cols + c, &value, sizeof(value));
        }
}

// CPU oracle for the whole plane: sign+mantissa bytes, offset nibbles, row bases.
std::vector<uint8_t> encode(const BF *w, int rows, int cols, Bits &seen) {
    size_t stride = batched_bf16::row_bytes(cols);
    std::vector<uint8_t> plane(rows * (stride + 1));
    for (int r = 0; r < rows; ++r) {
        const BF *row = w + size_t(r) * cols;
        int top = 0;
        bool clean = true;
        for (int c = 0; c < cols; ++c) {
            int e = bits_of(row[c]) >> 7 & 255;
            if (e != 255)
                top = std::max(top, e);
        }
        for (int c = 0; c < cols; ++c) {
            unsigned h = bits_of(row[c]);
            int e = h >> 7 & 255, offset = top - e;
            seen.zero += h == 0;
            seen.negative_zero += h == 0x8000;
            seen.subnormal += !e && (h & 127);
            seen.special += e == 255;
            seen.far += e && e != 255 && offset > 14;
            seen.boundary += e && offset == 14;
            if (!e || e == 255 || offset > 14)
                offset = 15;
            (offset == 15 ? seen.escaped : seen.packed)++;
            clean &= offset != 15;
            uint8_t *chunk = plane.data() + r * stride + c / 256 * 384;
            chunk[c % 256] = uint8_t((h >> 8 & 0x80) | (h & 0x7f));
            chunk[256 + c % 256 / 2] |= uint8_t(offset << (4 * (c % 2)));
        }
        seen.clean_rows += clean;
        plane[rows * stride + r] = uint8_t(top);
    }
    return plane;
}

struct Test {
    BF *weights = allocate<BF>(layers * matrix);
    float *inputs = allocate<float>(layers * 8 * (D + 768));
    float *outputs = allocate<float>(layers * 8 * results + guard);
    uint8_t *planes[layers][3]{};
    size_t exact = 0;
    cudaGraphExec_t graphs[5]{};
    int checked = 0;

    template <int Batch> void run(int mode) {
        for (int i = 0; i < layers; ++i) {
            const BF *router = weights + i * matrix, *down = router + 512 * D;
            const BF *up = down + 768 * D;
            const float *shortcut = inputs + i * Batch * (D + 768);
            const float *latent = shortcut + Batch * D;
            float *score = outputs + i * Batch * results, *z = score + Batch * 512;
            float *extra = z + Batch * 768;
            if (!mode) {
                matvec<true><<<dim3(64, Batch), 256>>>(router, shortcut, score, 512, D);
                matvec<<<dim3(96, Batch), 256>>>(down, shortcut, z, 768, D);
                matvec<<<dim3(D / 8, Batch), 256>>>(up, latent, extra, D, 768);
            } else {
                batched_bf16::project<Batch>(mode, router, down, shortcut, score, z);
                batched_bf16::expand<Batch>(mode, up, latent, extra);
            }
        }
    }

    template <int Batch> void capture() {
        for (int k = 0; k < 5; ++k) {
            if (graphs[k])
                assert(!cudaGraphExecDestroy(graphs[k]));
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            run<Batch>(modes[k]);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[k], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void verify(int n, int phase) {
        int count = n * layers * (D + 768);
        fill<<<layers * matrix / 256, 256>>>(weights, inputs, count, phase);
        assert(!cudaGetLastError());
        std::vector<float> x(count), ref(layers * n * results), got(ref.size());
        std::vector<BF> w(matrix);
        assert(!cudaMemcpy(x.data(), inputs, count * sizeof(float), cudaMemcpyDeviceToHost));
        assert(!cudaMemcpy(w.data(), weights, matrix * sizeof(BF), cudaMemcpyDeviceToHost));
        for (int k = 0; k < 5; ++k) {
            size_t bytes = ref.size() * sizeof(float);
            assert(!cudaMemset(outputs, 81 + k, layers * 8 * results * sizeof(float)));
            assert(!cudaGraphLaunch(graphs[k], cudaStreamPerThread));
            assert(!cudaMemcpy(got.data(), outputs, bytes, cudaMemcpyDeviceToHost));
            if (!k) {
                ref = got;
                for (float value : ref)
                    assert(std::isfinite(value));
                for (int b = 0; b < n; ++b) {
                    for (int j : {0, 1, 511, 512, 1279, 1280, 1281, results - 1}) {
                        int start = j < 512 ? 0 : j < 1280 ? 512 : 1280;
                        int rows = j < 512 ? 512 : j < 1280 ? 768 : D;
                        int width = j < 1280 ? D : 768;
                        int index = start * n + b * rows + (j - start);
                        int offset = start * D + (j - start) * width;
                        const float *src = x.data() + (j < 1280 ? 0 : D * n) + b * width;
                        float value = dot(w.data() + offset, src, width, j < 512);
                        assert(!memcmp(&ref[index], &value, sizeof(value)));
                    }
                }
            } else {
                assert(!memcmp(ref.data(), got.data(), bytes));
                checked += int(got.size());
            }
            if (n < 8) {
                unsigned char last;
                assert(!cudaMemcpy(&last, outputs + got.size(), 1, cudaMemcpyDeviceToHost));
                assert(last == 81 + k);
            }
        }
    }

    void bench(int n) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        constexpr int rounds = 4;
        for (int run = -1; run < 10; ++run) {
            for (int i = 0; i < 5; ++i) {
                int k = (run + 5 + i) % 5;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                for (int r = 0; r < rounds; ++r)
                    assert(!cudaGraphLaunch(graphs[k], cudaStreamPerThread));
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("batch=%d run=%d tile=%d us=%.4f\n", n, run, modes[k],
                           1000 * ms / (layers * rounds));
            }
        }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }

    // Returns the plane as packed on the device.
    std::vector<uint8_t> pack_checked(const BF *host, int layer, int j, Bits &seen) {
        int rows = shapes[j][0], cols = shapes[j][1];
        size_t offset = j == 0 ? 0 : j == 1 ? size_t(512) * D : size_t(1280) * D;
        size_t bytes = batched_bf16::plane_bytes(rows, cols);
        assert(!cudaMemset(planes[layer][j], 0xa5, bytes + guard));
        batched_bf16::pack(weights + layer * matrix + offset, planes[layer][j], rows, cols);
        assert(!cudaGetLastError());
        std::vector<uint8_t> got(bytes + guard);
        assert(!cudaMemcpy(got.data(), planes[layer][j], got.size(), cudaMemcpyDeviceToHost));
        auto want = encode(host + offset, rows, cols, seen);
        assert(want.size() <= bytes);
        assert(!memcmp(got.data(), want.data(), want.size()));
        for (size_t i = bytes; i < got.size(); ++i)
            assert(got[i] == 0xa5);
        return got;
    }

    static int nibble(const std::vector<uint8_t> &plane, int r, int c, int cols) {
        size_t at = r * batched_bf16::row_bytes(cols) + c / 256 * 384 + 256 + c % 256 / 2;
        return plane[at] >> (4 * (c % 2)) & 15;
    }

    // The engine's limits: a tile per batch, two tiles of 4 at batch 8.
    template <int Batch> void run_packed(bool first, bool down) {
        constexpr int limit = Batch >= 8 ? 4 : Batch;
        for (int i = 0; i < layers; ++i) {
            const BF *router = weights + i * matrix, *mid = router + 512 * D;
            const BF *up = mid + 768 * D;
            const float *shortcut = inputs + i * Batch * (D + 768);
            const float *latent = shortcut + Batch * D;
            float *score = outputs + i * Batch * results, *z = score + Batch * 512;
            float *extra = z + Batch * 768;
            batched_bf16::launch<Batch, limit, false>(
                router, mid, shortcut, score, z, cudaStreamPerThread,
                first ? planes[i][0] : nullptr, down ? planes[i][1] : nullptr);
            batched_bf16::launch<Batch, limit, true>(up, nullptr, latent, extra, nullptr,
                                                     cudaStreamPerThread,
                                                     first ? planes[i][2] : nullptr);
        }
    }

    std::vector<float> results_of(cudaGraphExec_t exec, int n, int fill_byte) {
        std::vector<float> got(layers * n * results + guard);
        assert(!cudaMemset(outputs, fill_byte, got.size() * sizeof(float)));
        assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaMemcpy(got.data(), outputs, got.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
        auto *tail = reinterpret_cast<const unsigned char *>(got.data() + layers * n * results);
        for (size_t i = 0; i < guard * sizeof(float); ++i)
            assert(tail[i] == fill_byte);
        got.resize(layers * n * results);
        return got;
    }

    template <class F> cudaGraphExec_t record(F launches) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        launches();
        assert(!cudaGetLastError());
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        assert(!cudaGraphInstantiate(&exec, graph, 0));
        assert(!cudaGraphDestroy(graph));
        return exec;
    }

    template <int Batch = 1> void compare_packed() {
        // Column 0 holds the row base: a zero input there leaves the result of
        // escape rows of kind 4 to their escaped weights alone.
        for (int i = 0; i < layers; ++i)
            for (int b = 0; b < Batch; ++b) {
                float *shortcut = inputs + i * Batch * (D + 768);
                assert(!cudaMemset(shortcut + b * D, 0, sizeof(float)));
                assert(!cudaMemset(shortcut + Batch * D + b * 768, 0, sizeof(float)));
            }
        auto reference = record([&] { run<Batch>(0); });
        // Both planes, none, and each half of the pair a projection needs.
        cudaGraphExec_t execs[] = {record([&] { run_packed<Batch>(true, true); }),
                                   record([&] { run_packed<Batch>(false, false); }),
                                   record([&] { run_packed<Batch>(true, false); }),
                                   record([&] { run_packed<Batch>(false, true); })};
        auto want = results_of(reference, Batch, 31);
        for (float value : want)
            assert(std::isfinite(value));
        for (int k = 0; k < 4; ++k) {
            auto got = results_of(execs[k], Batch, 32 + k);
            assert(!memcmp(want.data(), got.data(), want.size() * sizeof(float)));
            exact += got.size();
        }

        // Equal results cannot show that the planes were read. Double every
        // packed weight through the row bases: all three outputs must change,
        // while a projection with only one of its planes must not read it.
        auto shift = [&](int delta) {
            for (int i = 0; i < layers; ++i)
                for (int j = 0; j < 3; ++j) {
                    int rows = shapes[j][0];
                    uint8_t *base = planes[i][j] + rows * batched_bf16::row_bytes(shapes[j][1]);
                    std::vector<uint8_t> host(rows);
                    assert(!cudaMemcpy(host.data(), base, rows, cudaMemcpyDeviceToHost));
                    for (auto &b : host)
                        b = uint8_t(b ? b + delta : 0);
                    assert(!cudaMemcpy(base, host.data(), rows, cudaMemcpyHostToDevice));
                }
        };
        shift(1);
        auto changed = results_of(execs[0], Batch, 36);
        for (int i = 0; i < layers; ++i)
            for (int begin : {0, 512, 1280}) {
                int rows = begin == 0 ? 512 : begin == 512 ? 768 : D;
                size_t at = size_t(i * Batch * results + begin * Batch);
                assert(memcmp(&want[at], &changed[at], size_t(Batch) * rows * sizeof(float)));
            }
        for (int k = 2; k < 4; ++k) {
            auto got = results_of(execs[k], Batch, 37);
            // Expand needs only the first plane, so compare the projections.
            for (int i = 0; i < layers; ++i)
                assert(!memcmp(&want[i * Batch * results], &got[i * Batch * results],
                               size_t(Batch) * 1280 * sizeof(float)));
        }
        shift(-1);

        assert(!cudaGraphExecDestroy(reference));
        for (auto exec : execs)
            assert(!cudaGraphExecDestroy(exec));
        if constexpr (Batch < 8)
            compare_packed<Batch + 1>();
    }

    void packed() {
        int count = 8 * layers * (D + 768);
        fill<<<layers * matrix / 256, 256>>>(weights, inputs, count, 3);
        assert(!cudaGetLastError());
        std::vector<BF> w(matrix);
        Bits seen;
        for (int i = 0; i < layers; ++i) {
            size_t offset = 0;
            for (int j = 0; j < 3; ++j) {
                escapes(w.data() + offset, shapes[j][0], shapes[j][1]);
                offset += size_t(shapes[j][0]) * shapes[j][1];
            }
            // Distinct layers: flip the signs of every other one.
            if (i % 2)
                for (BF &value : w) {
                    uint16_t h = bits_of(value) ^ 0x8000;
                    memcpy(&value, &h, sizeof(h));
                }
            assert(!cudaMemcpy(weights + i * matrix, w.data(), matrix * sizeof(BF),
                               cudaMemcpyHostToDevice));
            for (int j = 0; j < 3; ++j) {
                size_t bytes = batched_bf16::plane_bytes(shapes[j][0], shapes[j][1]);
                planes[i][j] = allocate<uint8_t>(bytes + guard);
                auto plane = pack_checked(w.data(), i, j, seen);
                int rows = shapes[j][0], cols = shapes[j][1];
                size_t escaped = 0;
                for (int r = 0; r < rows; ++r)
                    for (int c = 0; c < cols; ++c)
                        escaped += nibble(plane, r, c, cols) == 15;
                assert(escaped && escaped < size_t(rows) * cols);
            }
        }
        assert(seen.escaped && seen.packed && seen.clean_rows && seen.zero && seen.negative_zero &&
               seen.subnormal && seen.far && seen.boundary && !seen.special);
        compare_packed();

        // Inf and NaN are escapes and do not raise the row base. Pack only: w
        // still holds the last layer.
        const uint16_t special[] = {0x7f80, 0xff80, 0x7fc0, 0xffff};
        for (int k = 0; k < 4; ++k)
            memcpy(&w[D + 1 + k * 257], &special[k], sizeof(uint16_t));
        assert(!cudaMemcpy(weights + (layers - 1) * matrix, w.data(), matrix * sizeof(BF),
                           cudaMemcpyHostToDevice));
        Bits inf;
        auto plane = pack_checked(w.data(), layers - 1, 0, inf);
        assert(inf.special == 4);
        for (int k = 0; k < 4; ++k)
            assert(nibble(plane, 1, 1 + k * 257, D) == 15);
        assert(plane[512 * batched_bf16::row_bytes(D) + 1] == 127);
    }

    template <int N = 1> void test() {
        capture<N>();
        verify(N, 1);
        verify(N, 2);
        if (std::getenv("NANO_BENCH_BF16"))
            bench(N);
        if constexpr (N < 8)
            test<N + 1>();
    }

    ~Test() {
        for (auto graph : graphs)
            assert(!cudaGraphExecDestroy(graph));
        assert(!cudaFree(weights));
        assert(!cudaFree(inputs));
        assert(!cudaFree(outputs));
        for (auto &layer : planes)
            for (auto *plane : layer)
                assert(!cudaFree(plane));
    }
};
} // namespace

int main() {
    Test t;
    t.test();
    t.packed();
    // tests/batched_bf16.py reads a benchmark log line by line.
    if (!std::getenv("NANO_BENCH_BF16"))
        printf("BF16 packed 12-bit projections: %zu values exact; planes, escapes, fallback, "
               "batches 1..8 OK\n",
               t.exact);
    printf("BF16 routing and latent projections: %d values exact; CPU, graph replay, batches 1..8 "
           "OK\n",
           t.checked);
}
