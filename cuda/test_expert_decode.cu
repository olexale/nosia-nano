#include "ops.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
template <class T> T *allocate(size_t count) {
    T *p;
    assert(!cudaMalloc(&p, sizeof(T) * count));
    return p;
}

__global__ void values(float2 *out) {
    int byte = threadIdx.x;
    out[byte] = __bfloat1622float2(fp4_pair(byte));
    out[byte + 256] = native_pair(byte);
}

__global__ void fill(uint8_t *w, uint8_t *s, float *x, Route *r, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    uint32_t v = (i * 1299827u) ^ (i + 48373u);
    v ^= v >> 13;
    w[i] = v;
    if (i < count / 16)
        s[i] = 116 + v % 9;
    if (i < 8 * 768)
        x[i] = bf((int(v % 255) - 128) / 96.f);
    if (i < 80)
        r[i / 10].id[i % 10] = (i * 13 + i / 10 * 7) % 31;
}

// A second set of scales for both matrices: most rows span 0..3 and fit the
// packed plane, a quarter span 4 or more. Rows are those of the packed panels.
__global__ void narrow(uint8_t *s, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * count)
        return;
    int cols = i < count ? 768 : 4096, at = i % count;
    int row = at / (cols / 4) * 8 + at % 32 / 4;
    unsigned h = (row * 2654435761u) >> 16, v = (i * 2654435761u) >> 20;
    // Spread 8 (far), 4 (just far), 0, 1, 2, then 3 (just packed).
    constexpr unsigned spread[8] = {9, 5, 1, 2, 3, 4, 4, 4};
    s[i] = 116 + (h >> 3) % 4 + v % spread[h % 8];
}

constexpr size_t GUARD = 64;

// The plane is all of codes; nothing may be written past it.
const char *pack(const uint8_t *scales, uint8_t *codes, int experts, int cols) {
    size_t bytes = experts * scale_code_stride(cols);
    // Not 255: that is the base of a far row, which reads the original scales.
    assert(!cudaMemset(codes, 0x55, bytes));
    assert(!cudaMemset(codes + bytes, 0xa5, GUARD));
    const char *error = pack_scale_plane(scales, codes, experts, cols);
    uint8_t guard[GUARD];
    assert(!cudaMemcpy(guard, codes + bytes, GUARD, cudaMemcpyDeviceToHost));
    for (uint8_t byte : guard)
        assert(byte == 0xa5);
    return error;
}

// One 255 anywhere in the scales is an error: every byte of the first panel
// (all stripes, rows and blocks), then the ends of both experts.
void rejects_nan(int cols) {
    constexpr int experts = 2;
    size_t each = size_t(scale_code_rows(cols)) * (cols / 32), count = experts * each;
    std::vector<uint8_t> host(count);
    for (size_t i = 0; i < count; i++)
        host[i] = i * 37 % 255;
    uint8_t *s = allocate<uint8_t>(count);
    uint8_t *codes = allocate<uint8_t>(experts * scale_code_stride(cols) + GUARD);
    assert(!cudaMemcpy(s, host.data(), count, cudaMemcpyHostToDevice));
    assert(!pack(s, codes, experts, cols));
    std::vector<size_t> positions{each - 1, each, count - 1};
    for (int i = 0; i < cols / 4; i++)
        positions.push_back(i);
    for (size_t i : positions) {
        assert(!cudaMemset(s + i, 255, 1));
        const char *error = pack(s, codes, experts, cols);
        assert(error && strstr(error, "255"));
        assert(!cudaMemset(s + i, host[i], 1));
        assert(!pack(s, codes, experts, cols));
    }
    cudaFree(s);
    cudaFree(codes);
}

struct Test {
    static constexpr int experts = 80;
    static constexpr int weights = experts * 768 * 4096 / 2;
    uint8_t *w = allocate<uint8_t>(2 * weights), *s = allocate<uint8_t>(2 * weights / 16);
    float *x = allocate<float>(8 * 768);
    Route *r = allocate<Route>(8);
    static constexpr size_t outputs = 8 * 10 * (4096 + 768);
    float *y = allocate<float>(outputs + GUARD);
    // Packed scale planes of W1 and W2.
    uint8_t *codes[2] = {allocate<uint8_t>(experts * scale_code_stride(768) + GUARD),
                         allocate<uint8_t>(experts * scale_code_stride(4096) + GUARD)};

    Test() {
        fill<<<2 * weights / 256, 256>>>(w, s, x, r, 2 * weights);
        assert(!cudaDeviceSynchronize());
        pack_planes();
    }

    // Call after every change of the scales.
    void pack_planes() {
        assert(!pack(s, codes[0], experts, 768));
        assert(!pack(s + weights / 16, codes[1], experts, 4096));
    }

    // The base bytes of the narrow data must show rows of both kinds, mostly packed.
    void check_kinds() {
        for (int cols : {768, 4096}) {
            size_t stride = scale_code_stride(cols);
            std::vector<uint8_t> plane(experts * stride);
            assert(!cudaMemcpy(plane.data(), codes[cols == 4096], plane.size(),
                               cudaMemcpyDeviceToHost));
            int rows = scale_code_rows(cols), far = 0;
            for (int e = 0; e < experts; e++)
                for (int row = 0; row < rows; row++) {
                    size_t at = cols == 768 ? size_t(row) * 8 : size_t(rows) * 32 + row;
                    far += plane[e * stride + at] == 255;
                }
            assert(far > 0 && far < experts * rows / 2);
        }
    }

    void routes(int shared) {
        Route host[8]{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 10; ++j) {
                int k = (j + i * 7) % 10;
                host[i].id[j] = k < shared ? k : i * 10 + k;
            }
        assert(!cudaMemcpy(r, host, sizeof(host), cudaMemcpyHostToDevice));
    }

    // Modes: 0 is the reference, 1 and 2 are one row per warp, 3 is the launches
    // of expert_pair in engine.cu. packed applies to the native modes.
    void run(int batch, int mode, bool draft = false, bool packed = false) {
        assert(!draft || batch == 1);
        dim3 up = draft ? dim3(512, 10) : dim3(32, 10 * batch, 16);
        dim3 down = draft ? dim3(96, 10) : dim3(4, 10 * batch, 24);
        auto *z = y + batch * 10 * 4096;
        if (mode == 2) {
            if (batch == 1) {
                up = dim3(512, 10);
                down = dim3(96, 10);
            } else if (batch == 8)
                down = dim3(8, 80, 12);
        }
        const uint8_t *up_codes = packed ? codes[0] : nullptr;
        const uint8_t *down_codes = packed ? codes[1] : nullptr;
        if (mode) {
            if (mode == 3 && batch >= 2 && !draft) {
                up.x /= 2;
                expert_mv<false, true, 2><<<up, 256>>>(w, s, x, r, y, 4096, 768, up_codes);
            } else {
                expert_mv<false, true><<<up, 256>>>(w, s, x, r, y, 4096, 768, up_codes);
            }
            expert_mv<true, true><<<down, 256>>>(w + weights, s + weights / 16, y, r, z, 768, 4096,
                                                 down_codes);
        } else {
            expert_mv<false><<<up, 256>>>(w, s, x, r, y, 4096, 768);
            relu2<true><<<160 * batch, 256>>>(y);
            expert_mv<true><<<down, 256>>>(w + weights, s + weights / 16, y, r, z, 768, 4096);
        }
    }

    void compare(int batch, int modes = 2) {
        size_t bytes = sizeof(float) * batch * 10 * (4096 + 768);
        std::vector<uint8_t> expected(bytes), actual(bytes);
        run(batch, false);
        assert(!cudaMemcpy(expected.data(), y, bytes, cudaMemcpyDeviceToHost));
        for (int mode = 1; mode < modes; ++mode) {
            for (bool draft : {false, true}) {
                if (draft && batch != 1)
                    continue;
                for (bool packed : {false, true}) {
                    assert(!cudaMemset(y, 255, sizeof(float) * (outputs + GUARD)));
                    run(batch, mode, draft, packed);
                    assert(!cudaMemcpy(actual.data(), y, bytes, cudaMemcpyDeviceToHost));
                    assert(expected == actual);
                    actual.back() ^= 1;
                    assert(expected != actual);
                    uint8_t guard[GUARD];
                    assert(!cudaMemcpy(guard, reinterpret_cast<uint8_t *>(y) + bytes, GUARD,
                                       cudaMemcpyDeviceToHost));
                    for (uint8_t byte : guard)
                        assert(byte == 255);
                }
            }
        }
    }

    float time(int batch, int mode) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        run(batch, mode);
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        assert(!cudaGraphInstantiate(&exec, graph, 0));
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaEventRecord(a, cudaStreamPerThread));
        constexpr int rounds = 40;
        for (int i = 0; i < rounds; i++)
            assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaEventRecord(b, cudaStreamPerThread));
        assert(!cudaEventSynchronize(b));
        float ms;
        assert(!cudaEventElapsedTime(&ms, a, b));
        assert(!cudaGraphExecDestroy(exec));
        assert(!cudaGraphDestroy(graph));
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
        return ms * 1000 / rounds;
    }

    ~Test() {
        cudaFree(w);
        cudaFree(s);
        cudaFree(x);
        cudaFree(r);
        cudaFree(y);
        cudaFree(codes[0]);
        cudaFree(codes[1]);
    }
};
} // namespace

int main() {
    float2 table[512], *d = allocate<float2>(512);
    values<<<1, 256>>>(d);
    assert(!cudaMemcpy(table, d, sizeof(table), cudaMemcpyDeviceToHost));
    assert(!memcmp(table, table + 256, 256 * sizeof(float2)));
    cudaFree(d);
    for (int cols : {768, 4096})
        rejects_nan(cols);
    Test t;
    for (int batch = 1; batch <= 8; batch++)
        t.compare(batch);
    constexpr int modes = 4;
    for (int shared : {0, 3, 6, 10}) {
        t.routes(shared);
        for (int batch = 1; batch <= 8; batch++)
            t.compare(batch, modes);
        if (std::getenv("NANO_BENCH_TILES"))
            for (int batch : {1, 8})
                for (int i = 0; i < 16; i++)
                    for (int mode : {1 + i % 2, 2 - i % 2}) {
                        printf("shared=%d rows=%d run=%d mode=%d us=%.3f\n",
                               shared, batch, i, mode, t.time(batch, mode));
                    }
    }
    narrow<<<(t.weights / 8 + 255) / 256, 256>>>(t.s, t.weights / 16);
    t.pack_planes();
    t.check_kinds();
    for (int shared : {0, 3, 6, 10}) {
        t.routes(shared);
        for (int batch = 1; batch <= 8; batch++)
            t.compare(batch, modes);
    }
    fill<<<2 * t.weights / 256, 256>>>(t.w, t.s, t.x, t.r, 2 * t.weights);
    t.pack_planes();
    puts("Expert decode: E2M1 pairs, activation and W2 bitwise equal for rows 1..8 and MTP draft, "
         "also with two W1 rows per warp and packed scales (near and far rows); "
         "scale byte 255 rejected");
    if (std::getenv("NANO_BENCH_EXPERT"))
        for (int batch : {1, 2, 3, 4, 6, 8})
            for (int i = 0; i < 7; i++) {
                float us[2];
                for (int j : {i % 2, 1 - i % 2})
                    us[j] = t.time(batch, j);
                printf("rows=%d run=%d reference_us=%.3f native_us=%.3f\n", batch, i, us[0], us[1]);
            }
}
