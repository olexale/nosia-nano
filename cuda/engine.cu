#include "mtp.cuh"
#include "suffix.cuh"
#include "sparse_draft.cuh"
#include "prefill.cuh"
#include "q8.cuh"
#include "fused_q8.cuh"
#include "low.cuh"
#include "shared_int4.cuh"
#include "head.cuh"
#include "head_projection.cuh"
#include "decode_heads.cuh"
#include "mixer_decode.cuh"
#include "filter.cuh"
#include "advanced.cuh"
#include "long.cuh"
#include "select.cuh"
#include "sparse.cuh"
#ifdef NANO_PAGED_CONTEXT
#include "pages.cuh"
#endif
#include "batched_bf16.cuh"
#include "routing.cuh"
#include "pack_lanes.cuh"
#include "gate_packing.cuh"
#include "route_tiles.cuh"
#include "latent.cuh"
#include "vision.cuh"
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

// Host descriptors, in the order checked by Builder::layer in weights.rs.
struct Layer {
    uint32_t kind, slot;
    uint64_t w[20];
};
static_assert(sizeof(Layer) == 168);
constexpr size_t cache_bytes(int capacity) { return size_t(capacity) * 9 * 640 * sizeof(BF); }
constexpr int LP_TILE = 256;
constexpr size_t SCRATCH_BYTES =
    std::max(size_t(SELECT_BYTES), LP_TILE *size_t(VOCAB) * sizeof(float));

constexpr int VERIFY = 6, DRAFT_GRAPH = VERIFY + 1, GRAPHS = 2 * VERIFY;
constexpr int SPARSE_DRAFT_GRAPH = GRAPHS; // captured on demand, staged pairs only
// The strongest requirement in a batch wins. A single filtered row with
// k > 64 needs the full sort even if all other rows can take the shortcut.
enum class Filter { Off, Partial, Full };
constexpr int GRAPH_SETS = 9; // dense, compact sparse, full sparse × three filter paths
static Filter filter_kind(sampling::Options opt, bool partial) {
    if (!opt.filtered())
        return Filter::Off;
    return partial && opt.top_k >= 1 && opt.top_k <= sampling::max_partial ? Filter::Partial
                                                                           : Filter::Full;
}
static_assert(VERIFY <= SLOTS);
struct Workspace {
    // Bank zero holds live state. The remaining banks allow partial acceptance.
    float recurrent_state[VERIFY * GDP_BANK];
    float history[VERIFY * TAP_BANK];
    int allow_eos;
    Rows<1> row;
    Rows<DECODE_ROWS> verify;
    int8_t input[DECODE_ROWS * 12288];
    float scales[DECODE_ROWS * 12288 / 64];
    struct Step {
        uint32_t ids[DECODE_ROWS];
        int position;
        int draft_position[VERIFY - 1];
        Lane lanes[DECODE_ROWS];
    } step;
    float logits[DECODE_ROWS * VOCAB];
    int candidates[DECODE_ROWS * head::count];
    int winners[DECODE_ROWS * 256];
    struct Result {
        int token[DECODE_ROWS], committed;
        int lengths[DECODE_ROWS / 2];
        uint32_t proposals[SLOTS / 2];
    } result;
    uint32_t proposal;
    alignas(16) float paired_hidden[DECODE_ROWS / 2 * D];
    Lane paired_lanes[DECODE_ROWS / 2];
    uint32_t paired_ids[DECODE_ROWS / 2];
    struct Errors {
        int target[DECODE_ROWS], draft[DECODE_ROWS > SLOTS ? SLOTS : 1];
    } errors;
    alignas(16) float last[D], hidden[DECODE_ROWS * D];
    DraftList list;
    sampling::Options sampling;
    sampling::Candidate draws[SLOTS * sampling::blocks];
    SparseDraft sparse;
};
struct Snapshot {
    float state[GDP_BANK], history[TAP_BANK], last[D];
    float logits[VOCAB];
};
// Bank zero holds the unaligned prompt endpoint. The other banks hold up to
// four intermediate checkpoints and the last complete window.
constexpr int SNAPSHOTS = 6;
static_assert(sizeof(Snapshot) <= (32ULL << 20));
#ifdef NANO_PAGED_CONTEXT
static constexpr size_t MAX_SESSIONS = 2;
extern "C" size_t nc_paged_bytes() { return PagedCache::total_bytes(); }
static_assert(cache_bytes(CONTEXT) == PagedCache::bytes);
#else
static constexpr size_t MAX_SESSIONS = SLOTS;
#endif
struct Session {
#ifdef NANO_PAGED_CONTEXT
    PagedCache pages;

#endif
    Workspace *ws = nullptr;
    BF *data = nullptr;
    Snapshot *saved = nullptr;
    size_t lengths[SNAPSHOTS]{};
    int banks = SNAPSHOTS;
    std::unique_ptr<uint32_t[]> ids;
    cudaGraphExec_t graphs[GRAPH_SETS][GRAPHS + 1]{};
    int capacity = 0, pos = 0, allow = 0, exact = 0, cloned = 0, prompt_length = 0;
    bool ready = false, resumed = false;
    bool greedy = false; // Unfiltered sampling can also have Filter::Off.
    Filter filter = Filter::Off;
    int bank(size_t length) const {
        for (int i = 0; i < banks; ++i)
            if (lengths[i] == length && length)
                return i;
        return -1;
    }
    bool has_checkpoint(size_t length) const {
        return bank(length) >= 0 && (length % WINDOW == 0 || length == size_t(exact));
    }
    BF *keys() const { return data + kv_offset(9, capacity); }
    Lane lane() const {
        return {ws->recurrent_state, ws->history, data, keys(), ws, capacity, pos, allow};
    }
};
// matvec reads the final normalized row with aligned vector loads.
static_assert(offsetof(Workspace, last) % 16 == 0);

// Captured graphs are shared across requests. Read the current session's
// settings on device, including for the second row of a speculative pair.
template <bool Multi> __global__ void filter_rows(Workspace *s, sampling::Filters *filters) {
    int row = threadIdx.x;
    const auto &lane = s->step.lanes[row];
    auto *ws = Multi ? lane.workspace : s;
    int pos = Multi ? lane.position : s->step.position + row;
    filters->rows[row] = {ws->sampling, pos < ws->allow_eos};
}
template <bool Last, bool Multi>
__global__ void sample_target(Workspace *s, const sampling::Candidate *cuts) {
    int row = blockIdx.y;
    const auto &lane = s->step.lanes[row];
    auto *ws = Multi ? lane.workspace : s;
    int pos = Multi ? lane.position : s->step.position + row;
    sampling::draw<Last>(ws->sampling, pos, pos < ws->allow_eos, s->logits + row * VOCAB,
                         s->draws + row * sampling::blocks, s->result.token + row,
                         cuts ? cuts + row : nullptr);
}
template <int Batch, bool Multi = false>
static cudaError_t sample(Workspace *s, void *scratch, Filter kind) {
    static_assert(Batch <= SLOTS);
    auto *filters = kind == Filter::Off ? nullptr : static_cast<sampling::Filters *>(scratch);
    if (filters) {
        filter_rows<Multi><<<1, Batch>>>(s, filters);
        auto rc =
            sampling::filter(filters, SCRATCH_BYTES, s->logits, Batch, kind == Filter::Partial);
        if (rc != cudaSuccess)
            return rc;
    }
    sample_target<false, Multi><<<dim3(sampling::blocks, Batch), 256>>>(
        s, filters ? filters->cuts : nullptr);
    sample_target<true, Multi><<<dim3(1, Batch), 256>>>(s, nullptr);
    return cudaSuccess;
}

__global__ void finish_verify(Workspace *s, int batch) {
    int n = accepted_rows(s->step.ids, s->result.token, batch);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i)
        s->result.committed = n;
    if (i < n)
        s->list.remember(s->step.ids[i], s->step.position + i);
    s->last[i] = s->hidden[(n - 1) * D + i];
}
// Pair the last target hidden state with the input token in the draft cache.
// The next turn can go back to MTP immediately when the batch shrinks to one.
__global__ void prepare_lanes(Workspace *s) {
    int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    auto lane = s->step.lanes[row];
    s->hidden[row * D + i] = lane.workspace->last[i];
    if (!i)
        lane.workspace->list.remember(s->step.ids[row], lane.position);
}
// A constrained target must be sampled by Rust/CUDA before committing. The
// provisional MTP K/V row is beyond the causal prefix on rejection. The next
// real input overwrites it before it can be read.
__global__ void stage_pairs(Workspace *s) {
    int pair = blockIdx.x, first = pair * 2;
    if (!threadIdx.x) {
        s->result.proposals[pair] = s->step.ids[first + 1];
        s->paired_ids[pair] = s->step.ids[first + 1];
        s->paired_lanes[pair] = s->step.lanes[first + 1];
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        s->paired_hidden[pair * D + i] = s->hidden[first * D + i];
}
template <bool Deferred = false, bool Wide = false> __global__ void commit_pairs(Workspace *s) {
    int pair = threadIdx.x, first = pair * 2;
    int n = Deferred ? s->result.lengths[pair]
                     : accepted_rows(s->step.ids + first, s->result.token + first, 2);
    if constexpr (Wide)
        if (s->errors.draft[pair])
            n = 1;
    s->result.lengths[pair] = n;
    s->paired_ids[pair] = s->step.ids[first + 1];
    s->paired_lanes[pair] = s->step.lanes[first + 1];
    for (int j = 0; j < n; ++j) {
        const auto &lane = s->step.lanes[first + j];
        lane.workspace->list.remember(s->step.ids[first + j], lane.position);
    }
}
template <bool Paired = false> __global__ void update_lanes(Workspace *s) {
    int first = blockIdx.y * (Paired ? 2 : 1);
    int row = first, i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Paired) {
        row += s->result.lengths[blockIdx.y] - 1;
        if (i < D)
            s->paired_hidden[blockIdx.y * D + i] = s->hidden[first * D + i];
    }
    auto *ws = s->step.lanes[row].workspace;
    if (i < D)
        ws->last[i] = s->hidden[row * D + i];
    int id = blockIdx.x * 256 + threadIdx.x;
    float score = s->logits[row * VOCAB + id];
    __shared__ int best;
    if (!threadIdx.x)
        best = VOCAB;
    float high = reduce<true>(score);
    if (score == high)
        atomicMin(&best, id);
    __syncthreads();
    if (!threadIdx.x) {
        auto &list = ws->list;
        bool use = best >= COMMON && best < VOCAB && !(list.seen[best / 32] & (1u << (best % 32)));
        list.ids[WINDOW + blockIdx.x] = use ? best : 0;
    }
}
__global__ void gather_proposals(Workspace *s) {
    int row = threadIdx.x * 2;
    auto *ws = s->step.lanes[row].workspace;
    s->step.ids[row + 1] = ws->proposal;
}

// Compact the real rows before batched draft projection. Keep the original
// interleaved target descriptors intact through acceptance and rollback.
__global__ void prepare_wide(Workspace *s) {
    int pair = blockIdx.x;
    const auto &lane = s->step.lanes[2 * pair];
    if (!threadIdx.x) {
        s->paired_lanes[pair] = lane;
        s->paired_ids[pair] = s->step.ids[2 * pair];
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        s->paired_hidden[pair * D + i] = lane.workspace->last[i];
}

__global__ void gather_wide_logits(Workspace *s, const int8_t *weights, const BF *peaks) {
    int pair = blockIdx.y;
    const auto &list = s->paired_lanes[pair].workspace->list;
    q8::project<true, D, 1, true>(weights, peaks, s->input + pair * D,
                                  s->scales + pair * (D / 64), s->logits + pair * VOCAB + COMMON,
                                  GATHER, D, list.ids);
}

__global__ void wide_suffix(Workspace *s) {
    int pair = blockIdx.x;
    const auto &lane = s->paired_lanes[pair];
    boost_suffix(s->logits + pair * VOCAB, &lane.workspace->list, s->paired_ids + pair,
                 lane.position);
}

__global__ void wide_confidence(Workspace *s) {
    int pair = blockIdx.x;
    draft_confidence(s->logits + pair * VOCAB, &s->paired_lanes[pair].workspace->list,
                     s->errors.draft + pair);
}

// Ties go to the lower index. Reject non-finite logits rather than silently
// continuing with a token from a broken state.
template <bool Last, bool Multi = false, bool WideDraft = false>
__global__ void argmax(Workspace *s, int blocks = 256, uint32_t *draft = nullptr,
                       const uint32_t *history = nullptr) {
    int t = threadIdx.x;
    int *winners = s->winners + blockIdx.y * 256;
    const float *logits = s->logits + blockIdx.y * VOCAB;
    int best = -1;
    float high = -INFINITY;
    for (int j = 0; j < (Last ? 1 : 4); j++) {
        if (Last && t >= blocks)
            break;
        int i = Last ? winners[t] : (blockIdx.x * 1024 + j * 256 + t);
        float score = i < 0 ? INFINITY : logits[i];
        if (!Last && i == 2) {
            const auto &lane = s->step.lanes[blockIdx.y * (WideDraft ? 2 : 1)];
            if (Multi ? lane.position < lane.allow_eos
                      : s->step.position + int(blockIdx.y) < s->allow_eos)
                continue;
        }
        if (!isfinite(score)) {
            best = -1;
            high = INFINITY;
            break;
        }
        if (score > high) {
            high = score;
            best = i;
        }
    }
    __shared__ int winner;
    if (!t)
        winner = VOCAB;
    float maximum = reduce<true>(high);
    if (high == maximum)
        atomicMin(&winner, best);
    __syncthreads();
    if (!t) {
        if (Last) {
            if constexpr (WideDraft) {
                int pair = blockIdx.y;
                auto *ws = s->paired_lanes[pair].workspace;
                ws->list.maximum = maximum;
                if (winner < 0)
                    s->errors.draft[pair] = 1;
                ws->proposal =
                    winner < 0 ? 0 : winner < COMMON ? winner : ws->list.ids[winner - COMMON];
                s->step.ids[2 * pair + 1] = ws->proposal;
            } else if (draft) {
                // Never feed an invalid token to the embedding table.
                s->list.maximum = maximum;
                *draft = winner < 0 ? 0 : winner < COMMON ? winner : history[winner - COMMON];
                s->proposal = *draft;
            } else {
                s->result.token[blockIdx.y] = s->errors.target[blockIdx.y] ? -2 : winner;
            }
        } else
            winners[blockIdx.x] = winner;
    }
}

enum Mode { Reference, Bf16, Q8, Eager, Mtp1, Mtp2, Mtp3, Mtp, Fp4, Fp4q8 };
struct Packed {
    int8_t *data = nullptr;
    BF *peaks = nullptr;
};

struct Engine {
    uint8_t *base = nullptr;
    Workspace *s = nullptr;
    Prompt *prompt = nullptr;
    IndexBuffers *dsa = nullptr;
    BF *cache = nullptr;
    BF *keys = nullptr;
    int capacity = CONTEXT;
    Session sessions[SLOTS];
    size_t session_limit = MAX_SESSIONS;
#ifdef NANO_PAGED_CONTEXT
    Session *bound = nullptr;
#endif
    cudaGraphExec_t multi[GRAPH_SETS][2 * SLOTS + 1 + (DECODE_ROWS > SLOTS)]{};
    size_t pending = 0, pending_slots[SLOTS / 2]{};
    int pair_limit = 4;
    bool tail_checkpoints = false;
    bool dense_only = false, fast_top_k = false, fused_prefill = false;
    bool native_expert = false;
    bool gb10_kernels = false;
    bool shared_int4 = false;
    bool pipeline = false;
    bool gb10_fusion = false;
    bool gb10_projections = false;
    bool gb10_decode_attention = false;
    bool parallel_suffix = false;
    int group_trial = 0;
    Filter filter = Filter::Off;
    cudaError_t sampling_error = cudaSuccess;
    int key_limit = CONTEXT;
    int graph_set() const {
        return (dense_only ? 0 : key_limit == dsa::compact ? 1 : 2) + 3 * int(filter);
    }
    void *scratch = nullptr;
    GdpStream gdp;
    BranchStream side;
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt = nullptr;
    uint8_t *low = nullptr;
    uint8_t *scale_codes[74][2]{};
    Nvfp4 dense[72][16];
    // Single BF16/Q8, verification of 2..VERIFY rows, then draft steps.
    cudaGraphExec_t *graph = nullptr;
    int8_t *quantized = nullptr;
    Packed packed[74][20], classifier, fusion;
    // Bits: classifier shortlist, FFN, GDP Q/K/V, remaining projections.
    int variant = 15;
    ::low::Matrix compact[72][16]{}, vocab{};
    Mode mode = Bf16;
    size_t bytes;
    Layer layer[74];
    uint64_t top[9];
    int position = 0;
    void bind(Session &seq, int limit = CONTEXT) {
#ifdef NANO_PAGED_CONTEXT
        bound = &seq;
#endif
        s = seq.ws;
        cache = seq.data;
        keys = seq.keys();
        capacity = seq.capacity;
        position = seq.pos;
        key_limit = limit;
        dense_only = limit == WINDOW;
        filter = seq.filter;
        graph = seq.graphs[graph_set()];
    }
    BF *weight(uint64_t a) const { return reinterpret_cast<BF *>(base + a); }
    float *scales(uint64_t a) const { return reinterpret_cast<float *>(base + a); }

    void convert(uint64_t addr, uint64_t scale, int n) {
        prepare_mx<<<n / 256, 256>>>(weight(addr), scales(scale), n);
    }
    // Same eligible projections as Q8, excluding the draft and output head.
    size_t dense_layout() {
        size_t used = 0;
        for (int i = 0; i < 72; i++) {
            const auto &l = layer[i];
            auto matrix = [&](int j, int m, int k) {
                if (low)
                    dense[i][j] = pack_fp4<64>(weight(l.w[j]), low + used, m, k);
                used += fp4_bytes(m, k);
            };
            if (l.kind == 'M') {
                matrix(4, Q, D);
                matrix(5, K, D);
                matrix(6, V, D);
                matrix(7, D, 1536);
                matrix(15, 1536, D);
            } else if (l.kind == '*') {
                matrix(4, 4096, D);
                matrix(7, D, 4096);
            } else {
                int width = l.kind == 'E' ? 4096 : 12288;
                matrix(4, width, D);
                matrix(5, D, width);
            }
        }
        return used;
    }
    // Two passes over the same list: size first, then pack into one allocation.
    // Small gates, routing and latent bottlenecks keep their original precision.
    size_t layout() {
        size_t used = 0;
        auto add = [&](Packed &dest, uint64_t addr, int n) {
            if (quantized) {
                dest = {quantized + used, reinterpret_cast<BF *>(quantized + used + n)};
                pack_q8(weight(addr), dest.data, dest.peaks, n, cudaStreamPerThread);
            }
            used += n + size_t(n / 64) * sizeof(BF);
        };
        for (int i = 0; i < 74; i++) {
            auto &l = layer[i];
            auto matrix = [&](int j, int size) {
                add(packed[i][j], l.w[j], size);
                if (i >= 72)
                    return;
                bool down = j == 7 || (j == 5 && (l.kind == '-' || l.kind == 'E'));
                int cols = down ? size / D : D, rows = size / cols;
                if (quantized)
                    compact[i][j] = ::low::pack(
                        weight(l.w[j]), reinterpret_cast<uint8_t *>(quantized + used), rows, cols);
                used += ::low::bytes(rows, cols);
            };
            if (l.kind == 'M') {
                matrix(4, Q * D);
                matrix(5, K * D);
                matrix(6, V * D);
                matrix(7, D * 1536);
                matrix(15, 1536 * D);
            } else if (l.kind == '*') {
                matrix(4, 4096 * D);
                matrix(7, D * 4096);
            } else {
                int size = D * (l.kind == 'E' ? 4096 : 12288);
                matrix(4, size);
                matrix(5, size);
            }
        }
        add(classifier, top[3], D * VOCAB);
        add(fusion, top[6], 2 * D * D);
        if (quantized)
            vocab = ::low::pack(weight(top[3]), reinterpret_cast<uint8_t *>(quantized + used),
                                VOCAB, D);
        used += ::low::bytes(VOCAB, D);
        for (int i = 0; i < 74; i++)
            for (int j = 0; j < 2 && layer[i].kind == 'E'; j++) {
                used = (used + 127) & ~size_t(127);
                scale_codes[i][j] =
                    quantized ? reinterpret_cast<uint8_t *>(quantized + used) : nullptr;
                used += 512 * scale_code_stride(j ? 4096 : 768);
            }
        return used;
    }

    template <int Batch, bool Multi = false, class T> void head(const T *last, bool compressed) {
        float *hidden = Batch == 1 ? s->last : s->hidden;
        norm<D><<<Batch, 256>>>(last, weight(top[1]), weight(top[2]), hidden);
        if (compressed) {
            quant_q8(hidden, s->input, s->scales, Batch * D, cudaStreamPerThread);
            if (variant & 1) {
                ::low::gemv<true, Batch>(vocab, s->input, s->scales, s->logits, VOCAB, D);
                ::head::select<<<dim3(::head::buckets / 128, Batch), 128>>>(
                    s->logits, s->candidates, s->errors.target);
                // The sampling scratch is available until the subsequent draw.
                if (gb10_projections && head_projection::mode(Batch)) {
                    head_projection::launch(head_projection::mode(Batch), Batch, weight(top[3]),
                                            hidden, s->logits, s->candidates, s->errors.target,
                                            s->result.token, &s->step.position, &s->allow_eos,
                                            Multi ? s->step.lanes : nullptr, s->draws);
                    return;
                }
                ::head::rescore<<<dim3(::head::count / 8, Batch), 256>>>(weight(top[3]), hidden,
                                                                         s->logits, s->candidates);
                ::head::choose<<<Batch, 256>>>(s->logits, s->candidates, s->errors.target,
                                               s->result.token, &s->step.position, &s->allow_eos,
                                               Multi ? s->step.lanes : nullptr);
                return;
            }
            gemv_q8<true, Batch>(classifier.data, classifier.peaks, s->input, s->scales, s->logits,
                                 VOCAB, D, cudaStreamPerThread);
        } else {
            matvec<true><<<VOCAB / 8, 256>>>(weight(top[3]), hidden, s->logits, VOCAB, D);
        }
        argmax<false, Multi><<<dim3(256, Batch), 256>>>(s);
        argmax<true><<<dim3(1, Batch), 256>>>(s);
    }

    // The compressed down projections consume only the packed representation.
    // Keep both original MXFP8 groups and the single FP32 scale per 64 values.
    template <bool Activate> void mx_input(float *x, int size) {
        if (pipeline)
            fused_q8::launch<Activate>(Activate ? 3 : 1, x, s->input, s->scales, size);
        else {
            if constexpr (Activate)
                relu2<false><<<size / 256, 256>>>(x);
            dynamic_mx<<<size / 128, 128>>>(x);
            quant_q8(x, s->input, s->scales, size, cudaStreamPerThread);
        }
    }

    template <int Batch = 1, bool MX = false, bool Activate = false>
    void compressed_mv(Packed matrix, float *x, float *y, int rows, int width) {
        static_assert(!Activate || MX);
        if constexpr (MX)
            mx_input<Activate>(x, width * Batch);
        else
            quant_q8(x, s->input, s->scales, width * Batch, cudaStreamPerThread);
        gemv_q8<false, Batch>(matrix.data, matrix.peaks, s->input, s->scales, y, rows, width,
                              cudaStreamPerThread);
    }

    // Reconstruct the unquantized normalization used by the indexer before
    // the MXFP8 activation rounding of the main Q/K/V projections.
    template <int Capacity, class T>
    void index_rows(Gemm &g, Rows<Capacity> *r, const T *streams, const uint64_t *w, int slot,
                    const int *index, bool query, const Lane *lanes = nullptr,
                    bool normed_ready = false) {
        int n = g.n;
        BF *bank = keys + slot * capacity * 128;
        auto *read = slot == 8 ? nullptr : weight(w[0]);
        if constexpr (Capacity == CHUNK) {
            if (!normed_ready)
                norm<D><<<n, 256>>>(streams, read, weight(w[1]), dsa->normed);
            g.project(weight(w[12]), nullptr, 128, D, false, dsa->projected, dsa->normed);
            index_norm<128>
                <<<n, 128>>>(dsa->projected, weight(w[13]), weight(w[14]), dsa->projected);
            if (g.group) {
                g.group->store_keys(dsa->projected, slot);
                return; // Each segment is inside its own dense first window.
            }
            index_fp8<<<n, 128>>>(dsa->projected, bank, position, index);
            if (!query || position + n <= WINDOW)
                return;
            // The first window remains dense. Compute queries and the causal
            // selection only for the subsequent rows, with their real offset.
            int skip = position ? 0 : WINDOW;
            n -= skip;
            Gemm tail = g;
            tail.n = n;
            auto *normed = dsa->normed + skip * D;
            tail.project(weight(w[19]), nullptr, 4, D, false, dsa->weights, normed);
            index_norm<D><<<n, 256>>>(normed, weight(w[15]), weight(w[16]), dsa->input);
            tail.project(weight(w[17]), nullptr, 512, D, false, dsa->query, dsa->input);
            g.status = tail.status;
            if (g.status != CUBLAS_STATUS_SUCCESS)
                return;
            index_fp8<<<4 * n, 128>>>(dsa->query, dsa->query, 0, nullptr);
            select_dsa(dsa->query, bank, dsa->weights, dsa->selected, scratch, n, position + skip,
                       index, lanes, slot, pipeline, CONTEXT, g.cold_pair,
                       gb10_kernels && cold_pass(g.n, g.cold_pair));
            return;
        } else {
            // These scratch rows are dead at attention entry. The main
            // projections still use r->x and their own Q8 scale buffer.
            norm<D><<<n, 256>>>(streams, read, weight(w[1]), r->ff);
            matvec<<<dim3(16, n), 256>>>(weight(w[12]), r->ff, r->mixed, 128, D);
            index_norm<128><<<n, 128>>>(r->mixed, weight(w[13]), weight(w[14]), r->mixed);
            index_fp8<<<n, 128>>>(r->mixed, bank, position, index, lanes, slot);
            if (!query || dense_only)
                return;
            matvec<<<dim3(1, n), 256>>>(weight(w[19]), r->ff, r->mixed, 4, D);
            cast_rows<<<1, 256>>>(r->mixed, dsa->weights, n * 4);
            index_norm<D><<<n, 256>>>(r->ff, weight(w[15]), weight(w[16]), r->ff);
            matvec<<<dim3(64, n), 256>>>(weight(w[17]), r->ff, r->mixed, 512, D);
            index_fp8<<<4 * n, 128>>>(r->mixed, dsa->query, 0, nullptr);
        }
        select_dsa(dsa->query, bank, dsa->weights, dsa->selected, scratch, n, position, index,
                   lanes, slot, false, key_limit);
    }

    cublasStatus_t score_rows(const BF *streams, const uint32_t *next, int count) {
        if (!count)
            return CUBLAS_STATUS_SUCCESS;
        norm<D><<<count, 256>>>(streams, weight(top[1]), weight(top[2]), prompt->input);
        auto *logits = static_cast<float *>(scratch);
        for (int i = 0; i < count; i += LP_TILE) {
            Gemm g{handle, prompt, std::min(count - i, LP_TILE)};
            g.project(weight(top[3]), logits, VOCAB, D, true, nullptr, prompt->input + i * D);
            if (g.status != CUBLAS_STATUS_SUCCESS)
                return g.status;
            prompt_logprob<<<g.n, 512>>>(logits, next + i, dsa->logprobs + position + i + 1);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    // The drafter has only one attention layer. Filling its cache requires
    // fusion and K/V projections, not the query, experts or output logits.
    template <int Batch, int Capacity>
    cublasStatus_t draft_cache(Rows<Capacity> *r, const uint32_t *ids, const float *hidden, int n,
                               const int *index, bool query = false, const Lane *lanes = nullptr,
                               const BF *const *images = nullptr) {
        auto *w = layer[72].w;
        Gemm gemm{handle, prompt, n};
        gemm.lt = lt;
        if (images)
            join_draft<true><<<2 * n, 256>>>(weight(top[0]), ids, hidden, weight(top[4]),
                                             weight(top[5]), r->ff, images);
        else
            join_draft<<<2 * n, 256>>>(weight(top[0]), ids, hidden, weight(top[4]), weight(top[5]),
                                       r->ff);
        if constexpr (Capacity == CHUNK) {
            dynamic_mx<<<2 * n * D / 128, 128>>>(r->ff);
            gemm.input(r->ff, 2 * D);
            gemm.project(weight(top[6]), nullptr, D, 2 * D);
            index_rows(gemm, r, prompt->result, w, 8, index, query);
            norm<D, true><<<n, 256>>>(prompt->result, nullptr, weight(w[1]), prompt->input);
            gemm.project(weight(w[5]), r->k, 256, D);
            gemm.project(weight(w[6]), r->v, 256, D);
        } else {
            compressed_mv<Batch, true>(fusion, r->ff, r->streams, D, 2 * D);
            index_rows(gemm, r, r->streams, w, 8, index, query, lanes);
            norm<D, true><<<n, 256>>>(r->streams, nullptr, weight(w[1]), r->x);
            matvec<<<dim3(32, n), 256>>>(weight(w[5]), r->x, r->k, 256, D);
            matvec<<<dim3(32, n), 256>>>(weight(w[6]), r->x, r->v, 256, D);
        }
        cache_rows<<<dim3(4, n), 128>>>(r->k, r->v, cache + kv_offset(8, capacity), position, index,
                                        lanes, 8);
        return gemm.status;
    }

    // The full decoder and single-row draft use the same packed expert panels.
    // Keep the original launch grids for each so the reference is unchanged.
    void expert_pair(const uint64_t *w, const Route *routes, float *latent, float *intermediate,
                     float *bank, int batch, bool draft) {
        const auto *codes = scale_codes[reinterpret_cast<const Layer *>(w - 1) - layer];
        dim3 up = draft ? dim3(512, 10) : dim3(32, 10 * batch, 16);
        dim3 down = draft ? dim3(96, 10) : dim3(4, 10 * batch, 24);
        if (native_expert) {
            // Two rows per warp measured faster only for W1 on batches that share experts;
            // W2, the draft and single token rows keep one.
            if (batch >= 2 && !draft) {
                up.x /= 2;
                expert_mv<false, true, 2><<<up, 256, 0, side.at>>>(
                    base + w[15], base + w[16], latent, routes, intermediate, 4096, 768, codes[0]);
            } else {
                expert_mv<false, true><<<up, 256, 0, side.at>>>(
                    base + w[15], base + w[16], latent, routes, intermediate, 4096, 768, codes[0]);
            }
            expert_mv<true, true><<<down, 256, 0, side.at>>>(
                base + w[17], base + w[18], intermediate, routes, bank, 768, 4096, codes[1]);
        } else {
            expert_mv<false><<<up, 256>>>(base + w[15], base + w[16], latent, routes,
                                          intermediate, 4096, 768);
            relu2<true><<<160 * batch, 256>>>(intermediate);
            expert_mv<true><<<down, 256>>>(base + w[17], base + w[18], intermediate, routes, bank,
                                           768, 4096);
        }
    }

    // The router and the 768-row projection read the same normalized shortcut.
    // At eight rows and above, four-input tiles cut register pressure on GB10.
    template <int Batch, int Capacity>
    void decode_route(const uint64_t *w, Rows<Capacity> *r, int *invalid, bool tuned) {
        if (tuned) {
            batched_bf16::launch<Batch, Batch >= 8 ? 4 : Batch, false>(
                weight(w[10]), weight(w[12]), r->shortcut, r->router, r->latent, side.at);
            routing::launch(512, Batch, r->router, scales(w[11]), r->route, invalid, Batch > 1,
                            side.at);
        } else {
            matvec<true><<<dim3(64, Batch), 256>>>(weight(w[10]), r->shortcut, r->router, 512, D);
            top10<<<Batch, 512>>>(r->router, scales(w[11]), r->route, invalid, Batch > 1);
            matvec<<<dim3(96, Batch), 256>>>(weight(w[12]), r->shortcut, r->latent, 768, D);
        }
    }

    template <int Batch, int Capacity>
    void decode_expand(const uint64_t *w, Rows<Capacity> *r, bool tuned) {
        if (tuned)
            batched_bf16::launch<Batch, Batch >= 8 ? 4 : Batch, true>(
                weight(w[14]), nullptr, r->latent, r->extra, nullptr, side.at);
        else
            matvec<<<dim3(D / 8, Batch), 256>>>(weight(w[14]), r->latent, r->extra, D, 768);
    }

    void attend_step(const float *query, const BF *kv, float *out, int n, const int *index,
                     const Lane *lanes = nullptr, int slot = 0) {
        if (gb10_decode_attention && (index || lanes))
            decode_heads::launch(decode_heads::mode(dense_only, n), dense_only, query, kv, out,
                                 prompt->scores, n, index, dsa->selected, lanes, slot);
        else
            decode_attention(query, kv, out, prompt->scores, n, position + 1, index, dsa->selected,
                             lanes, slot);
    }

    template <int Batch, int Capacity>
    void draft_body(Rows<Capacity> *r, float *hidden, const int *index, const Lane *lanes) {
        compressed_mv<Batch>(packed[72][4], r->x, r->q, 4096, D);
        attend_step(r->q, cache + kv_offset(8, capacity), r->mixed, Batch, index, lanes,
                    lanes ? 8 : 0);
        compressed_mv<Batch, true>(packed[72][7], r->mixed, r->update, D, 4096);

        auto *w = layer[73].w;
        norm<D><<<Batch, 256>>>(r->streams, nullptr, weight(w[9]), r->shortcut);
        add_residual<<<Batch * D / 256, 256>>>(r->streams, r->update);
        norm<D><<<Batch, 256>>>(r->streams, nullptr, weight(w[1]), r->x);
        compressed_mv<Batch, true>(packed[73][4], r->x, r->ff, 4096, D);
        compressed_mv<Batch, true, true>(packed[73][5], r->ff, r->update, D, 4096);
        decode_route<Batch>(w, r, s->errors.draft, gb10_kernels);
        expert_pair(w, r->route, r->latent, r->intermediate, r->bank, Batch, Batch == 1);
        decode_latent(r->bank, r->route, weight(w[13]), r->latent, Batch, gb10_fusion);
        decode_expand<Batch>(w, r, gb10_kernels);
        add_residual<<<Batch * D / 256, 256>>>(r->streams, r->update, r->extra);
        norm<D><<<Batch, 256>>>(r->streams, nullptr, weight(top[8]), hidden);
        quant_q8(hidden, s->input, s->scales, Batch * D, cudaStreamPerThread);
    }

    void propose(int i, bool sparse = false) {
        auto *r = &s->row;
        auto *index = s->step.draft_position + i;
        draft_cache<1>(r, s->step.ids + i, s->last, 1, index, true);
        draft_body<1>(r, s->last, index, nullptr);
        if (sparse) {
            // Staged verification consumes a single proposal via gather_proposals.
            // Neither draft confidence nor the ordinary suffix bonus is needed.
            q8::gemv<true, D, 1, true><<<64, 128>>>(classifier.data, classifier.peaks, s->input,
                                                    s->scales, s->logits, 256, D, s->sparse.ids);
            sparse_proposal<<<1, 256>>>(&s->sparse, s->logits, &s->proposal);
            return;
        }
        gemv_q8<true>(classifier.data, classifier.peaks, s->input, s->scales, s->logits, COMMON, D,
                      cudaStreamPerThread);
        q8::gemv<true, D, 1, true><<<GATHER / 4, 128>>>(classifier.data, classifier.peaks, s->input,
                                                        s->scales, s->logits + COMMON, GATHER, D,
                                                        s->list.ids);
        // The following two argmax launches overwrite the winner scratch
        // before reading it. Keep the dense (short-prefix) graphs unchanged.
        static_assert(suffix::blocks <= 256);
        if (parallel_suffix && !dense_only)
            suffix::apply(s->logits, &s->list, s->step.ids + i, index, s->winners);
        else
            suffix_bonus<<<1, 256>>>(s->logits, &s->list, s->step.ids + i, index);
        constexpr int blocks = (COMMON + GATHER) / 1024;
        argmax<false><<<blocks, 256>>>(s);
        argmax<true><<<1, 256>>>(s, blocks, s->step.ids + i + 1, s->list.ids);
        confidence<<<1, 256>>>(s->logits, &s->list, s->errors.draft);
    }

    void wide_proposals() {
        // The common projection shares weights across the batch. Each history
        // gather reads a different shortlist. Both write full VOCAB strides.
        q8::gemv<true, D, SLOTS><<<COMMON / 8, 256>>>(
            classifier.data, classifier.peaks, s->input, s->scales, s->logits, VOCAB, D);
        gather_wide_logits<<<dim3(GATHER / 4, SLOTS), 128>>>(s, classifier.data, classifier.peaks);
        wide_suffix<<<SLOTS, 256>>>(s);
        constexpr int blocks = (COMMON + GATHER) / 1024;
        argmax<false, true, true><<<dim3(blocks, SLOTS), 256>>>(s);
        argmax<true, true, true><<<dim3(1, SLOTS), 256>>>(s, blocks);
        wide_confidence<<<SLOTS, 256>>>(s);
    }

    template <int Batch> void verify() {
        forward<Batch>(&s->verify, Batch, s->step.ids, true, true);
        finish_verify<<<D / 256, 256>>>(s, Batch);
        shortlist<<<BUCKETS, 256>>>(s->logits, &s->list, &s->result.committed);
        // Replace provisional K/V with projections of real target states.
        // Rows after a rejection are beyond the causal prefix and overwritten.
        draft_cache<Batch - 1>(&s->verify, s->step.ids + 1, s->hidden, Batch - 1,
                               &s->step.position);
    }
    template <int Batch> void together() {
        prepare_lanes<<<dim3(D / 256, Batch), 256>>>(s);
        draft_cache<Batch>(&s->verify, s->step.ids, s->hidden, Batch, nullptr, false,
                           s->step.lanes);
        forward<Batch, true>(&s->verify, Batch, s->step.ids, true, true);
        update_lanes<<<dim3(BUCKETS, Batch), 256>>>(s);
    }
    template <int Batch, bool Deferred = false> void pairs() {
        constexpr bool wide = Batch == SLOTS;
        static_assert(2 * Batch <= SLOTS || (wide && !Deferred && DECODE_ROWS == 2 * SLOTS));
        if constexpr (wide) {
            prepare_wide<<<Batch, 256>>>(s);
            draft_cache<Batch>(&s->verify, s->paired_ids, s->paired_hidden, Batch, nullptr,
                               false, s->paired_lanes);
            draft_body<Batch>(&s->verify, s->paired_hidden, nullptr, s->paired_lanes);
            wide_proposals();
        } else {
            gather_proposals<<<1, Batch>>>(s);
        }
        forward<2 * Batch, true, 2>(&s->verify, 2 * Batch, s->step.ids, true, true);
        if constexpr (Deferred) {
            stage_pairs<<<Batch, 256>>>(s);
        } else {
            commit_pairs<false, wide><<<1, Batch>>>(s);
            update_lanes<true><<<dim3(BUCKETS, Batch), 256>>>(s);
        }
        // Pair each proposed input with its true preceding hidden row.
        // Rejected rows are overwritten before the next causal read.
        draft_cache<Batch>(&s->verify, s->paired_ids, s->paired_hidden, Batch, nullptr, false,
                           s->paired_lanes);
    }

    void decode_latent(const float *bank, const Route *route, const BF *weight, float *latent,
                       int n, bool fused) {
        if (fused)
            latent_norm::wide<false><<<n, 768, 0, side.at>>>(bank, route, weight, latent, nullptr);
        else {
            combine<<<dim3(3, n), 256>>>(bank, route, latent);
            norm<768><<<n, 256>>>(latent, nullptr, weight, latent);
        }
    }

    int expert_grouping(int n) const {
        return gb10_fusion && !group_trial ? route_tiles::mode(n) : 0;
    }

    // A standalone cold mixer always preloads two steps. The side stream
    // does so only with the cold expert panels; other grids consume FP32 rows.
    GdpValues gdp_values(int n, bool cold, bool with_experts) const {
        return cold && (!with_experts || expert_grouping(n)) ? GdpValues::Pairs : GdpValues::Rows;
    }

    // Both the router and the down projection read the same pre-mixer
    // shortcut. Save the combined latent until the shared FFN has run.
    void prompt_experts(Gemm &gemm, const uint64_t *w, bool fast, float *state = nullptr,
                        Midpoints<float> mid = {}) {
        int n = gemm.n;
        auto *r = &prompt->rows;
        auto *g = &prompt->groups;
        gemm.project(weight(w[10]), r->router, 512, D, true, nullptr, prompt->shortcut);
        if (gb10_kernels && fast && n >= 2048)
            routing::launch(32, n, r->router, scales(w[11]), r->route, s->errors.target, false);
        else
            top10<<<n, 512>>>(r->router, scales(w[11]), r->route, s->errors.target);
        gemm.project(weight(w[12]), nullptr, 768, D, false, nullptr, prompt->shortcut);
        if (gemm.status != CUBLAS_STATUS_SUCCESS)
            return;
        int grouping = fast ? expert_grouping(n) : 0;
        if (grouping)
            // The input to W1 is packed into low only after the scatter has finished.
            route_tiles::launch(grouping, n, r->route, g, reinterpret_cast<int *>(prompt->low));
        else
            group_routes<<<1, 512>>>(r->route, g, n);
        if (fast)
            quant_expert<768><<<n * 3, 128>>>(prompt->result, prompt->low);
        const bool cold = fast && gb10_kernels && cold_pass(n, gemm.cold_pair);
        const bool panels = grouping && cold;
        if (state && gdp.start(prompt->gdp, r->v, prompt->coeff, state, r->mixed, n, mid,
                               gemm.cold_pair, gdp_values(n, cold, true))) {
            gemm.status = CUBLAS_STATUS_EXECUTION_FAILED;
            return;
        }
        if (fast) {
            auto *bytes = reinterpret_cast<uint8_t *>(r->intermediate);
            if (panels)
                prefill_trial::panels(n, base + w[15], base + w[16], base + w[17], base + w[18],
                                      prompt->low, g, bytes, prompt->result);
            else {
                int grid = cold_pass(n, gemm.cold_pair) && grouping ? 9 : group_trial;
                prefill_trial::project(grid, n, base + w[15], base + w[16], base + w[17],
                                       base + w[18], prompt->low, g, bytes, prompt->result);
            }
        } else {
            // Visit all groups of the same expert before advancing 64 rows.
            grouped_mv<false><<<dim3(1, group_limit(n), 64), 128>>>(
                base + w[15], base + w[16], prompt->result, g, r->intermediate, 4096, 768);
            grouped_mv<true><<<dim3(12, group_limit(n)), 128>>>(
                base + w[17], base + w[18], r->intermediate, g, prompt->result, 768, 4096);
        }
        if (fast && gb10_fusion && n >= 256) {
            // W2 consumed the intermediate bank. It remains free through the
            // mixer and shared FFN, unlike prompt->input and prompt->result.
            if (n >= 2048)
                latent_norm::wide<false>
                    <<<n, 768>>>(prompt->result, r->route, weight(w[13]), r->intermediate, nullptr);
            else
                latent_norm::fused<2, false>
                    <<<n, 128>>>(prompt->result, r->route, weight(w[13]), r->intermediate, nullptr);
        } else
            combine<<<dim3(3, n), 256>>>(prompt->result, r->route, r->latent);
        if (state && gdp.join())
            gemm.status = CUBLAS_STATUS_EXECUTION_FAILED;
    }

    template <int Batch = 1, bool Multi = false, int Span = 1, int Capacity>
    cublasStatus_t forward(Rows<Capacity> *r, int n, const uint32_t *ids, bool compressed,
                           bool predict, Midpoints<Snapshot> mid = {},
                           const BF *const *images = nullptr, bool cold_pair = false,
                           const ShortBatch *shorts = nullptr) {
        constexpr bool block = Capacity == CHUNK;
        const Lane *lanes = Multi ? s->step.lanes : nullptr;
        static_assert(block || Capacity >= Batch);
        if constexpr (Batch > SLOTS) {
            static_assert(!block && Multi && Span == 2 && Batch == 2 * SLOTS);
            if (!dense_only || filter != Filter::Off || n != Batch || !compressed)
                return CUBLAS_STATUS_INVALID_VALUE;
        }
        Gemm gemm{handle, prompt, n};
        BranchJoin branch_join{side};
        const bool fast = block && (mode == Fp4 || mode == Fp4q8);
        if (n > PAIR_ROWS && !fast)
            return CUBLAS_STATUS_INVALID_VALUE;
        const bool fuse = fast && fused_prefill;
        gemm.lt = lt;
        gemm.cold_pair = cold_pair;
        gemm.group = shorts;
        const bool reuse_index = fuse && cold_pass(n, cold_pair);
        if (images)
            embed<true><<<dim3(D / 256, n), 256>>>(weight(top[0]), r->streams, ids, images);
        else
            embed<<<dim3(D / 256, n), 256>>>(weight(top[0]), r->streams, ids);
        for (int i = 0; i < 72; i++) {
            const auto &l = layer[i];
            const auto *w = l.w;
            const float *src = nullptr;
            int width = 0;
            auto input = [&](float *x, int k, bool mx = false, bool activate = false) {
                if (!block && compressed && mx && packed[i][l.kind == '*' ? 7 : 5].data) {
                    width = k;
                    if (activate)
                        mx_input<true>(x, Batch * k);
                    else
                        mx_input<false>(x, Batch * k);
                    return;
                }
                if (activate)
                    relu2<false><<<n * k / 256, 256>>>(x);
                if (mx)
                    dynamic_mx<<<n * k / 128, 128>>>(x);
                src = x;
                width = k;
                if constexpr (block)
                    gemm.input(x, k);
                else if (compressed && packed[i][4].data && x != r->shortcut && x != r->latent)
                    quant_q8(x, s->input, s->scales, Batch * k, cudaStreamPerThread);
            };
            auto project = [&](int j, float *y, int rows, bool full = false) {
                const auto &q = packed[i][j];
                if constexpr (block) {
                    // The gate must survive the expert GEMMs. Its last read
                    // precedes the output projection that reuses update.
                    BF *dst = y == r->update || y == r->gate ? prompt->update : prompt->result;
                    if (y == r->update || y == r->gate || y == r->extra)
                        y = nullptr;
                    if (fast && dense[i][j].values)
                        gemm.low_project(dense[i][j], y, rows, width, dst);
                    else
                        gemm.project(weight(w[j]), y, rows, width, full, dst);
                } else if (compressed && q.data) {
                    int group = (l.kind == 'E' || l.kind == '-') ? 2
                                : (l.kind == 'M' && j <= 6)      ? 4
                                                                 : 8;
                    if (variant & group)
                        ::low::decode<Batch>(shared_int4, l.kind, j, compact[i][j], s->input,
                                             s->scales, y, rows, width);
                    else
                        gemv_q8<false, Batch>(q.data, q.peaks, s->input, s->scales, y, rows, width,
                                              cudaStreamPerThread);
                } else if (full)
                    matvec<true><<<dim3(rows / 8, Batch), 256>>>(weight(w[j]), src, y, rows, width);
                else
                    matvec<<<dim3(rows / 8, Batch), 256>>>(weight(w[j]), src, y, rows, width);
            };
            // Write directly to the next projection's input during prefill.
            auto normalize = [&](auto *dst) {
                if (l.kind == 'M')
                    norm<D><<<n, 256>>>(r->streams, weight(w[0]), weight(w[1]), dst);
                else
                    norm<D, true><<<n, 256>>>(r->streams, weight(w[0]), weight(w[1]), dst);
            };
            const auto *shortcut =
                i + 1 < 72 && layer[i + 1].kind == 'E' ? layer[i + 1].w : nullptr;
            if constexpr (block) {
                if (!i)
                    normalize(prompt->input);
                width = D;
                if (fast && (!i || !fuse))
                    gemm.quantize(D);
                if (!i && shortcut)
                    norm<D><<<n, 256>>>(r->streams, weight(shortcut[8]), weight(shortcut[9]),
                                        prompt->shortcut);
            } else {
                bool paired = shortcut && compressed && gb10_fusion;
                if (paired)
                    norm_pair<<<dim3(n, 2), 256>>>(r->streams, weight(w[0]), weight(w[1]), r->x,
                                                   l.kind != 'M', weight(shortcut[8]),
                                                   weight(shortcut[9]), r->shortcut);
                else
                    normalize(r->x);
                if (paired && gb10_kernels && native_expert && side.stream) {
                    if (side.run(sampling_error, [&] {
                        decode_route<Batch>(shortcut, r, s->errors.target, true);
                        expert_pair(shortcut, r->route, r->latent, r->intermediate, r->bank, Batch,
                                    false);
                        decode_latent(r->bank, r->route, weight(shortcut[13]), r->latent, n, true);
                        decode_expand<Batch>(shortcut, r, true);
                    }))
                        return CUBLAS_STATUS_EXECUTION_FAILED;
                }
                input(r->x, D);
                if (shortcut && !paired)
                    norm<D><<<n, 256>>>(r->streams, weight(shortcut[8]), weight(shortcut[9]),
                                        r->shortcut);
            }
            if (l.kind == 'M') {
                const bool cold = fast && gb10_kernels && cold_pass(n, cold_pair);
                const auto values = gdp_values(n, cold, shortcut != nullptr);
                auto convolve = [&](float *x, int offset, int cols, int slot) {
                    float *h = s->history + l.slot * TAPS + offset;
                    if constexpr (block) {
                        const float *prev = position ? h + TAP_BANK : nullptr;
                        project(slot, nullptr, cols);
                        if (shorts) {
                            shorts->convolve(prompt, weight(w[slot + 4]), weight(w[13]),
                                             weight(w[14]), l.slot, slot, offset, cols);
                            return;
                        }
                        for (int j = 0; (j + 1) * WINDOW < n; ++j)
                            if (mid[j])
                                save_taps<<<dim3(cols / 256, 3), 256>>>(
                                    prompt->result + j * WINDOW * cols,
                                    mid[j]->history + l.slot * TAPS + offset, cols);
                        if (slot == 4) {
                            auto query = cold ? gdp_conv<true, true> : gdp_conv<true>;
                            query<<<3 * n, 256>>>(prompt->result, h, weight(w[8]), n, r->dt,
                                                  weight(w[13]), weight(w[14]), prompt->coeff,
                                                  prompt->gdp, prev);
                        } else if (slot == 5) {
                            auto key = cold ? gdp_conv<false, true> : gdp_conv<false>;
                            key<<<9 * n, 256>>>(prompt->result, h, weight(w[9]), n, r->beta, nullptr,
                                                nullptr, prompt->coeff, prompt->gdp, prev);
                        } else if (cold) {
                            auto kernel = values == GdpValues::Pairs ? cold_value_pairs : cold_values;
                            kernel<<<dim3(V / 256, n / 2), 256>>>(prompt->result, x, h,
                                                                  weight(w[10]), n, prev);
                        } else
                            prompt_conv<<<dim3(cols / 256, n), 256>>>(
                                prompt->result, x, h, weight(w[slot + 4]), n, cols, prev);
                    } else {
                        project(slot, x, cols);
                        conv<<<dim3(cols / 256, Multi ? Batch / Span : 1), 256>>>(
                            x, h, weight(w[slot + 4]), CONV, Multi ? Span : n, cols,
                            !Multi && Batch > 1 ? h + TAP_BANK : nullptr, TAP_BANK, lanes,
                            l.slot * TAPS + offset);
                    }
                };
                // Q/K/V use bit 4 and the gate uses bit 8. Leave partial INT4,
                // Q8 and the prompt path on the original sequence of launches.
                bool grouped = !block && gb10_projections && compressed && (variant & 12) == 12;
                if (grouped) {
                    const auto *m = compact[i];
                    mixer_decode::launch<Batch>(
                        mixer_decode::mode(Batch), {m[4], m[5], m[6], m[15]},
                        {weight(w[11]), weight(w[12]), weight(w[8]), weight(w[9]), weight(w[10])},
                        r->x, s->input, s->scales, {r->q, r->k, r->v, r->gate, r->beta, r->dt},
                        s->history + l.slot * TAPS, lanes, Multi ? Span : n, l.slot * TAPS);
                } else {
                    project(11, r->beta, 72);
                    project(12, r->dt, 24);
                    convolve(r->q, 0, Q, 4);
                    convolve(r->k, Q, K, 5);
                    convolve(r->v, Q + K, V, 6);
                    project(15, r->gate, 1536);
                }
                float *state = s->recurrent_state + l.slot * GDP_SIZE;
                if constexpr (block) {
                    Midpoints<float> saved{};
                    for (size_t j = 0; j < mid.size(); ++j)
                        if (mid[j])
                            saved[j] = mid[j]->state + l.slot * GDP_SIZE;
                    if (shorts) {
                        if (shorts->recur(prompt, l.slot))
                            return CUBLAS_STATUS_EXECUTION_FAILED;
                        if (layer[i + 1].kind == 'E')
                            prompt_experts(gemm, layer[i + 1].w, fast);
                    } else if (layer[i + 1].kind == 'E') {
                        prompt_experts(gemm, layer[i + 1].w, fast, state, saved);
                        if (gemm.status != CUBLAS_STATUS_SUCCESS)
                            return gemm.status;
                    } else if (prefill_recurrence(prompt->gdp, r->v, prompt->coeff, state, r->mixed,
                                                  n, saved, cudaStreamPerThread, values))
                        return CUBLAS_STATUS_EXECUTION_FAILED;
                    int packing = fast && gb10_fusion ? gate_packing::mode(n) : 0;
                    if (packing)
                        gemm.low_input = gate_packing::launch(packing, n, r->mixed, prompt->update,
                                                              weight(w[16]), prompt->low);
                    else {
                        prompt_gate<<<24 * n, 64>>>(r->mixed, prompt->update, weight(w[16]),
                                                    prompt->input);
                        if (fast)
                            gemm.quantize(1536);
                    }
                    width = 1536;
                } else {
                    recurrent<<<dim3(8, 24, Multi ? Batch / Span : 1), 256>>>(
                        r->q, r->k, r->v, r->dt, r->beta, weight(w[13]), weight(w[14]), state,
                        r->mixed, Multi ? Span : n,
                        !Multi && Batch > 1 ? state + GDP_BANK : nullptr, GDP_BANK, lanes, l.slot);
                    gate_norm<<<24 * n, 64>>>(r->mixed, r->gate, weight(w[16]));
                    input(r->mixed, 1536);
                }
                project(7, r->update, D);
            } else if (l.kind == '*') {
                const int *index = block || Multi ? nullptr : &s->step.position;
                // Only a preceding fused residual update can supply the BF16 rows.
                index_rows(gemm, r, r->streams, w, l.slot, index, true, lanes, reuse_index && i > 0);
                if (!fast)
                    project(4, r->q, 4096);
                project(5, r->k, 256);
                project(6, r->v, 256);
                auto *kv = cache + kv_offset(l.slot, capacity);
                if (shorts)
                    shorts->store_kv(r->k, r->v, l.slot);
                else
                    cache_rows<<<dim3(4, n), 128>>>(r->k, r->v, kv, position, index, lanes, l.slot);
                if (fast) {
                    // K and V are cached, so Q can keep the BF16 projection buffer.
                    project(4, nullptr, 4096);
                    auto output = dense[i][7].values ? AttentionOutput::Projection
                                                     : AttentionOutput::Rows;
                    Nvfp4 attention_input{};
                    if (shorts)
                        shorts->attend(gemm, prompt->result, prompt->input, l.slot);
                    else if (position >= WINDOW)
                        attention_input = fast_attend(gemm, kv, dsa->selected, gb10_kernels,
                                                      pipeline, position, 0, output);
                    else if (n > WINDOW)
                        attention_input = first_pair_attention(gemm, kv, dsa->selected, gb10_kernels,
                                                               pipeline, output);
                    else
                        gemm.attend(prompt->result, kv, prompt->input, position);
                    width = 4096;
                    if (attention_input.values)
                        gemm.low_input = attention_input;
                    else if (gb10_kernels && n >= 2048)
                        gemm.low_input =
                            packing::launch<2, true, false>(prompt->input, prompt->low, n, width);
                    else
                        gemm.low_input = pack_fp4<4, true>(prompt->input, prompt->low, n, width);
                } else {
                    if constexpr (block)
                        attention<4><<<dim3(4, n), 256>>>(r->q, kv, r->mixed, position + 1, index,
                                                          dsa->selected);
                    else
                        attend_step(r->q, kv, r->mixed, n, index, lanes, l.slot);
                    input(r->mixed, 4096, true);
                }
                project(7, r->update, D);
            } else {
                int hidden = l.kind == 'E' ? 4096 : 12288;
                if constexpr (block) {
                    project(4, nullptr, hidden);
                    width = hidden;
                    if (fast)
                        gemm.low_input =
                            gb10_kernels && n >= 2048
                                ? packing::launch<4, true, true>(prompt->result, prompt->low, n,
                                                                 hidden)
                                : pack_fp4<4, true, true>(prompt->result, prompt->low, n, hidden);
                    else
                        prompt_activation<<<n * hidden / 128, 128>>>(prompt->result, prompt->input);
                    project(5, r->update, D);
                } else {
                    project(4, r->ff, hidden);
                    input(r->ff, hidden, true, true);
                    project(5, r->update, D);
                }
                if (l.kind == 'E') {
                    if constexpr (block) {
                        if (layer[i - 1].kind != 'M')
                            prompt_experts(gemm, w, fast);
                        if (fast && gb10_fusion && n >= 256)
                            gemm.project(weight(w[14]), nullptr, D, 768, false, prompt->result,
                                         r->intermediate);
                        else {
                            norm<768><<<n, 256>>>(r->latent, nullptr, weight(w[13]), prompt->input);
                            width = 768;
                            project(14, r->extra, D);
                        }
                    } else if (side.pending) {
                        if (side.join(sampling_error))
                            return CUBLAS_STATUS_EXECUTION_FAILED;
                    } else {
                        decode_route<Batch>(w, r, s->errors.target, gb10_kernels && compressed);
                        // Interleave expert slots by weight footprint. W2
                        // rows are over five times wider, so use smaller
                        // panels to preserve L2 reuse for shared experts.
                        expert_pair(w, r->route, r->latent, r->intermediate, r->bank, Batch, false);
                        decode_latent(r->bank, r->route, weight(w[13]), r->latent, n,
                                      compressed && gb10_fusion);
                        decode_expand<Batch>(w, r, gb10_kernels && compressed);
                    }
                }
            }
            if (gemm.status != CUBLAS_STATUS_SUCCESS)
                return gemm.status;
            if constexpr (block) {
                const auto &next = layer[i + 1];
                // For an upcoming mixer + MoE pair, read the shortcut here,
                // before the mixer modifies the residuals.
                const auto *route =
                    i + 2 < 72 && layer[i + 2].kind == 'E' ? layer[i + 2].w : nullptr;
                gemm.low_input = prepare_prompt_stream(
                    n, r->streams, weight(w[2]), weight(w[3]), prompt->update,
                    l.kind == 'E' ? prompt->result : nullptr, i < 71 ? weight(next.w[0]) : nullptr,
                    i < 71 ? weight(next.w[1]) : nullptr, prompt->input, next.kind,
                    route ? weight(route[8]) : nullptr, route ? weight(route[9]) : nullptr,
                    prompt->shortcut, fuse ? prompt->low : nullptr,
                    reuse_index ? dsa->normed : nullptr);
            } else {
                write_stream<<<dim3(D / 256, 3, n), 256>>>(r->streams, weight(w[2]), weight(w[3]),
                                                           r->update,
                                                           l.kind == 'E' ? r->extra : nullptr);
            }
        }
        if (predict) {
            head<Batch, Multi>(r->streams + 3 * D * (n - Batch), compressed);
            if constexpr (Batch <= SLOTS) {
                sampling_error = sample<Batch, Multi>(s, scratch, filter);
                if (sampling_error != cudaSuccess)
                    return CUBLAS_STATUS_EXECUTION_FAILED;
            }
        }
        return gemm.status;
    }
};

// Built with --default-stream=per-thread so cuBLAS and the scalar kernels
// share the stream while single-position kernels can also be captured.
#define TRY(expr)                                                                                  \
    do {                                                                                           \
        cudaError_t rc = (expr);                                                                   \
        if (rc != cudaSuccess)                                                                     \
            return cudaGetErrorString(rc);                                                         \
    } while (0)
extern "C" size_t nc_snapshot_bytes() { return sizeof(Snapshot); }
struct MemoryBudget {
    uint64_t fixed_bytes, session_bytes, cache_bytes, margin_bytes, required_bytes;
};
static_assert(sizeof(MemoryBudget) == 40);

static MemoryBudget memory_budget(size_t bytes, size_t extra, size_t fp4, size_t sessions, int banks) {
    size_t fixed = bytes + sizeof(Prompt) + extra + fp4 + sizeof(IndexBuffers) + SCRATCH_BYTES;
    size_t session = sessions * (sizeof(Workspace) + banks * sizeof(Snapshot) + CONTEXT * sizeof(uint32_t));
    size_t cache = sessions * cache_bytes(CONTEXT);
    constexpr size_t margin = 4ULL << 30;
    return {fixed, session, cache, margin, fixed + session + cache + margin};
}

// Host-only estimate from validated tensor metadata. Neither sizing pass
// launches a kernel before the corresponding destination has been allocated.
extern "C" const char *nc_memory_budget(size_t bytes, const Layer *layers, size_t sessions, int banks,
                                        MemoryBudget *out) {
    constexpr size_t server_limit = CONTEXT == 524288 ? 4 : MAX_SESSIONS;
    if (!sessions || sessions > server_limit || (banks != 2 && banks != SNAPSHOTS))
        return "invalid cache configuration";
    Engine sizes{};
    std::memcpy(sizes.layer, layers, sizeof(sizes.layer));
    *out = memory_budget(bytes, sizes.layout(), sizes.dense_layout(), sessions, banks);
    return nullptr;
}

#ifdef NANO_PAGED_CONTEXT
static const char *init_pages(Session &seq) {
    if (auto *error = seq.pages.open())
        return error;
    seq.capacity = CONTEXT; // Fixed virtual stride, independent of mapped rows.
    seq.data = seq.pages.data();
    return nullptr;
}

// Called only by the scheduler, once a slot goes idle. A successful request
// keeps its immutable prompt. An incomplete prefill or failed request keeps none.
extern "C" const char *nc_reclaim(Engine *e, size_t slot, bool cached) {
    if (slot >= e->session_limit || e->pending)
        return "invalid cache release";
    auto &seq = e->sessions[slot];
    if (cached && (!seq.ready || seq.exact < 1))
        return "missing prompt for cache release";
    seq.pos = -1;
    if (!cached) {
        seq.ready = false;
        seq.cloned = seq.exact = seq.prompt_length = 0;
        std::fill_n(seq.lengths, SNAPSHOTS, 0);
    }
    auto *err = seq.pages.trim(seq.exact);
    if (err)
        seq.ready = false;
    return err;
}
#endif
extern "C" const char *nc_open(Engine **handle, size_t bytes, const Layer *layers,
                               const uint64_t *top, size_t context, size_t reserved, int banks,
                               bool tail_checkpoints, bool fast_top_k, bool fused_prefill, bool native_expert,
                               bool gb10_kernels, bool shared_int4, bool pipeline, bool gb10_fusion,
                               bool gb10_projections, bool gb10_decode_attention) {
    if (context != CONTEXT || !reserved || reserved > MAX_SESSIONS ||
        (banks != 2 && banks != SNAPSHOTS) || (tail_checkpoints && banks != SNAPSHOTS))
        return "invalid cache configuration";
    cudaDeviceProp prop{};
    TRY(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1)
        return "SM121 required";
    size_t free, total;
    TRY(cudaMemGetInfo(&free, &total));
    Engine *e = *handle = new (std::nothrow) Engine;
    if (!e)
        return "cannot allocate engine";
    e->bytes = bytes;
    e->tail_checkpoints = tail_checkpoints;
#ifdef NANO_PAGED_CONTEXT
    e->session_limit = reserved;
#endif
    e->fast_top_k = fast_top_k;
    e->fused_prefill = fused_prefill;
    e->native_expert = native_expert;
    e->gb10_kernels = gb10_kernels;
    e->shared_int4 = shared_int4;
    e->pipeline = e->parallel_suffix = pipeline;
    e->gb10_fusion = gb10_fusion;
    e->gb10_projections = gb10_projections;
    e->gb10_decode_attention = gb10_decode_attention;
    std::memcpy(e->layer, layers, sizeof(e->layer));
    std::memcpy(e->top, top, sizeof(e->top));
    size_t extra = e->layout();
    // On GB10 cudaMemGetInfo excludes reclaimable file pages. A second load
    // can otherwise be refused solely because the checkpoint is cached.
    auto fp4 = e->dense_layout();
    for (auto &seq : e->sessions)
        seq.banks = banks;
    size_t required = memory_budget(bytes, extra, fp4, reserved, banks).required_bytes;
    if (free < required) {
        if (FILE *info = fopen("/proc/meminfo", "r")) {
            char line[256];
            size_t kib = 0;
            while (fgets(line, sizeof(line), info)) {
                if (sscanf(line, "MemAvailable: %zu kB", &kib) == 1)
                    break;
            }
            fclose(info);
            free = std::min(total, kib * 1024);
        }
        if (free < required)
            return "insufficient GPU memory: reduce reserved sessions or stop other inference engines";
    }
    TRY(cudaMalloc(&e->base, bytes));
    for (size_t i = 0; i < reserved; ++i) {
        auto &seq = e->sessions[i];
        seq.capacity = CONTEXT;
        TRY(cudaMalloc(&seq.ws, sizeof(Workspace)));
#ifdef NANO_PAGED_CONTEXT
        if (auto *error = init_pages(seq))
            return error;
#else
        TRY(cudaMalloc(&seq.data, cache_bytes(CONTEXT)));
#endif
        if (reserved > 1)
            TRY(cudaMalloc(&seq.saved, seq.banks * sizeof(Snapshot)));
    }
    TRY(cudaMalloc(&e->prompt, sizeof(Prompt)));
    TRY(cudaMalloc(&e->dsa, sizeof(IndexBuffers)));
    e->bind(e->sessions[0]);
    TRY(cudaMalloc(&e->scratch, SCRATCH_BYTES));
    TRY(cudaMalloc(&e->quantized, extra));
    TRY(cudaMalloc(&e->low, fp4));
    TRY(e->gdp.open());
    TRY(e->side.open());
    if (cublasCreate(&e->handle) != CUBLAS_STATUS_SUCCESS ||
        cublasLtCreate(&e->lt) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(e->handle, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS)
        return "cuBLAS initialization failed";
    return nullptr;
}
extern "C" const char *nc_copy(Engine *e, size_t offset, const void *data, size_t bytes) {
    if (offset > e->bytes || bytes > e->bytes - offset)
        return "invalid upload range";
    TRY(cudaMemcpy(e->base + offset, data, bytes, cudaMemcpyHostToDevice));
    return nullptr;
}
static const char *solo_graphs(Engine *e, int first = 0);
extern "C" const char *nc_prepare(Engine *e) {
    e->convert(e->top[6], e->top[7], D * 2 * D);
    for (const auto &l : e->layer) {
        const auto *w = l.w;
        if (l.kind == '*') {
            e->convert(w[17], w[18], D * 512);
            for (int j = 0; j < 4; j++)
                e->convert(w[4 + j], w[8 + j], D * ((j == 0 || j == 3) ? 4096 : 256));
        } else if (l.kind == '-' || l.kind == 'E') {
            int n = D * (l.kind == 'E' ? 4096 : 12288);
            e->convert(w[4], w[6], n);
            e->convert(w[5], w[7], n);
            if (l.kind == 'E') {
                pack_experts<768><<<512 * 4096 / 8, 256>>>(e->base + w[15], e->base + w[16]);
                pack_experts<4096><<<512 * 768 / 8, 256>>>(e->base + w[17], e->base + w[18]);
            }
        }
    }
    e->layout();
    for (int i = 0; i < 74; i++)
        for (int j = 0; j < 2 && e->layer[i].kind == 'E'; j++)
            if (auto *error = pack_scale_plane(e->base + e->layer[i].w[16 + 2 * j],
                                               e->scale_codes[i][j], 512, j ? 4096 : 768))
                return error;
    e->dense_layout();
    TRY(cudaGetLastError());
    TRY(cudaDeviceSynchronize());
    return solo_graphs(e);
}

static const char *solo_graphs(Engine *e, int first) {
    const int end = first == SPARSE_DRAFT_GRAPH ? GRAPHS + 1 : GRAPHS;
    for (int q = first; q < end; q++) {
        if (e->graph[q])
            continue;
        cudaGraph_t graph = nullptr;
        e->sampling_error = cudaSuccess;
        TRY(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        if (q < 2)
            e->forward(&e->s->row, 1, e->s->step.ids, q != 0, true);
        else if (q == 2)
            e->verify<2>();
        else if (q == 3)
            e->verify<3>();
        else if (q == 4)
            e->verify<4>();
        else if (q == 5)
            e->verify<5>();
        else if (q == 6)
            e->verify<6>();
        else if (q == SPARSE_DRAFT_GRAPH)
            e->propose(0, true);
        else
            e->propose(q - DRAFT_GRAPH);
        TRY(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        if (e->sampling_error != cudaSuccess) {
            cudaGraphDestroy(graph);
            return cudaGetErrorString(e->sampling_error);
        }
        auto status = instantiate_prioritized(&e->graph[q], graph);
        cudaGraphDestroy(graph);
        TRY(status);
        TRY(cudaGraphUpload(e->graph[q], cudaStreamPerThread));
    }
    TRY(cudaStreamSynchronize(cudaStreamPerThread));
    return nullptr;
}
static void release_graphs(Session &seq) {
    for (auto &set : seq.graphs)
        for (auto &g : set)
            if (g) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
}
extern "C" int nc_variant(Engine *e) { return e->variant; }
// Test-only, between requests. The draft graphs capture this setting. All
// verifier graphs and every saved prefix can be kept across the comparison.
extern "C" const char *nc_suffix_trial(Engine *e, bool parallel) {
    if (e->pending)
        return "pending speculative commit";
    TRY(cudaStreamSynchronize(cudaStreamPerThread));
    if (e->parallel_suffix != parallel) {
        for (auto &seq : e->sessions)
            for (auto &set : seq.graphs)
                for (int q = DRAFT_GRAPH; q < GRAPHS; ++q)
                    if (set[q]) {
                        TRY(cudaGraphExecDestroy(set[q]));
                        set[q] = nullptr;
                    }
        e->parallel_suffix = parallel;
    }
    e->bind(e->sessions[0]);
    return solo_graphs(e, 1);
}
// Test-only settings between cold prompts. The prefill kernels are not
// captured in the verifier graphs and have no persistent layout changes.
extern "C" const char *nc_group_trial(Engine *e, int v) {
    if (e->pending || v < 0 || size_t(v) >= std::size(prefill_trial::grid) ||
        prefill_trial::width(v) != 16)
        return "invalid prefill grid";
    TRY(cudaStreamSynchronize(cudaStreamPerThread));
    e->group_trial = v;
    return nullptr;
}
// Test-only. Read immediately after prefill, before any decode reuses scratch.
extern "C" const char *nc_prefill_logits(Engine *e, size_t slot, uint32_t *out, size_t count) {
    if (slot >= e->session_limit)
        return "invalid prefix slot";
    const auto &seq = e->sessions[slot];
    if (e->pending || !seq.ready || seq.pos != seq.exact || count != VOCAB)
        return "unavailable prefill logits";
    TRY(cudaMemcpy(out, seq.ws->logits, VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
    return nullptr;
}
// Test-only, after a committed step. The final target token has no following
// input yet. A rejected proposal may still occupy the next physical row.
extern "C" const char *nc_draft_rows(Engine *e, size_t slot, uint16_t *out, size_t rows) {
    if (slot >= e->session_limit || e->pending || !rows || rows > WINDOW)
        return "invalid draft row request";
    const auto &seq = e->sessions[slot];
    if (!seq.ready || seq.pos != int(rows) + 1)
        return "unexpected draft position";
    TRY(cudaMemcpy(out, seq.data + kv_offset(8, seq.capacity), rows * 512 * sizeof(BF),
                   cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(out + rows * 512, seq.keys() + 8 * seq.capacity * 128, rows * 128 * sizeof(BF),
                   cudaMemcpyDeviceToHost));
    return nullptr;
}
// Offline comparison only, between complete, cold sets of requests.
extern "C" const char *nc_configure(Engine *e, int variant);
extern "C" const char *nc_trials(Engine *e, bool fast_top_k, bool fused_prefill, bool native_expert,
                                 bool gb10_kernels, bool shared_int4, bool pipeline,
                                 bool gb10_fusion, bool gb10_projections,
                                 bool gb10_decode_attention) {
    if (e->pending)
        return "pending speculative commit";
    TRY(cudaStreamSynchronize(cudaStreamPerThread));
    e->fast_top_k = fast_top_k;
    e->fused_prefill = fused_prefill;
    if (e->native_expert != native_expert || e->gb10_kernels != gb10_kernels ||
        e->shared_int4 != shared_int4 || e->pipeline != pipeline ||
        e->parallel_suffix != pipeline || e->gb10_fusion != gb10_fusion ||
        e->gb10_projections != gb10_projections ||
        e->gb10_decode_attention != gb10_decode_attention) {
        // The graph set includes verifier and draft kernels.
        e->native_expert = native_expert;
        e->gb10_kernels = gb10_kernels;
        e->shared_int4 = shared_int4;
        e->pipeline = e->parallel_suffix = pipeline;
        e->gb10_fusion = gb10_fusion;
        e->gb10_projections = gb10_projections;
        e->gb10_decode_attention = gb10_decode_attention;
        return nc_configure(e, e->variant);
    }
    return nullptr;
}
extern "C" const char *nc_pair_limit(Engine *e, int limit) {
    if (limit < 0 || limit > SLOTS / 2)
        return "invalid paired batch limit";
    e->pair_limit = limit;
    return nullptr;
}
// Used only by the offline test harness, before starting a fresh prompt.
extern "C" const char *nc_configure(Engine *e, int variant) {
    if (variant < 0 || variant > 15)
        return "invalid precision variant";
    TRY(cudaStreamSynchronize(cudaStreamPerThread));
    for (auto &set : e->multi)
        for (auto &g : set)
            if (g) {
                TRY(cudaGraphExecDestroy(g));
                g = nullptr;
            }
    for (auto &seq : e->sessions)
        release_graphs(seq);
    e->variant = variant;
    e->bind(e->sessions[0]);
    return solo_graphs(e);
}

// Keep only enough K/V space for this session. Growth preserves all valid
// rows, including the immutable prefix. Shared batch graphs read addresses
// from the step descriptor, so only this slot's solo graphs need rebuilding.
static const char *reserve(Session &seq, int needed, int keep) {
#ifdef NANO_PAGED_CONTEXT
    if (!seq.pages.covers(keep) || keep > needed || needed > CONTEXT)
        return "invalid paged cache range";
#endif
    if (!seq.ids) {
        seq.ids.reset(new (std::nothrow) uint32_t[CONTEXT]);
        if (!seq.ids)
            return "cannot allocate prefix IDs";
    }
    if (!seq.ws)
        TRY(cudaMalloc(&seq.ws, sizeof(Workspace)));
    if (!seq.saved)
        TRY(cudaMalloc(&seq.saved, seq.banks * sizeof(Snapshot)));
#ifdef NANO_PAGED_CONTEXT
    // Replacing a long prompt must not hold its evicted suffix throughout
    // the next generation. Only shrink at a tile boundary.
    if (seq.pages.mapped() - needed >= seq.pages.tile())
        return seq.pages.trim(needed);
    return seq.pages.grow(needed);
#else
    if (seq.capacity >= needed)
        return nullptr;
    int capacity = std::min(CONTEXT, std::max({16384, 2 * seq.capacity, needed + 8192}));
    capacity = (capacity + 2047) / 2048 * 2048;
    BF *data = nullptr;
    TRY(cudaMalloc(&data, cache_bytes(capacity)));
    if (keep) {
        // The last MTP pair may be absent and is reconstructed before use.
        auto rc = cudaMemcpy2D(data, capacity * 512 * sizeof(BF), seq.data,
                               seq.capacity * 512 * sizeof(BF), keep * 512 * sizeof(BF), 9,
                               cudaMemcpyDeviceToDevice);
        if (!rc)
            rc = cudaMemcpy2D(data + kv_offset(9, capacity), capacity * 128 * sizeof(BF), seq.keys(),
                              seq.capacity * 128 * sizeof(BF), keep * 128 * sizeof(BF), 9,
                              cudaMemcpyDeviceToDevice);
        if (rc) {
            cudaFree(data);
            return cudaGetErrorString(rc);
        }
    }
    release_graphs(seq);
    cudaFree(seq.data);
    seq.data = data;
    seq.capacity = capacity;
    return nullptr;
#endif
}

constexpr int DEFERRED = SLOTS + SLOTS / 2;
constexpr int WIDE_PAIRS = DEFERRED + SLOTS / 2 + 1;
static const char *batch_graph(Engine *e, int batch) {
    // A wide capture must take index_rows' dense early return at every layer.
    // The DSA histograms and sampling filters only have eight decode rows.
    if (batch == WIDE_PAIRS &&
        (DECODE_ROWS == SLOTS || !e->dense_only || e->filter != Filter::Off))
        return "wide verifier requires dense greedy decoding";
    auto &exec = e->multi[e->graph_set()][batch];
    if (exec)
        return nullptr;
    cudaGraph_t graph = nullptr;
    e->sampling_error = cudaSuccess;
    TRY(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    switch (batch) {
    case 2:
        e->together<2>();
        break;
    case 3:
        e->together<3>();
        break;
    case 4:
        e->together<4>();
        break;
    case 5:
        e->together<5>();
        break;
    case 6:
        e->together<6>();
        break;
    case 7:
        e->together<7>();
        break;
    case 8:
        e->together<8>();
        break;
    case SLOTS + 2:
        e->pairs<2>();
        break;
    case SLOTS + 3:
        e->pairs<3>();
        break;
    case SLOTS + 4:
        e->pairs<4>();
        break;
    case DEFERRED + 1:
        e->pairs<1, true>();
        break;
    case DEFERRED + 2:
        e->pairs<2, true>();
        break;
    case DEFERRED + 3:
        e->pairs<3, true>();
        break;
    case DEFERRED + 4:
        e->pairs<4, true>();
        break;
    case WIDE_PAIRS:
        if constexpr (DECODE_ROWS > SLOTS)
            e->pairs<SLOTS>();
        break;
    }
    TRY(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    if (e->sampling_error != cudaSuccess) {
        cudaGraphDestroy(graph);
        return cudaGetErrorString(e->sampling_error);
    }
    auto status = instantiate_prioritized(&exec, graph);
    cudaGraphDestroy(graph);
    TRY(status);
    return nullptr;
}
static const char *prediction(Engine *e, int *result) {
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(result, e->s->result.token, sizeof(int), cudaMemcpyDeviceToHost));
    if (*result == -2)
        return "invalid expert routing scores";
    if (*result < 0 || *result >= VOCAB)
        return "non-finite logits";
    return nullptr;
}
extern "C" const char *nc_full_score(Engine *e, uint32_t token, int *best, float *logprob) {
    if (token >= VOCAB)
        return "invalid score token";
    auto *s = e->s;
    TRY(cudaMemcpy(s->step.ids, &token, sizeof(token), cudaMemcpyHostToDevice));
    matvec<true><<<VOCAB / 8, 256>>>(e->weight(e->top[3]), s->last, s->logits, VOCAB, D);
    prompt_logprob<<<1, 512>>>(s->logits, s->step.ids, e->dsa->logprobs);
    argmax<false><<<256, 256>>>(s);
    argmax<true><<<1, 256>>>(s);
    TRY(cudaMemcpy(logprob, e->dsa->logprobs, sizeof(float), cudaMemcpyDeviceToHost));
    return prediction(e, best);
}
extern "C" const char *nc_step(Engine *e, uint32_t token, int *result) {
    if (token >= VOCAB || e->position < 0 || e->position >= CONTEXT)
        return "token or position out of range";
#ifdef NANO_PAGED_CONTEXT
    if (auto *err = e->bound->pages.grow(e->position + 1))
        return err;
#endif
    Workspace::Step step{{token}, e->position++, {}};
    TRY(cudaMemcpy(&e->s->step, &step, sizeof(step), cudaMemcpyHostToDevice));
    if (e->mode == Reference || e->mode == Eager) {
        auto rc = e->forward(&e->s->row, 1, e->s->step.ids, false, result != nullptr);
        if (rc != CUBLAS_STATUS_SUCCESS)
            return cublasGetStatusString(rc);
    } else {
        TRY(cudaGraphLaunch(e->graph[e->mode != Bf16], cudaStreamPerThread));
    }
    if (result)
        return prediction(e, result);
    TRY(cudaGetLastError());
    return nullptr;
}
extern "C" const char *nc_verify(Engine *e, uint32_t token, int batch, uint32_t *out, int *count,
                                 int *proposed) {
    int pos = e->position;
    if (token >= VOCAB || pos < 1 || batch < 2 || batch > VERIFY || pos + batch > CONTEXT ||
        e->mode < Mtp1 || (e->mode != Mtp && batch > e->mode - Mtp1 + 2))
        return "invalid speculation request";
#ifdef NANO_PAGED_CONTEXT
    if (auto *err = e->bound->pages.grow(pos + batch))
        return err;
#endif
    Workspace::Step step{{token}, pos};
    for (int i = 0; i < batch - 1; ++i)
        step.draft_position[i] = pos - 1 + i;
    auto *s = e->s;
    TRY(cudaMemcpy(&s->step, &step, sizeof(step), cudaMemcpyHostToDevice));
    // Discarded verifier rows and the draft have independent error flags.
    // Only the accepted prefix is examined, and none leak into the next round.
    TRY(cudaMemsetAsync(&s->errors, 0, sizeof(s->errors), cudaStreamPerThread));
    int width = 1;
    for (int i = 0; i < batch - 1; i++) {
        TRY(cudaGraphLaunch(e->graph[DRAFT_GRAPH + i], cudaStreamPerThread));
        if (e->mode == Mtp) {
            float p;
            TRY(cudaMemcpy(&p, &s->list.probability, sizeof(float), cudaMemcpyDeviceToHost));
            // An uncertain draft still primes K/V for the current input.
            // Avoid an extra target row, or stop extending a marginal draft.
            if (!(p >= (i < 3 ? 0.40f : 0.65f)))
                break;
            width++;
            if (p < (i < 2 ? 0.80f : 0.92f))
                break;
        } else {
            width++;
        }
    }
    batch = width;
    *proposed = batch - 1;
    if (batch == 1) {
        add_candidates<<<1, 1>>>(&s->list, s->step.ids, 1, pos);
        TRY(cudaGraphLaunch(e->graph[1], cudaStreamPerThread));
        shortlist<<<BUCKETS, 256>>>(s->logits, &s->list, nullptr);
        int next;
        if (auto *error = prediction(e, &next))
            return error;
        out[0] = next;
        *count = 1;
        e->position++;
        return nullptr;
    }
    TRY(cudaGraphLaunch(e->graph[batch], cudaStreamPerThread));
    Workspace::Result verified;
    TRY(cudaMemcpy(&verified, &s->result, sizeof(verified), cudaMemcpyDeviceToHost));
    int n = verified.committed;
    if (n < 1 || n > batch)
        return "invalid accepted prefix";
    for (int i = 0; i < n; i++) {
        if (verified.token[i] == -2)
            return "invalid expert routing scores";
        if (verified.token[i] < 0 || verified.token[i] >= VOCAB)
            return "non-finite logits";
        out[i] = verified.token[i];
    }
    if (n < batch) {
        TRY(cudaMemcpyAsync(s->recurrent_state, s->recurrent_state + n * GDP_BANK,
                            GDP_BANK * sizeof(float), cudaMemcpyDeviceToDevice,
                            cudaStreamPerThread));
        TRY(cudaMemcpyAsync(s->history, s->history + n * TAP_BANK, TAP_BANK * sizeof(float),
                            cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    *count = n;
    e->position += n;
    return nullptr;
}
// Extensions can crowd the early banks. When full, evict the bank with the
// least saved replay work over possible edit positions: the gap back to the
// previous bank times the number of edits before the following bank.
static int replacement_bank(const size_t *lengths, size_t end) {
    int bank = 1;
    size_t least = SIZE_MAX;
    for (int i = 1; i < SNAPSHOTS; ++i) {
        if (!lengths[i])
            return i;
        size_t left = 0, right = end;
        for (int j = 1; j < SNAPSHOTS; ++j) {
            if (lengths[j] < lengths[i])
                left = std::max(left, lengths[j]);
            if (lengths[j] > lengths[i])
                right = std::min(right, lengths[j]);
        }
        size_t cost = (lengths[i] - left) * (right - lengths[i]);
        if (cost < least) {
            bank = i;
            least = cost;
        }
    }
    return bank;
}

// This host-only planner is also used by the scheduler's model-free tests.
// Retain actual banks from the verified prefix; never invent snapshots for
// windows skipped by a previous prefill or a resume.
static bool plan_checkpoints(size_t *lengths, size_t count, size_t start, size_t n, int banks,
                             bool tail = false) {
    if (count != SNAPSHOTS || !n || start > n || n > INT32_MAX ||
        (start % WINDOW && lengths[0] != start))
        return false;
    for (int i = 0; i < SNAPSHOTS; ++i)
        if (lengths[i] > start)
            lengths[i] = 0;
    lengths[0] = n % WINDOW ? n : 0;
    size_t aligned = n / WINDOW * WINDOW;
    if (banks == 2) {
        lengths[1] = aligned;
        std::fill_n(lengths + 2, SNAPSHOTS - 2, 0);
        return true;
    }
    bool keep_all = aligned <= WINDOW + (SNAPSHOTS - 2) * PAIR_ROWS;
    if (tail && !keep_all) {
        // Bias the same four intermediate banks towards edits near the end.
        // A 4096-row pass already supports saving its middle 2048-row state.
        // On resume only schedule positions the remaining passes will visit.
        for (size_t d : {2, 4, 8, 16}) {
            size_t end = (aligned / WINDOW * (d - 1) / d) * WINDOW;
            if (end > start)
                lengths[replacement_bank(lengths, end)] = end;
        }
        if (aligned > start)
            lengths[replacement_bank(lengths, aligned)] = aligned;
        return true;
    }
    for (size_t pos = start; pos < aligned;) {
        size_t end = pos + prefill_span(int(pos), int(n - pos));
        // For long prompts, keep the first chunk end crossing each fifth.
        if (keep_all || end * (SNAPSHOTS - 1) / aligned != pos * (SNAPSHOTS - 1) / aligned)
            lengths[replacement_bank(lengths, end)] = end;
        pos = end;
    }
    return true;
}
extern "C" bool nc_plan_checkpoints(size_t *lengths, size_t count, size_t start, size_t n, bool tail) {
    return plan_checkpoints(lengths, count, start, n, SNAPSHOTS, tail);
}

extern "C" const char *nc_checkpoints(Engine *e, size_t slot, size_t *lengths, size_t count) {
    if (slot >= e->session_limit || count != SNAPSHOTS || !e->sessions[slot].ready)
        return "unavailable prefix checkpoints";
#ifdef NANO_PAGED_CONTEXT
    const auto &seq = e->sessions[slot];
    if (!seq.pages.covers(seq.exact))
        return "unmapped prefix checkpoints";
#endif
    std::copy_n(e->sessions[slot].lengths, SNAPSHOTS, lengths);
    return nullptr;
}

#ifdef NANO_PAGED_CONTEXT
// cudaMemcpy2D validates the whole pitched extent including the unmapped
// space between layers. Copy only live rows, across tile boundaries.
__global__ void copy_prefix_rows(uint4 *dst, const uint4 *src, size_t length, size_t width) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < (length - (blockIdx.y == 8)) * width) {
        size_t at = size_t(blockIdx.y) * CONTEXT * width + i;
        dst[at] = src[at];
    }
}
#endif

// Called only after the scheduler has checked cache scope, IDs and images. Never
// copy mutable decode state or the MTP pair that depends on the next token.
extern "C" const char *nc_clone_prefix(Engine *e, size_t from, size_t to, size_t length, size_t n,
                                       float *ms = nullptr) {
    if (from >= e->session_limit || to >= e->session_limit || from == to || !length ||
        length > n || n >= CONTEXT)
        return "invalid prefix copy";
    auto &src = e->sessions[from];
    auto &dst = e->sessions[to];
    if (!src.ready || !src.has_checkpoint(length) || length > size_t(src.exact) || src.banks != dst.banks)
        return "unavailable source checkpoint";
#ifdef NANO_PAGED_CONTEXT
    if (!src.pages.covers(int(length)))
        return "unmapped source checkpoint";
#endif
    dst.ready = false;
    dst.cloned = 0;
    dst.pos = -1;
#ifdef NANO_PAGED_CONTEXT
    if (auto *err = reserve(dst, int(length), 0))
#else
    if (auto *err = reserve(dst, int(n), 0))
#endif
        return err;
    struct Timer {
        cudaEvent_t start = nullptr, end = nullptr;
        ~Timer() {
            if (start)
                cudaEventDestroy(start);
            if (end)
                cudaEventDestroy(end);
        }
    } t;
    if (ms) {
        TRY(cudaEventCreate(&t.start));
        TRY(cudaEventCreate(&t.end));
        TRY(cudaEventRecord(t.start, cudaStreamPerThread));
    }
    auto copy = [&](BF *out, const BF *in, size_t cols) -> cudaError_t {
#ifdef NANO_PAGED_CONTEXT
        size_t width = cols * sizeof(BF) / sizeof(uint4);
        copy_prefix_rows<<<dim3((length * width + 255) / 256, 9), 256>>>(
            reinterpret_cast<uint4 *>(out), reinterpret_cast<const uint4 *>(in), length, width);
        return cudaGetLastError();
#else
        size_t dp = dst.capacity * cols * sizeof(BF), sp = src.capacity * cols * sizeof(BF);
        auto rc = cudaMemcpy2DAsync(out, dp, in, sp, length * cols * sizeof(BF), 8,
                                    cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        if (rc || length == 1)
            return rc;
        return cudaMemcpyAsync(out + 8 * dst.capacity * cols, in + 8 * src.capacity * cols,
                               (length - 1) * cols * sizeof(BF), cudaMemcpyDeviceToDevice,
                                cudaStreamPerThread);
#endif
    };
    TRY(copy(dst.data, src.data, 512));
    TRY(copy(dst.keys(), src.keys(), 128));
    for (int i = 0; i < src.banks; ++i) {
        size_t at = src.lengths[i];
        dst.lengths[i] = at <= length ? at : 0;
        if (dst.lengths[i]) {
            size_t bytes = at == size_t(src.exact) ? sizeof(Snapshot) : offsetof(Snapshot, logits);
            TRY(cudaMemcpyAsync(dst.saved + i, src.saved + i, bytes, cudaMemcpyDeviceToDevice,
                                cudaStreamPerThread));
        }
    }
    if (ms) {
        TRY(cudaEventRecord(t.end, cudaStreamPerThread));
        TRY(cudaEventSynchronize(t.end));
        TRY(cudaEventElapsedTime(ms, t.start, t.end));
    }
    std::copy_n(src.ids.get(), length, dst.ids.get());
    dst.exact = length == size_t(src.exact) ? src.exact : 0;
    // Only nc_part can consume a clone. It validates the IDs, restores the
    // selected bank and initializes this request's own MTP list and settings.
    dst.cloned = int(length);
    return nullptr;
}

static const char *snapshot(Session &seq, int length, bool restore, bool with_logits) {
    int bank = seq.bank(length);
    if (bank < 0)
        return "unavailable prefix checkpoint";
    Snapshot *p = seq.saved + bank;
    auto transfer = [&](float *live, float *saved, int n) {
        return cudaMemcpyAsync(restore ? live : saved, restore ? saved : live,
                               size_t(n) * sizeof(float), cudaMemcpyDeviceToDevice,
                               cudaStreamPerThread);
    };
    TRY(transfer(seq.ws->recurrent_state, p->state, GDP_BANK));
    TRY(transfer(seq.ws->history, p->history, TAP_BANK));
    TRY(transfer(seq.ws->last, p->last, D));
    if (with_logits)
        TRY(transfer(seq.ws->logits, p->logits, VOCAB));
    return nullptr;
}

static const char *prefill_rows(Engine *e, const uint32_t *block, int rows, bool final,
                                bool speculative, float *logprobs, bool checkpoint,
                                Midpoints<Snapshot> mid = {}, const BF *const *images = nullptr,
                                bool cold_pair = false) {
    if (e->position)
        TRY(cudaMemcpyAsync(e->s->history + TAP_BANK, e->s->history, TAP_BANK * sizeof(float),
                            cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    auto *r = &e->prompt->rows;
    auto status = e->forward(r, rows, block, false, final, mid, images, cold_pair);
    if (status != CUBLAS_STATUS_SUCCESS)
        return cublasGetStatusString(status);
    int pairs = rows - int(final);
    if (logprobs && pairs) {
        status = e->score_rows(r->streams, block + 1, pairs);
        if (status != CUBLAS_STATUS_SUCCESS)
            return cublasGetStatusString(status);
        int first = e->position + 1;
        TRY(cudaMemcpy(logprobs + first, e->dsa->logprobs + first, pairs * sizeof(float),
                       cudaMemcpyDeviceToHost));
    }
    if (speculative && pairs) {
        norm<D><<<pairs, 256>>>(r->streams, e->weight(e->top[1]), e->weight(e->top[2]), r->extra);
        for (int j = 0; (j + 1) * WINDOW < rows; ++j)
            if (mid[j])
                TRY(cudaMemcpyAsync(mid[j]->last, r->extra + ((j + 1) * WINDOW - 1) * D,
                                    D * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        if (!final && checkpoint)
            TRY(cudaMemcpyAsync(e->s->last, r->extra + (pairs - 1) * D, D * sizeof(float),
                                cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        status = e->draft_cache<1>(r, block + 1, r->extra, pairs, nullptr, false, nullptr,
                                   images ? images + 1 : nullptr);
        if (status != CUBLAS_STATUS_SUCCESS)
            return cublasGetStatusString(status);
    }
    TRY(cudaGetLastError());
    return nullptr;
}
extern "C" const char *nc_prefill(Engine *e, const uint32_t *ids, size_t n, int mode, int *result,
                                  size_t min_tokens, float *logprobs, float temperature,
                                  uint64_t seed, int top_k, double top_p) {
    e->sessions[0].exact = e->sessions[0].cloned = 0;
    e->sessions[0].pos = 0;
    e->sessions[0].ready = false;
    if (!n || n >= CONTEXT || min_tokens > CONTEXT - n || mode < Reference || mode > Fp4q8)
        return "invalid prompt or mode";
    for (size_t i = 0; i < n; i++)
        if (ids[i] >= VOCAB)
            return "invalid token";
    int last = int(n) - 1;
    sampling::Options sampling{seed, temperature, last, top_k, top_p};
    e->sessions[0].filter = filter_kind(sampling, e->fast_top_k);
#ifdef NANO_PAGED_CONTEXT
    auto &primary = e->sessions[0];
    if (auto *err = primary.pages.trim(0))
        return err;
#endif
    e->bind(e->sessions[0]);
    if (!e->graph[0])
        if (auto *err = solo_graphs(e))
            return err;
    e->position = 0;
    e->mode = Mode(mode);
    // Cache rows are overwritten before use. Only the recurrent state must
    // be cleared, including the three raw convolution taps.
    TRY(cudaMemset(e->s->recurrent_state, 0, GDP_BANK * sizeof(float)));
    TRY(cudaMemset(e->s->history, 0, TAP_BANK * sizeof(float)));
    TRY(cudaMemset(&e->s->errors, 0, sizeof(e->s->errors)));
    int allow = int(n + min_tokens) - 1;
    TRY(cudaMemcpy(&e->s->sampling, &sampling, sizeof(sampling), cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(&e->s->allow_eos, &allow, sizeof(int), cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(&e->s->step.position, &last, sizeof(int), cudaMemcpyHostToDevice));
    if (e->mode == Reference) {
        if (logprobs)
            return "prompt scores require block prefill";
        for (size_t i = 0; i < n; i++)
            if (auto *error = nc_step(e, ids[i], i + 1 == n ? result : nullptr))
                return error;
        return nullptr;
    }
    TRY(cudaMemcpy(e->prompt->ids, ids, n * sizeof(*ids), cudaMemcpyHostToDevice));
    bool speculative = mode >= Mtp1 && mode != Fp4q8;
    if (speculative) {
        TRY(cudaMemset(&e->s->list, 0, sizeof(DraftList)));
        add_candidates<<<(n + 255) / 256, 256>>>(&e->s->list, e->prompt->ids, n, 0);
    }
    if (logprobs)
        logprobs[0] = 0;
    for (int start = 0; start < int(n);) {
        int rows = prefill_span(start, int(n) - start);
#ifdef NANO_PAGED_CONTEXT
        if (auto *err = primary.pages.grow(start + rows))
            return err;
#endif
        bool final = start + rows == int(n);
        e->position = start;
        if (auto *err =
                prefill_rows(e, e->prompt->ids + start, rows, final, speculative, logprobs, false))
            return err;
        start += rows;
    }
    // Both FP4 modes share the same target, with or without drafts.
    if (mode == Fp4 || mode == Fp4q8)
        e->mode = speculative ? Mtp : Q8;
    e->position = int(n);
    if (speculative)
        shortlist<<<BUCKETS, 256>>>(e->s->logits, &e->s->list, nullptr);
    return prediction(e, result);
}
static const char *begin_prefix(Engine *e, Session &seq, const uint32_t *ids, int n, int minimum,
                                int start, bool resume, bool exact, float *scores) {
    seq.resumed = resume;
    seq.allow = n + minimum - 1;
    if (resume) {
        if (auto *err = snapshot(seq, start, true, exact && start == seq.exact))
            return err;
    } else {
        TRY(cudaMemset(seq.ws->recurrent_state, 0, GDP_BANK * sizeof(float)));
        TRY(cudaMemset(seq.ws->history, 0, TAP_BANK * sizeof(float)));
        if (scores)
            scores[0] = 0;
    }
    if (!plan_checkpoints(seq.lengths, SNAPSHOTS, start, n, seq.banks, e->tail_checkpoints))
        return "invalid prefix plan";
    seq.prompt_length = n;
    std::copy_n(ids, n, seq.ids.get());
    auto *list = &seq.ws->list;
    TRY(cudaMemset(list, 0, offsetof(DraftList, prefix)));
    TRY(cudaMemcpy(list->prefix, ids, n * sizeof(*ids), cudaMemcpyHostToDevice));
    int candidates = std::min(n, WINDOW);
    add_candidates<<<(candidates + 255) / 256, 256>>>(list, list->prefix, candidates, 0);
    return nullptr;
}

static const char *bind_prefix(Engine *e, Session &seq, int start, bool final,
                               const sampling::Options &sampling) {
    seq.filter = filter_kind(sampling, e->fast_top_k);
    seq.greedy = sampling.temperature == 0;
    seq.pos = start;
    e->bind(seq);
    seq.pos = -1; // An errored block cannot be continued or shared.
    e->mode = Fp4;
    auto *s = seq.ws;
    TRY(cudaMemset(&s->errors, 0, sizeof(s->errors)));
    if (final) {
        TRY(cudaMemcpy(&s->sampling, &sampling, sizeof(sampling), cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(&s->allow_eos, &seq.allow, sizeof(int), cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(&s->step.position, &sampling.start, sizeof(int), cudaMemcpyHostToDevice));
    }
    return nullptr;
}

// The prefix ID buffer belongs to its session. Only scratch space is shared
// between calls: other prefills and decoding steps can run between chunks.
extern "C" const char *nc_part(Engine *e, size_t slot, const uint32_t *ids, size_t n,
                               size_t minimum, size_t offset, int resume, float *scores, int *out,
                               float temperature, uint64_t seed, int top_k, double top_p,
                                size_t stop, const uint32_t *positions = nullptr,
                                const uint16_t *visual = nullptr, size_t patches = 0,
                                bool cold_pair = false) {
    if (slot >= e->session_limit || !n || n >= CONTEXT || minimum > CONTEXT - n || offset > n ||
        (!resume && offset % WINDOW) || (resume && (!offset || scores)))
        return "invalid prefix segment";
    auto &seq = e->sessions[slot];
    const bool wide = e->gb10_fusion && !resume && (!offset || !seq.resumed);
    if (stop > n || !valid_prefill_end(int(offset), int(n), int(stop), scores != nullptr, wide))
        return "invalid prefix boundary";
    if (cold_pair && (CONTEXT != 270336 || !wide || scores || patches || stop - offset != PAIR_ROWS))
        return "invalid cold prefill pair";
    int start = int(offset), end = int(stop);
    bool final = end == int(n);
    *out = -1;
    // Per-block staging also covers the drafter's one-token lookahead. No
    // device pointer to a previous request survives this synchronous call.
    std::unique_ptr<BF, decltype(&cudaFree)> storage(nullptr, cudaFree);
    const BF **images = nullptr;
    if (patches) {
        if (!positions || !visual || scores || stop == offset ||
            stop - offset > PAIR_ROWS || patches > stop - offset + !final)
            return "invalid image block";
        const BF *map[PAIR_ROWS + 1] = {};
        const size_t bytes = patches * D * sizeof(BF);
        const size_t lookup = (stop - offset + !final) * sizeof(*map);
        BF *data = nullptr;
        if (auto *err = nc_vision::capacity(bytes + lookup))
            return err;
        if (auto *err = nc_vision::check(cudaMalloc(&data, bytes + lookup)))
            return err;
        storage.reset(data);
        for (size_t i = 0; i < patches; ++i) {
            size_t p = positions[i];
            if (p < offset || p > stop || p >= n || ids[p] != 10 ||
                (i && p <= positions[i - 1]))
                return "invalid image row";
            map[p - offset] = data + i * D;
        }
        images = reinterpret_cast<const BF **>(data + patches * D);
        if (auto *err = nc_vision::check(cudaMemcpy(data, visual, bytes, cudaMemcpyHostToDevice)))
            return err;
        if (auto *err = nc_vision::check(cudaMemcpy(images, map, lookup, cudaMemcpyHostToDevice)))
            return err;
    }
    if (resume) {
        if ((!seq.ready && seq.cloned != start) || !seq.has_checkpoint(offset) ||
            std::memcmp(seq.ids.get(), ids, offset * sizeof(*ids)))
            return "unavailable prefix checkpoint";
    } else if (start && (seq.ready || seq.pos != start || start == end ||
                         seq.prompt_length != int(n) ||
                         std::memcmp(seq.ids.get(), ids, n * sizeof(*ids)))) {
        return "invalid prefix continuation";
    }
    if (!start || resume) {
        for (size_t i = 0; i < n; ++i)
            if (ids[i] >= VOCAB)
                return "invalid token";
#ifndef NANO_PAGED_CONTEXT
        if (auto *err = reserve(seq, int(n), start))
            return err;
#endif
        seq.ready = false;
        seq.cloned = 0;
        seq.pos = -1;
    }
#ifdef NANO_PAGED_CONTEXT
    // Validate the request and retire old checkpoints before reserve can
    // shrink their mappings. A failed trim must leave no shareable prefix.
    if (auto *err = reserve(seq, end, start))
        return err;
#endif
    if (!start || resume) {
        if (auto *err = begin_prefix(e, seq, ids, int(n), int(minimum), start, resume,
                                     start == end, scores))
            return err;
    }
    if (int(n) > seq.capacity)
        return "prefix exceeds reservation";
    if (auto *err = bind_prefix(e, seq, start, final, {seed, temperature, int(n) - 1, top_k, top_p}))
        return err;
    auto *s = seq.ws;
    if (start == end) {
        // A non-final aligned checkpoint has a hidden state but no prediction.
        // Always reselect with the current EOS policy, temperature and seed.
        if (start != seq.exact) {
            matvec<true><<<VOCAB / 8, 256>>>(e->weight(e->top[3]), s->last, s->logits, VOCAB, D);
            if (auto *err = snapshot(seq, end, false, true))
                return err;
        }
        argmax<false><<<256, 256>>>(s);
        argmax<true><<<1, 256>>>(s);
        TRY(sample<1>(s, e->scratch, seq.filter));
    } else {
        auto *block = s->list.prefix + start;
        if (resume) {
            // Rebuild the boundary pair using the new suffix's first embedding.
            // Unlike prefill_rows, this pairs s->last with row 0, not row 1.
            e->position = start - 1;
            auto status = e->draft_cache<1>(&e->prompt->rows, block, s->last, 1, nullptr, false,
                                             nullptr, images);
            if (status != CUBLAS_STATUS_SUCCESS)
                return cublasGetStatusString(status);
            e->position = start;
        }
        bool save = seq.bank(end) >= 0;
        Midpoints<Snapshot> mid{};
        for (int at = start + WINDOW; at < end; at += WINDOW) {
            int bank = seq.bank(at);
            if (bank >= 0)
                mid[(at - start) / WINDOW - 1] = seq.saved + bank;
        }
        if (auto *err = prefill_rows(e, block, end - start, final, true, scores, save, mid, images,
                                     cold_pair))
            return err;
        if (save) {
            if (auto *err = snapshot(seq, end, false, final))
                return err;
        }
    }
    if (!final) {
        int invalid;
        TRY(cudaMemcpy(&invalid, s->errors.target, sizeof(int), cudaMemcpyDeviceToHost));
        if (invalid)
            return "invalid expert routing scores";
        seq.pos = end;
        return nullptr;
    }
    shortlist<<<BUCKETS, 256>>>(s->logits, &s->list, nullptr);
    if (auto *err = prediction(e, out))
        return err;
    seq.pos = seq.exact = end;
    seq.ready = true;
    return nullptr;
}

// A single dense window with independent cold prefixes. No session becomes
// reusable until all target, draft, snapshot and prediction calls succeed.
extern "C" const char *nc_group_prefill(Engine *e, size_t count, const size_t *slots,
                                       const uint32_t *ids, const size_t *lengths,
                                       const size_t *minimum, int *out) {
    if (CONTEXT != 270336 || e->pending || count < 2 || count > e->session_limit)
        return "invalid prefill group";
    bool used[SLOTS]{};
    size_t rows = 0;
    for (size_t i = 0; i < count; ++i) {
        if (slots[i] >= e->session_limit || used[slots[i]] || !lengths[i] ||
            lengths[i] > WINDOW - rows || minimum[i] > CONTEXT - lengths[i])
            return "invalid short prefix";
        used[slots[i]] = true;
        rows += lengths[i];
    }
    for (size_t i = 0; i < rows; ++i)
        if (ids[i] >= VOCAB)
            return "invalid token";

    ShortBatch group{};
    int first = 0;
    for (size_t i = 0; i < count; ++i) {
        auto &seq = e->sessions[slots[i]];
        int n = int(lengths[i]);
        if (auto *err = reserve(seq, n, 0))
            return err;
        seq.ready = false;
        seq.cloned = 0;
        seq.pos = -1;
        if (auto *err = begin_prefix(e, seq, ids + first, n, int(minimum[i]), 0, false, false,
                                     nullptr))
            return err;
        if (auto *err = bind_prefix(e, seq, 0, true, {0, 0, n - 1}))
            return err;
        group.push(seq.lane(), n);
        first += n;
    }
    auto *p = e->prompt;
    TRY(cudaMemcpy(p->ids, ids, rows * sizeof(*ids), cudaMemcpyHostToDevice));
    auto status = e->forward(&p->rows, int(rows), p->ids, false, false, {}, nullptr, false, &group);
    if (status != CUBLAS_STATUS_SUCCESS)
        return cublasGetStatusString(status);
    // The target router accumulates a single error flag in the bound workspace.
    int invalid;
    TRY(cudaMemcpy(&invalid, e->s->errors.target, sizeof(int), cudaMemcpyDeviceToHost));
    if (invalid)
        return "invalid expert routing scores";
    first = 0;
    for (size_t i = 0; i < count; ++i) {
        auto &seq = e->sessions[slots[i]];
        int n = int(lengths[i]);
        e->bind(seq);
        e->position = 0;
        auto *streams = p->rows.streams + first * 3 * D;
        e->head<1>(streams + (n - 1) * 3 * D, false);
        // The shifted draft input has n-1 rows, never the first ID of a neighbour.
        if (n > 1) {
            norm<D><<<n - 1, 256>>>(streams, e->weight(e->top[1]), e->weight(e->top[2]),
                                      p->rows.extra);
            status = e->draft_cache<1>(&p->rows, seq.ws->list.prefix + 1, p->rows.extra,
                                       n - 1, nullptr);
            if (status != CUBLAS_STATUS_SUCCESS)
                return cublasGetStatusString(status);
        }
        if (auto *err = snapshot(seq, n, false, true))
            return err;
        shortlist<<<BUCKETS, 256>>>(seq.ws->logits, &seq.ws->list, nullptr);
        if (auto *err = prediction(e, out + i))
            return err;
        first += n;
    }
    for (size_t i = 0; i < count; ++i) {
        auto &seq = e->sessions[slots[i]];
        seq.pos = seq.exact = int(lengths[i]);
        seq.ready = true;
    }
    return nullptr;
}

struct Staged {
    uint32_t proposal;
    int first, second, sparse;
};
static_assert(sizeof(Staged) == 16);

static const char *rollback_second(Session &seq) {
    auto *ws = seq.ws;
    TRY(cudaMemcpyAsync(ws->recurrent_state, ws->recurrent_state + GDP_BANK,
                        GDP_BANK * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    TRY(cudaMemcpyAsync(ws->history, ws->history + TAP_BANK, TAP_BANK * sizeof(float),
                        cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    return nullptr;
}

extern "C" const char *nc_commit_pairs(Engine *e, size_t n, const size_t *slots, const int *counts) {
    if (!n || n > SLOTS / 2 || n != e->pending)
        return "no staged verifier batch";
    for (size_t i = 0; i < n; ++i)
        if (slots[i] != e->pending_slots[i] || (counts[i] != 1 && counts[i] != 2))
            return "invalid staged verifier result";
    e->pending = 0;
    auto *s = e->s;
    TRY(cudaMemcpy(s->result.lengths, counts, n * sizeof(int), cudaMemcpyHostToDevice));
    commit_pairs<true><<<1, n>>>(s);
    update_lanes<true><<<dim3(BUCKETS, n), 256>>>(s);
    TRY(cudaGetLastError());
    for (size_t i = 0; i < n; ++i) {
        auto &seq = e->sessions[slots[i]];
        if (counts[i] == 1)
            if (auto *err = rollback_second(seq))
                return err;
    }
    // Rust can publish a terminal chunk as soon as we return. Surface late
    // kernel and copy errors before publishing any committed position.
    TRY(cudaStreamSynchronize(cudaStreamPerThread));
    for (size_t i = 0; i < n; ++i)
        e->sessions[slots[i]].pos += counts[i];
    return nullptr;
}

extern "C" const char *nc_decode(Engine *e, size_t n, const size_t *slots, const uint32_t *tokens,
                                 const size_t *remaining, uint32_t *out, int *count, int *proposed,
                                 Staged *staged, const SparseDraft *drafts, bool wide = false) {
    if (!n || n > e->session_limit || e->pending)
        return "invalid batch size";
    if (wide && (DECODE_ROWS == SLOTS || n != SLOTS || staged || drafts ||
                 *std::min_element(remaining, remaining + n) < 2))
        return "invalid wide verifier batch";
    Workspace::Step step{};
    bool used[SLOTS]{};
    int end = 0;
    Filter filter = Filter::Off;
    bool paired = wide || ((n > 1 || staged) && n <= size_t(e->pair_limit) &&
                           *std::min_element(remaining, remaining + n) >= 2);
    if (staged && !paired)
        return "invalid staged verifier batch";
    if (drafts && !staged)
        return "sparse proposals require staged pairs";
    if (drafts)
        for (size_t i = 0; i < n; ++i)
            if (!valid_draft(drafts[i]))
                return "invalid sparse proposal";
    *proposed = paired ? int(n) : 0;
    for (size_t i = 0; i < n; ++i) {
        size_t id = slots[i];
        if (id >= e->session_limit || used[id] || tokens[i] >= VOCAB || !remaining[i])
            return "invalid decode slot or token";
        used[id] = true;
        auto &seq = e->sessions[id];
        if (!seq.ready || seq.pos < 1 || remaining[i] > size_t(CONTEXT - seq.pos))
            return "invalid decode position";
        if (wide && (seq.pos > WINDOW - 2 || !seq.greedy || seq.filter != Filter::Off))
            return "wide verifier requires dense greedy decoding";
        int width = paired ? 2 : n == 1 ? int(std::min<size_t>(VERIFY, remaining[i])) : 1;
        if (auto *err = reserve(seq, seq.pos + width, seq.pos))
            return err;
        end = std::max(end, seq.pos + width);
        filter = std::max(filter, seq.filter);
        int row = paired ? i * 2 : i;
        step.lanes[row] = seq.lane();
        step.ids[row] = tokens[i];
        if (paired) {
            step.lanes[row + 1] = seq.lane();
            step.lanes[row + 1].position++;
        }
    }
    // Include all provisional rows, even if a draft will later be rejected.
    // Slot zero can supply scratch without being one of the active lanes.
    int limit = dsa::decode_limit(end);
    e->mode = Mtp;
    std::fill_n(count, n, 1);
    if (n == 1 && !staged) {
        auto &seq = e->sessions[slots[0]];
        e->bind(seq, limit);
        if (std::find(e->graph + 1, e->graph + GRAPHS, nullptr) != e->graph + GRAPHS)
            if (auto *err = solo_graphs(e, 1))
                return err;
        int width = int(std::min<size_t>(VERIFY, remaining[0]));
        if (width == 1) {
            int next;
            TRY(cudaMemset(&e->s->errors, 0, sizeof(e->s->errors)));
            if (auto *err = nc_step(e, tokens[0], &next))
                return err;
            out[0] = next;
        } else {
            if (auto *err = nc_verify(e, tokens[0], width, out, count, proposed))
                return err;
        }
        seq.pos = e->position;
        return nullptr;
    }
    // Reuse the one-token draft graph of each participating session. The
    // primary workspace may itself be among these slots: keep its proposal
    // outside the step structure, overwritten below with interleaved rows.
    if (paired && !wide) {
        for (size_t i = 0; i < n; ++i) {
            auto &seq = e->sessions[slots[i]];
            e->bind(seq, limit);
            bool sparse = drafts && drafts[i].count;
            int graph = sparse ? SPARSE_DRAFT_GRAPH : DRAFT_GRAPH;
            if (!e->graph[graph])
                if (auto *err = solo_graphs(e, graph))
                    return err;
            if (sparse)
                TRY(cudaMemcpy(&seq.ws->sparse, drafts + i, sizeof(SparseDraft),
                               cudaMemcpyHostToDevice));
            Workspace::Step first{{tokens[i]}, seq.pos, {seq.pos - 1}};
            TRY(cudaMemcpy(&seq.ws->step, &first, offsetof(Workspace::Step, lanes),
                           cudaMemcpyHostToDevice));
            TRY(cudaMemsetAsync(&seq.ws->errors, 0, sizeof(seq.ws->errors), cudaStreamPerThread));
            TRY(cudaGraphLaunch(e->graph[graph], cudaStreamPerThread));
            if (staged)
                staged[i].sparse = graph == SPARSE_DRAFT_GRAPH;
        }
    }
    // The primary workspace supplies scratch buffers, never the positions,
    // state, history, causal cache or EOS policy for other rows.
    e->bind(e->sessions[0], limit);
    // Slot zero provides scratch, but it may not participate in this batch.
    e->filter = filter;
    int key = wide ? WIDE_PAIRS : (staged ? DEFERRED : paired ? SLOTS : 0) + int(n);
    if (auto *err = batch_graph(e, key))
        return err;
    auto *s = e->s;
    TRY(cudaMemcpy(&s->step, &step, sizeof(step), cudaMemcpyHostToDevice));
    TRY(cudaMemsetAsync(&s->errors, 0, sizeof(s->errors), cudaStreamPerThread));
    TRY(cudaGraphLaunch(e->multi[e->graph_set()][key], cudaStreamPerThread));
    Workspace::Result result;
    TRY(cudaMemcpy(&result, &s->result, sizeof(result), cudaMemcpyDeviceToHost));
    if (staged) {
        for (size_t i = 0; i < n; ++i) {
            staged[i].proposal = result.proposals[i];
            staged[i].first = result.token[2 * i];
            staged[i].second = result.token[2 * i + 1];
            e->pending_slots[i] = slots[i];
        }
        e->pending = n;
        return nullptr;
    }
    int cursor = 0;
    for (size_t i = 0; i < n; ++i) {
        auto &seq = e->sessions[slots[i]];
        if (paired) {
            count[i] = result.lengths[i];
            if (count[i] != 1 && count[i] != 2)
                return "invalid accepted pair";
            if (count[i] == 1)
                if (auto *err = rollback_second(seq))
                    return err;
        }
        for (int j = 0; j < count[i]; j++) {
            int id = result.token[(paired ? i * 2 : i) + j];
            if (id < 0 || id >= VOCAB)
                return "invalid routing scores or logits in batch";
            out[cursor++] = id;
        }
    }
    // Include all rejected-row copies in the measured call. Publish positions
    // only after the entire pair batch has committed successfully.
    if (paired && std::find(count, count + n, 1) != count + n)
        TRY(cudaStreamSynchronize(cudaStreamPerThread));
    for (size_t i = 0; i < n; ++i)
        e->sessions[slots[i]].pos += count[i];
    return nullptr;
}
// Offline Rust/CUDA integration test: exercise row selection without loading
// a second model. Row zero is intentionally different from row one.
extern "C" const char *nc_sampler_fixture(Engine **handle, uint32_t token) {
    if (token >= VOCAB)
        return "invalid fixture token";
    if (!*handle) {
        auto *e = *handle = new (std::nothrow) Engine();
        if (!e)
            return "cannot allocate fixture";
        TRY(cudaMalloc(&e->scratch, SCRATCH_BYTES));
        TRY(cudaMalloc(&e->sessions[0].ws, sizeof(Workspace)));
        e->s = e->sessions[0].ws;
        TRY(cudaMemset(e->s->logits, 0, sizeof(e->s->logits)));
    }
    auto *e = *handle;
    if (e->base || !e->s)
        return "expected empty sampler fixture";
    auto *row = e->s->logits + VOCAB;
    TRY(cudaMemset(row, 0, VOCAB * sizeof(float)));
    float high = 50;
    TRY(cudaMemcpy(row + token, &high, sizeof(high), cudaMemcpyHostToDevice));
    return nullptr;
}

// The bound workspace retains target logits throughout selection. A staged
// batch interleaves two target rows per slot; otherwise use one per slot.
extern "C" const char *nc_select(Engine *e, size_t row, advanced::Options options,
                                 const uint32_t *mask, const float *bias, const uint32_t *history,
                                 advanced::Result *out, bool partial, uint64_t *upload_ns) {
    static_assert(sizeof(advanced::Options) == 64 && sizeof(advanced::Result) == 172);
    if (row >= SLOTS || !e->s || !out)
        return "invalid sampling row";
    return advanced::select(e->scratch, SCRATCH_BYTES, e->s->logits + row * VOCAB, options,
                            mask, bias, history, out, partial, upload_ns);
}
extern "C" void nc_close(Engine *e) {
    if (!e)
        return;
#ifdef NANO_PAGED_CONTEXT
    cudaStreamSynchronize(cudaStreamPerThread);
#endif
    for (auto &set : e->multi)
        for (auto g : set)
            if (g)
                cudaGraphExecDestroy(g);
    for (auto &seq : e->sessions) {
        release_graphs(seq);
        cudaFree(seq.saved);
#ifndef NANO_PAGED_CONTEXT
        cudaFree(seq.data);
#endif
        cudaFree(seq.ws);
    }
    if (e->handle)
        cublasDestroy(e->handle);
    if (e->lt)
        cublasLtDestroy(e->lt);
    cudaFree(e->low);
    cudaFree(e->scratch);
    cudaFree(e->dsa);
    cudaFree(e->prompt);
    cudaFree(e->quantized);
    cudaFree(e->base);
    delete e;
}
