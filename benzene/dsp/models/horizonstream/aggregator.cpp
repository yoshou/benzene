#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/models/horizonstream/kda.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/segment_attention.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/constexpr_math.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {
namespace {

namespace block_part = protocol::horizonstream::block_part;
namespace block_stat = protocol::block_stat;
namespace frames_stat = protocol::horizonstream::frames_stat;
namespace tail_part = protocol::horizonstream::tail_part;
namespace vt_part = protocol::vision_transformer::block_part;
namespace fp16 = tile::fp16;
namespace vt = vision_transformer;
using protocol::horizonstream::kBlockReferences;
using protocol::horizonstream::kKdaReferences;
using protocol::horizonstream::kPatchInputs;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;

constexpr int kDinov2Blocks = 24;
constexpr int kBlocks = kDinov2Blocks + 2 * kLayers;
constexpr int kDinov2Special = protocol::horizonstream::kDinov2SpecialTokens;
constexpr int kRopeAxes = 3;
constexpr int kMaximumSegments = kMaximumFrames * (1 + kWindow);
constexpr int kMaximumRanges = kMaximumSegments * (kKvCacheFrames + 3);
constexpr int kGatePartTokens = 128;
constexpr int kVectors = kHidden / 32;
constexpr int kInputItemRows = 8;
constexpr int kKeepItemRows = 16;

struct LanePair {
    int8_t axis;
    int8_t index;
};
constexpr LanePair kLanePairs[2][16] = {{{0, 0},
                                         {0, 1},
                                         {0, 2},
                                         {0, 3},
                                         {0, 4},
                                         {0, 5},
                                         {0, 6},
                                         {0, 7},
                                         {0, 8},
                                         {0, 9},
                                         {1, 0},
                                         {1, 1},
                                         {1, 2},
                                         {1, 3},
                                         {1, 4},
                                         {1, 5}},
                                        {{1, 6},
                                         {1, 7},
                                         {1, 8},
                                         {1, 9},
                                         {2, 0},
                                         {2, 1},
                                         {2, 2},
                                         {2, 3},
                                         {2, 4},
                                         {2, 5},
                                         {2, 6},
                                         {2, 7},
                                         {2, 8},
                                         {2, 9},
                                         {2, 10},
                                         {-1, 0}}};
constexpr int kRotated[kRopeAxes] = {20, 20, 22};

constexpr int kRopePositions = 128;
static_assert(2 * protocol::horizonstream::kTemporalPeriod <= kRopePositions);
using RopeTable = std::array<float, kRopePositions * 128>;

consteval RopeTable rope_table(int axis) {
    RopeTable table{};
    for (int half = 0; half < 2; half++) {
        for (int pair = 0; pair < 16; pair++) {
            const LanePair lanes = kLanePairs[half][pair];
            const float frequency =
                lanes.axis == axis
                    ? 1.0f / static_cast<float>(scalar::pow(
                                 100.0, static_cast<float>(2 * lanes.index) / static_cast<float>(kRotated[axis])))
                    : 0.0f;
            for (int p = 0; p < kRopePositions; p++) {
                float * cosines = table.data() + static_cast<size_t>(p) * 128 + 64 * half;
                float * sines = cosines + 32;
                float c = 1.0f;
                float s = 0.0f;
                if (lanes.axis == axis) {
                    const scalar::SineCosine rotation = scalar::sine_cosine(static_cast<float>(p) * frequency);
                    c = static_cast<float>(rotation.cosine);
                    s = static_cast<float>(rotation.sine);
                }
                cosines[pair] = c;
                cosines[pair + 16] = c;
                sines[pair] = -s;
                sines[pair + 16] = s;
            }
        }
    }
    return table;
}

alignas(128) constexpr RopeTable kRopeTables[kRopeAxes] = {rope_table(0), rope_table(1), rope_table(2)};

constexpr int kept_output(int pair) {
    for (int k = 0; k < kKeptOutputs; k++) {
        if (kKeptLayers[k] == pair) return k;
    }
    return -1;
}

int rope_positions(const State & state) {
    int positions = 2 * protocol::horizonstream::kTemporalPeriod;
    if (state.patch_rows + 2 > positions) positions = state.patch_rows + 2;
    if (state.patch_columns + 2 > positions) positions = state.patch_columns + 2;
    return positions;
}

constexpr vt::Geometry chunk_geometry(int frames, int frame_tokens, int patch_rows, int patch_columns) {
    return vt::frame_geometry(frames, frame_tokens, patch_rows, patch_columns,
                              frame_tokens - patch_rows * patch_columns);
}

constexpr vt::Geometry dinov2_geometry(const vt::Geometry & g) {
    return vt::frame_geometry(g.frames, kDinov2Special + g.patch_rows * g.patch_columns, g.patch_rows, g.patch_columns,
                              kDinov2Special);
}

struct StreamValues {
    int frames_seen;
    int window;
    int patch_tokens;
    int patch_tiles;
    bool first_chunk;
};

struct FramesValues : vt::Geometry, StreamValues {
    int chunk_frame;
    int rope_start;
    const LayerWeights * blocks;
    const LayerWeights * kda;
    LayerWeights tail;
    const _Float16 * patches;
    const float * positions;
    const float * special_tokens;
    uint8_t * const * cache_keys;
    uint8_t * const * cache_values;
    _Float16 * const * kept_rows;
    float * pose;
    float * readout_sum;
    float * kda_states;
    float * kda_inputs;
    _Float16 * host_kept;
    runtime::StageTimer * timer;
    runtime::StageTimer * block_timer;
    runtime::StageTimer * dinov2_timer;
    int32_t * statistics;
    int32_t * dinov2_statistics;
};

template <class... Edges>
using Frames = schedule::Placed<FramesValues, Edges...>;

struct FramesLayout {
    static constexpr FramesValues planned() {
        constexpr int kPatchRows = 27;
        constexpr int kPatchColumns = 37;
        constexpr int kPatchTokens = 1 + kPatchRows * kPatchColumns;
        FramesValues a{};
        static_cast<vt::Geometry &>(a) =
            chunk_geometry(1, kPatchTokens + kWindow * kPoseTokens, kPatchRows, kPatchColumns);
        static_cast<StreamValues &>(a) = {kWindow, kWindow, kPatchTokens, (kPatchTokens + 31) / 32, false};
        return a;
    }
};

struct AggregatorTokens : schedule::Tensor<float> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kHidden * sizeof(float);
    }
};

struct LayoutTokens : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.frame_layout_rows) * sizeof(int);
    }
};

struct TokenRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) { return static_cast<size_t>(g.tokens) * sizeof(int); }
};

struct RopePositions : schedule::Tensor<int16_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.frame_layout_rows) * kRopeAxes * sizeof(int16_t);
    }
};

struct PoseRows {
    using Element = float;
    static float * address(const FramesValues & a) { return a.pose; }
};

struct LayoutTables {
    static runtime::Status run(const Frames<Writes<LayoutTokens>, Writes<TokenRows>, Writes<RopePositions>> & a) {
        int * layout_tokens = a.write<LayoutTokens>();
        int * token_rows = a.write<TokenRows>();
        int16_t * rope_positions = a.write<RopePositions>();
        const int pose_row = a.patch_tiles * 32;
        for (int f = 0; f < a.frames; f++) {
            const int t = a.rope_start + a.chunk_frame + f + 1;
            for (int row = 0; row < a.padded_frame_tokens; row++) {
                const int layout_row = f * a.padded_frame_tokens + row;
                int token = -1;
                if (row < a.patch_tokens) {
                    token = f * a.tokens_per_frame + row;
                } else if (row >= pose_row) {
                    token = f * a.tokens_per_frame + a.patch_tokens + row - pose_row;
                }
                layout_tokens[layout_row] = token;
                if (token >= 0) token_rows[token] = layout_row;
                int16_t * position = rope_positions + static_cast<size_t>(layout_row) * kRopeAxes;
                const int patch = row - 1;
                const bool rotated = row >= 1 && row < a.patch_tokens;
                position[0] = static_cast<int16_t>(rotated ? t : 0);
                position[1] = static_cast<int16_t>(rotated ? patch / a.patch_columns + 1 : 0);
                position[2] = static_cast<int16_t>(rotated ? patch % a.patch_columns + 1 : 0);
            }
        }
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const FramesValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct Dinov2Values : vt::Geometry {
    const LayerWeights * blocks;
    LayerWeights tail;
    const _Float16 * patches;
    const float * positions;
    const float * special_tokens;
    runtime::StageTimer * timer;
    int32_t * statistics;
};

struct Dinov2Of {
    static Dinov2Values of(const FramesValues & a) {
        return {dinov2_geometry(a), a.blocks,         a.tail,         a.patches,
                a.positions,        a.special_tokens, a.dinov2_timer, a.dinov2_statistics};
    }
};

struct Dinov2Embedding {
    static vt::EmbeddingValues of(const Dinov2Values & a) {
        return {a, a.patches, a.positions, a.special_tokens, a.tail.part<uint8_t>(tail_part::kPatchEmbedding)};
    }
};

struct Dinov2Blocks {
    static constexpr int count(const vt::Geometry &) { return kDinov2Blocks; }
};

struct Dinov2Block {
    static vt::BlockValues of(const Dinov2Values & a, int block) { return {a, a.blocks[block], a.timer, a.statistics}; }
};

struct Dinov2PatchNorm {
    static vt::PatchNormValues of(const Dinov2Values & a) {
        return {a, a.tail.part<float>(tail_part::kDinov2NormGamma), a.tail.part<float>(tail_part::kDinov2NormBeta)};
    }
};

struct Dinov2Rows {
    static constexpr int layout_rows(const vt::Geometry & g) { return dinov2_geometry(g).frame_layout_rows; }
};

struct Dinov2Form {
    static constexpr int kWidth = kHidden;
    static constexpr float kEpsilon = 1e-6f;
    using Qkv = vt::PlainQkv<kWidth, vt::FrameRows, kEpsilon>;
    using Attention = vt::AttentionEntries<vt::FrameAttention<kWidth>, Dinov2Rows, kWidth>;
    using Projection = vt::FrameProjection<kWidth>;
};

using Dinov2Entries =
    schedule::With<Dinov2Of, schedule::Serial<vt::FrameRowTables>,
                   schedule::With<Dinov2Embedding, vt::EmbeddingEntries<kPatchInputs>>,
                   schedule::Repeat<Dinov2Blocks, schedule::With<Dinov2Block, vt::BlockEntries<Dinov2Form>>>,
                   schedule::With<Dinov2PatchNorm, vt::PatchNormEntries>>;

struct InputArguments {
    const float * dinov2;
    float * x;
    const float * readout;
    const float * pose_tokens;
    int tokens;
    int frame_tokens;
    int patch_tokens;
    int dinov2_tokens;
    int window;
    bool first_chunk;
};

struct InputLayout {
    static const float * dinov2(const InputArguments & a) { return a.dinov2; }
    static float * x(const InputArguments & a) { return a.x; }
    static const float * readout(const InputArguments & a) { return a.readout; }
    static const float * pose_tokens(const InputArguments & a) { return a.pose_tokens; }
    static int tokens(const InputArguments & a) { return a.tokens; }
    static int frame_tokens(const InputArguments & a) { return a.frame_tokens; }
    static int patch_tokens(const InputArguments & a) { return a.patch_tokens; }
    static int dinov2_tokens(const InputArguments & a) { return a.dinov2_tokens; }
    static int window(const InputArguments & a) { return a.window; }
    static bool first_chunk(const InputArguments & a) { return a.first_chunk; }
};

template <class L, class A>
concept InputRowsLayout = requires(const A & a) {
    { L::dinov2(a) } -> std::convertible_to<const float *>;
    { L::x(a) } -> std::convertible_to<float *>;
    { L::readout(a) } -> std::convertible_to<const float *>;
    { L::pose_tokens(a) } -> std::convertible_to<const float *>;
    { L::tokens(a) } -> std::convertible_to<int>;
    { L::frame_tokens(a) } -> std::convertible_to<int>;
    { L::patch_tokens(a) } -> std::convertible_to<int>;
    { L::dinov2_tokens(a) } -> std::convertible_to<int>;
    { L::window(a) } -> std::convertible_to<int>;
    { L::first_chunk(a) } -> std::convertible_to<bool>;
};

template <class A, InputRowsLayout<A> L>
struct InputRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int first = unit.index * kInputItemRows;
        const int end = first + kInputItemRows < L::tokens(a) ? first + kInputItemRows : L::tokens(a);
        for (int token = first; token < end; token++) {
            const int f = token / L::frame_tokens(a);
            const int index = token % L::frame_tokens(a);
            const float * source = nullptr;
            if (index == 0) {
                source = L::readout(a);
            } else if (index < L::patch_tokens(a)) {
                source =
                    L::dinov2(a) + static_cast<size_t>(f * L::dinov2_tokens(a) + kDinov2Special + index - 1) * kHidden;
            } else {
                const int pose = index - L::patch_tokens(a);
                const int slot = pose / kPoseTokens;
                const bool own = L::first_chunk(a) ? slot == f : slot == L::window(a) - 1;
                source =
                    L::pose_tokens(a) + static_cast<size_t>((own ? 0 : kPoseTokens) + pose % kPoseTokens) * kHidden;
            }
            const auto * in = vector::vectors(source);
            auto * out = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
            for (int k = 0; k < kVectors; k++) out[k] = in[k];
        }
    }
};

struct InputUnits {
    static int units(const InputArguments & a) { return (a.tokens + kInputItemRows - 1) / kInputItemRows; }
};

using InputSchedule =
    schedule::Pipeline<InputArguments,
                       schedule::Chain<schedule::Stage<InputRows<InputArguments, InputLayout>, schedule::OnWorkers<0>>>,
                       InputUnits>;

struct InputOf {
    static InputArguments of(const Frames<Reads<vt::Tokens<kHidden>>, Writes<AggregatorTokens>> & a) {
        return {a.read<vt::Tokens<kHidden>>(),
                a.write<AggregatorTokens>(),
                a.tail.part<float>(tail_part::kReadoutToken),
                a.tail.part<float>(tail_part::kPoseTokens),
                a.tokens,
                a.tokens_per_frame,
                a.patch_tokens,
                kDinov2Special + a.patch_rows * a.patch_columns,
                a.window,
                a.first_chunk};
    }
};

struct PairValues : FramesValues {
    int pair;
    int kept;
};

struct Pairs {
    static constexpr int count(const FramesValues &) { return kLayers; }
};

struct PairOf {
    static PairValues of(const FramesValues & a, int pair) { return {a, pair, kept_output(pair)}; }
};

struct LayerValues : vt::BlockValues, StreamValues {
    uint8_t * cache_keys;
    uint8_t * cache_values;
    int kept;
    _Float16 * kept_rows;
    float * readout_sum;
};

template <class... Edges>
using Layer = schedule::Placed<LayerValues, Edges...>;

template <int kHalf>
struct LayerOf {
    static LayerValues of(const PairValues & a) {
        const int cache_layer = kHalf * kLayers + a.pair;
        return {{a, a.blocks[kDinov2Blocks + 2 * a.pair + kHalf], a.block_timer, a.statistics},
                a,
                a.cache_keys[cache_layer],
                a.cache_values[cache_layer],
                a.kept,
                a.kept_rows[a.kept >= 0 ? a.kept : 0],
                a.readout_sum};
    }
};

struct SegmentValues : StreamValues {
    int frames;
    int frame_tokens;
    int frame_rows;
};

template <class V>
constexpr SegmentValues segment_values(const V & v) {
    return {static_cast<const StreamValues &>(v), v.frames, v.tokens_per_frame, v.padded_frame_tokens};
}

constexpr int cache_row(const SegmentValues & v, int n) {
    return n % kKvCacheFrames * v.patch_tiles * 32;
}

template <class Sink>
constexpr void frame_segments(const SegmentValues & v, Sink & sink) {
    const int pose_row = v.patch_tiles * 32;
    for (int f = 0; f < v.frames; f++) {
        const int frame_row = f * v.frame_rows;
        const int frame_token = f * v.frame_tokens;
        sink.segment(frame_row, v.patch_tokens, frame_token, v.patch_tokens);
        sink.range(0, frame_row, v.patch_tokens);
        for (int slot = 0; slot < v.window; slot++) {
            const int row = frame_row + pose_row + slot * kPoseTokens;
            sink.segment(row, kPoseTokens, frame_token + v.patch_tokens + slot * kPoseTokens, kPoseTokens);
            if (v.first_chunk) {
                sink.range(0, slot * v.frame_rows, v.patch_tokens);
            } else if (slot == v.window - 1) {
                sink.range(0, frame_row, v.patch_tokens);
            } else {
                sink.range(1, cache_row(v, v.frames_seen + f + slot + 1 - v.window), v.patch_tokens);
            }
            sink.range(0, row, kPoseTokens);
        }
    }
}

template <class Sink>
constexpr void global_segments(const SegmentValues & v, Sink & sink) {
    const int pose_row = v.patch_tiles * 32;
    if (!v.first_chunk) {
        sink.segment(0, v.frame_rows, 0, v.frame_tokens);
        for (int back = kKvCacheFrames; back >= 1; back--) {
            sink.range(1, cache_row(v, v.frames_seen - back), v.patch_tokens);
        }
        sink.range(0, 0, v.patch_tokens);
        sink.range(0, pose_row, v.window * kPoseTokens);
        return;
    }
    for (int f = 0; f < v.frames; f++) {
        sink.segment(f * v.frame_rows, pose_row + (f + 1) * kPoseTokens, 0, v.frames * v.frame_tokens);
        for (int j = 0; j <= f; j++) sink.range(0, j * v.frame_rows, v.patch_tokens);
        sink.range(0, f * v.frame_rows + pose_row, (f + 1) * kPoseTokens);
    }
}

template <bool kGlobal, class Sink>
constexpr void layer_segments(const SegmentValues & v, Sink & sink) {
    if constexpr (kGlobal) {
        global_segments(v, sink);
    } else {
        frame_segments(v, sink);
    }
}

template <class Sink>
struct AttentionSink {
    Sink & sink;
    constexpr void segment(int first, int rows, int, int) { sink.segment(first, rows); }
    constexpr void range(int source, int first, int keys) { sink.range(source, first, keys); }
};

struct GateSegment {
    int first;
    int count;
    int part_first;
    int part_end;
};

struct GateSegments : schedule::Tensor<GateSegment, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kMaximumSegments;
};

struct GateSums : schedule::Tensor<float> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return (static_cast<size_t>(g.tokens) / kGatePartTokens + kMaximumSegments) * kHidden * sizeof(float);
    }
};

struct GateScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumSegments) * kHeads;
};

template <bool kGlobal>
struct Segments {
    using Values = SegmentValues;
    using Block = LayerValues;
    using Weights = segment_attention::ScaledBy<GateScales>;
    static constexpr int kMaximumSegments = horizonstream::kMaximumSegments;
    static constexpr int kMaximumRanges = horizonstream::kMaximumRanges;

    template <class Sink>
    static constexpr void segments(const SegmentValues & v, Sink & sink) {
        AttentionSink<Sink> attention{sink};
        layer_segments<kGlobal>(v, attention);
    }
    static constexpr int layout_rows(const SegmentValues & v) { return v.frames * v.frame_rows; }
    static constexpr int cache_capacity(const SegmentValues & v) { return kKvCacheFrames * v.patch_tiles; }
    template <class V>
    static constexpr SegmentValues values(const V & v) {
        return segment_values(v);
    }
    static const uint8_t * cache_keys(const LayerValues & b) { return b.cache_keys; }
    static const uint8_t * cache_values(const LayerValues & b) { return b.cache_values; }
};

struct GateParts {
    int segments;
    int parts;
};

class GatePartSink {
  public:
    constexpr explicit GatePartSink(bool shared) : shared_(shared) {}
    constexpr void segment(int, int, int, int count) {
        parts_.parts += shared_ && parts_.segments > 0 ? 0 : (count + kGatePartTokens - 1) / kGatePartTokens;
        parts_.segments++;
    }
    constexpr void range(int, int, int) {}
    constexpr GateParts finish() const { return parts_; }

  private:
    bool shared_;
    GateParts parts_{0, 0};
};

class GateTableSink {
  public:
    GateTableSink(GateSegment * segments, bool shared) : segments_(segments), shared_(shared) {}
    void segment(int, int, int first, int count) {
        const int parts = shared_ && count_ > 0 ? 0 : (count + kGatePartTokens - 1) / kGatePartTokens;
        segments_[count_++] = {first, count, part_, part_ + parts};
        part_ += parts;
    }
    void range(int, int, int) {}

  private:
    GateSegment * segments_;
    bool shared_;
    int count_ = 0;
    int part_ = 0;
};

template <bool kGlobal>
constexpr bool shared_gates(const SegmentValues & v) {
    return kGlobal && v.first_chunk;
}

template <bool kGlobal>
constexpr GateParts gate_parts(const SegmentValues & v) {
    GatePartSink sink(shared_gates<kGlobal>(v));
    layer_segments<kGlobal>(v, sink);
    return sink.finish();
}

template <bool kGlobal>
struct GateTables {
    static runtime::Status run(const Layer<Writes<GateSegments>> & a) {
        const SegmentValues v = segment_values(a);
        GateTableSink sink(a.write<GateSegments>(), shared_gates<kGlobal>(v));
        layer_segments<kGlobal>(v, sink);
        return {};
    }
};

struct GateSumArguments {
    const float * x;
    const GateSegment * segments;
    const float * gamma;
    const float * beta;
    float * sums;
    int parts;
};

struct GateSumLayout {
    static const float * x(const GateSumArguments & a) { return a.x; }
    static const GateSegment * segments(const GateSumArguments & a) { return a.segments; }
    static const float * gamma(const GateSumArguments & a) { return a.gamma; }
    static const float * beta(const GateSumArguments & a) { return a.beta; }
    static float * sums(const GateSumArguments & a) { return a.sums; }
};

template <class L, class A>
concept PartSumLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::segments(a) } -> std::convertible_to<const GateSegment *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::sums(a) } -> std::convertible_to<float *>;
};

template <class A, PartSumLayout<A> L>
struct SumGateParts {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    struct NormalizedRow : schedule::Scratch<Vector<float>, kVectors> {};

    static void run(const A & a, schedule::Unit unit, schedule::Local<NormalizedRow> scratch) {
        const GateSegment * segments = L::segments(a);
        const int part = unit.index;
        int segment = 0;
        while (segments[segment].part_end <= part) segment++;
        const GateSegment & s = segments[segment];
        const int first = s.first + (part - s.part_first) * kGatePartTokens;
        const int end_of_segment = s.first + s.count;
        const int end = first + kGatePartTokens < end_of_segment ? first + kGatePartTokens : end_of_segment;
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        Vector<float> * normalized = scratch.data;
        Vector<float> sum[kVectors];
        for (int c = 0; c < kVectors; c++) sum[c] = Vector<float>::zero();
        for (int token = first; token < end; token++) {
            tile::layer_norm_row<kVectors>(vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden), normalized,
                                           gamma, beta, 1e-5f);
            for (int c = 0; c < kVectors; c++) sum[c] = sum[c] + normalized[c];
        }
        auto * out = vector::vectors(L::sums(a) + static_cast<size_t>(part) * kHidden);
        for (int c = 0; c < kVectors; c++) out[c] = sum[c];
    }
};

struct GatePartUnits {
    static int units(const GateSumArguments & a) { return a.parts; }
};

using GateSumSchedule = schedule::Pipeline<
    GateSumArguments,
    schedule::Chain<schedule::Stage<SumGateParts<GateSumArguments, GateSumLayout>, schedule::OnWorkers<0>>>,
    GatePartUnits>;

template <bool kGlobal>
struct GateSumOf {
    static GateSumArguments of(const Layer<Reads<AggregatorTokens>, Reads<GateSegments>, Writes<GateSums>> & a) {
        const LayerValues & values = a;
        return {a.read<AggregatorTokens>(),
                a.read<GateSegments>(),
                values.layer.part<float>(vt_part::kNorm1Gamma),
                values.layer.part<float>(vt_part::kNorm1Beta),
                a.write<GateSums>(),
                gate_parts<kGlobal>(segment_values(values)).parts};
    }
};

struct GateScaleArguments {
    const GateSegment * segments;
    const float * sums;
    const float * weights;
    const float * bias;
    float * scales;
    int count;
    bool shared;
};

struct GateScaleLayout {
    static const GateSegment * segments(const GateScaleArguments & a) { return a.segments; }
    static const float * sums(const GateScaleArguments & a) { return a.sums; }
    static const float * weights(const GateScaleArguments & a) { return a.weights; }
    static const float * bias(const GateScaleArguments & a) { return a.bias; }
    static float * scales(const GateScaleArguments & a) { return a.scales; }
    static int count(const GateScaleArguments & a) { return a.count; }
    static bool shared(const GateScaleArguments & a) { return a.shared; }
};

template <class L, class A>
concept SegmentGateLayout = requires(const A & a) {
    { L::segments(a) } -> std::convertible_to<const GateSegment *>;
    { L::sums(a) } -> std::convertible_to<const float *>;
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::scales(a) } -> std::convertible_to<float *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::shared(a) } -> std::convertible_to<bool>;
};

template <class A, SegmentGateLayout<A> L>
struct FinishGates {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int segment = unit.index;
        const bool shared = L::shared(a);
        if (shared && segment > 0) return;
        const GateSegment & s = L::segments(a)[segment];
        Vector<float> sum[kVectors];
        for (int c = 0; c < kVectors; c++) sum[c] = Vector<float>::zero();
        for (int part = s.part_first; part < s.part_end; part++) {
            const auto * partial = vector::vectors(L::sums(a) + static_cast<size_t>(part) * kHidden);
            for (int c = 0; c < kVectors; c++) sum[c] = sum[c] + partial[c];
        }
        alignas(128) float means[kHidden];
        auto * mean_vectors = vector::vectors(means);
        for (int c = 0; c < kVectors; c++) mean_vectors[c] = sum[c] * (1.0f / s.count);
        for (int h = 0; h < kHeads; h++) {
            const float * row = L::weights(a) + static_cast<size_t>(h) * kHidden;
            float logit = L::bias(a)[h];
            for (int c = 0; c < kHidden; c++) logit += row[c] * means[c];
            const float gate = 1.0f / (1.0f + expf(-logit));
            for (int t = shared ? 0 : segment; t < (shared ? L::count(a) : segment + 1); t++) {
                L::scales(a)[t * kHeads + h] = gate;
            }
        }
    }
};

struct GateSegmentUnits {
    static int units(const GateScaleArguments & a) { return a.count; }
};

using GateScaleSchedule = schedule::Pipeline<
    GateScaleArguments,
    schedule::Chain<schedule::Stage<FinishGates<GateScaleArguments, GateScaleLayout>, schedule::OnWorkers<0>>>,
    GateSegmentUnits>;

template <bool kGlobal>
struct GateScaleOf {
    static GateScaleArguments of(const Layer<Reads<GateSegments>, Reads<GateSums>, Writes<GateScales>> & a) {
        const LayerValues & values = a;
        const SegmentValues v = segment_values(values);
        return {a.read<GateSegments>(),
                a.read<GateSums>(),
                values.layer.part<float>(block_part::kGateWeights),
                values.layer.part<float>(block_part::kGateBias),
                a.write<GateScales>(),
                gate_parts<kGlobal>(v).segments,
                shared_gates<kGlobal>(v)};
    }
};

struct LayerQkv {
    static vt::QkvArguments of(const Layer<Reads<AggregatorTokens>, Reads<LayoutTokens>, Reads<RopePositions>,
                                           Writes<vt::RowScales>, Writes<vt::QueryTiles<kHidden>>,
                                           Writes<vt::KeyTiles<kHidden>>, Writes<vt::ValueTiles<kHidden>>> & a) {
        const LayerValues & values = a;
        return vt::block_qkv(values, a.read<AggregatorTokens>(), a.read<LayoutTokens>(), values.frame_layout_rows,
                             1e-5f, values.layer.part<float>(vt_part::kQkNorm),
                             vt::Rope{kRopeAxes,
                                      a.read<RopePositions>(),
                                      {kRopeTables[0].data(), kRopeTables[1].data(), kRopeTables[2].data()}},
                             a.write<vt::RowScales>(), a.write<vt::QueryTiles<kHidden>>(),
                             a.write<vt::KeyTiles<kHidden>>(), a.write<vt::ValueTiles<kHidden>>());
    }
};

struct FirstChunk {
    static bool usable(const LayerValues & a) { return a.first_chunk; }
};

struct ValueRowArguments {
    const _Float16 * values;
    const float * gates;
    _Float16 * outputs;
    int layout_rows;
    int frame_rows;
    int pose_row;
    int window;
    int frames;
};

struct ValueRowLayout {
    static const _Float16 * values(const ValueRowArguments & a) { return a.values; }
    static const float * gates(const ValueRowArguments & a) { return a.gates; }
    static _Float16 * outputs(const ValueRowArguments & a) { return a.outputs; }
    static int layout_rows(const ValueRowArguments & a) { return a.layout_rows; }
    static int frame_rows(const ValueRowArguments & a) { return a.frame_rows; }
    static int pose_row(const ValueRowArguments & a) { return a.pose_row; }
    static int window(const ValueRowArguments & a) { return a.window; }
};

template <class L, class A>
concept GatedValuesLayout = requires(const A & a) {
    { L::values(a) } -> std::convertible_to<const _Float16 *>;
    { L::gates(a) } -> std::convertible_to<const float *>;
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
    { L::layout_rows(a) } -> std::convertible_to<int>;
    { L::frame_rows(a) } -> std::convertible_to<int>;
    { L::pose_row(a) } -> std::convertible_to<int>;
    { L::window(a) } -> std::convertible_to<int>;
};

template <class A, GatedValuesLayout<A> L>
struct CopyValueRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int f = unit.index / L::window(a);
        const int slot = unit.index % L::window(a);
        if (slot <= f) return;
        const int stride = L::layout_rows(a) / 32;
        const int first_row = f * L::frame_rows(a) + L::pose_row(a) + slot * kPoseTokens;
        const int tile = first_row / 32;
        for (int h = 0; h < kHeads; h++) {
            const float gate = L::gates(a)[h];
            for (int dt = 0; dt < 2; dt++) {
                const _Float16 * values =
                    L::values(a) + ((static_cast<size_t>(h) * 2 + dt) * stride + tile) * fp16::kHalfwords;
                for (int key = 0; key < kPoseTokens; key++) {
                    _Float16 * out = L::outputs(a) + static_cast<size_t>(first_row + key) * kHidden + h * 64 + dt * 32;
                    for (int d = 0; d < 32; d++) {
                        out[d] =
                            static_cast<_Float16>(static_cast<float>(values[(d / 2) * 64 + key * 2 + d % 2]) * gate);
                    }
                }
            }
        }
    }
};

struct ValueRowUnits {
    static int units(const ValueRowArguments & a) { return a.frames * a.window; }
};

using ValueRowSchedule = schedule::Pipeline<
    ValueRowArguments,
    schedule::Chain<schedule::Stage<CopyValueRows<ValueRowArguments, ValueRowLayout>, schedule::OnWorkers<0>>>,
    ValueRowUnits>;

struct ValueRowsOf {
    static ValueRowArguments of(
        const Layer<Reads<vt::ValueTiles<kHidden>>, Reads<GateScales>, Updates<vt::AttentionRows<kHidden>>> & a) {
        const LayerValues & values = a;
        return {a.read<vt::ValueTiles<kHidden>>(),
                a.read<GateScales>(),
                a.write<vt::AttentionRows<kHidden>>(),
                values.frame_layout_rows,
                values.padded_frame_tokens,
                values.patch_tiles * 32,
                values.window,
                values.frames};
    }
};

struct LayerProjection {
    static vt::ProjectionArguments of(const Layer<Reads<vt::AttentionRows<kHidden>>, Reads<TokenRows>,
                                                  Writes<vt::RowScales>, Updates<AggregatorTokens>> & a) {
        const LayerValues & values = a;
        return vt::block_projection(values, a.read<vt::AttentionRows<kHidden>>(), a.read<TokenRows>(),
                                    a.write<vt::RowScales>(), a.write<AggregatorTokens>());
    }
};

struct CacheOf {
    static segment_attention::CacheArguments of(
        const Layer<Reads<vt::KeyTiles<kHidden>>, Reads<vt::ValueTiles<kHidden>>> & a) {
        const LayerValues & values = a;
        return {a.read<vt::KeyTiles<kHidden>>(),
                a.read<vt::ValueTiles<kHidden>>(),
                values.cache_keys,
                values.cache_values,
                values.frame_layout_rows / 32,
                values.padded_frame_tokens / 32,
                values.patch_tiles,
                kKvCacheFrames,
                values.frames,
                values.frames_seen};
    }
};

struct Keeping {
    static bool usable(const LayerValues & a) { return a.kept >= 0; }
};

struct LastKept {
    static bool usable(const LayerValues & a) { return a.kept == kKeptOutputs - 1; }
};

struct KeepArguments {
    const float * x;
    _Float16 * kept;
    int rows;
    int patch_tokens;
    int frame_tokens;
};

struct KeepLayout {
    static const float * x(const KeepArguments & a) { return a.x; }
    static _Float16 * kept(const KeepArguments & a) { return a.kept; }
    static int rows(const KeepArguments & a) { return a.rows; }
    static int patch_tokens(const KeepArguments & a) { return a.patch_tokens; }
    static int frame_tokens(const KeepArguments & a) { return a.frame_tokens; }
};

template <class L, class A>
concept KeptPatchLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::kept(a) } -> std::convertible_to<_Float16 *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::patch_tokens(a) } -> std::convertible_to<int>;
    { L::frame_tokens(a) } -> std::convertible_to<int>;
};

template <class A, KeptPatchLayout<A> L>
struct KeepPatchRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int first = unit.index * kKeepItemRows;
        const int end = first + kKeepItemRows < L::rows(a) ? first + kKeepItemRows : L::rows(a);
        for (int row = first; row < end; row++) {
            const int f = row / L::patch_tokens(a);
            const int token = row % L::patch_tokens(a);
            const auto * in = vector::vectors(L::x(a) + static_cast<size_t>(f * L::frame_tokens(a) + token) * kHidden);
            auto * out = vector::vectors(L::kept(a) + static_cast<size_t>(row) * kKeptWidth);
            for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(in[2 * k], in[2 * k + 1]);
        }
    }
};

struct KeepUnits {
    static int units(const KeepArguments & a) { return (a.rows + kKeepItemRows - 1) / kKeepItemRows; }
};

using KeepSchedule = schedule::Pipeline<
    KeepArguments, schedule::Chain<schedule::Stage<KeepPatchRows<KeepArguments, KeepLayout>, schedule::OnWorkers<0>>>,
    KeepUnits>;

template <int kHalf>
struct KeepOf {
    static KeepArguments of(const Layer<Reads<AggregatorTokens>> & a) {
        const LayerValues & values = a;
        const int rows = values.frames * values.patch_tokens;
        return {a.read<AggregatorTokens>(), values.kept_rows + kHalf * kHidden, rows, values.patch_tokens,
                values.tokens_per_frame};
    }
};

struct PoseArguments {
    const float * x;
    float * pose;
    int rows;
    int window;
    int patch_tokens;
    int frame_tokens;
};

struct PoseLayout {
    static const float * x(const PoseArguments & a) { return a.x; }
    static float * pose(const PoseArguments & a) { return a.pose; }
    static int window(const PoseArguments & a) { return a.window; }
    static int patch_tokens(const PoseArguments & a) { return a.patch_tokens; }
    static int frame_tokens(const PoseArguments & a) { return a.frame_tokens; }
};

template <class L, class A>
concept KeptPoseLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::pose(a) } -> std::convertible_to<float *>;
    { L::window(a) } -> std::convertible_to<int>;
    { L::patch_tokens(a) } -> std::convertible_to<int>;
    { L::frame_tokens(a) } -> std::convertible_to<int>;
};

template <class A, KeptPoseLayout<A> L>
struct KeepPoseRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int f = unit.index / L::window(a);
        const int slot = unit.index % L::window(a);
        const int token = f * L::frame_tokens(a) + L::patch_tokens(a) + slot * kPoseTokens;
        const auto * in = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
        auto * out = vector::vectors(L::pose(a) + static_cast<size_t>(unit.index) * kKeptWidth);
        for (int k = 0; k < kVectors; k++) out[k] = in[k];
    }
};

struct PoseUnits {
    static int units(const PoseArguments & a) { return a.rows; }
};

using PoseSchedule = schedule::Pipeline<
    PoseArguments, schedule::Chain<schedule::Stage<KeepPoseRows<PoseArguments, PoseLayout>, schedule::OnWorkers<0>>>,
    PoseUnits>;

template <int kHalf>
struct PoseOf {
    static PoseArguments of(const Layer<Reads<AggregatorTokens>, Updates<PoseRows>> & a) {
        const LayerValues & values = a;
        return {a.read<AggregatorTokens>(),    a.write<PoseRows>() + kHalf * kHidden,
                values.frames * values.window, values.window,
                values.patch_tokens,           values.tokens_per_frame};
    }
};

template <int kHalf>
struct ReadoutSum {
    static runtime::Status run(const Layer<Reads<AggregatorTokens>> & a) {
        const LayerValues & values = a;
        float * sum = values.readout_sum + kHalf * kHidden;
        for (int f = 0; f < values.frames; f++) {
            const float * readout =
                a.read<AggregatorTokens>() + static_cast<size_t>(f) * values.tokens_per_frame * kHidden;
            for (int c = 0; c < kHidden; c++) sum[c] += readout[c];
        }
        return {};
    }
};

template <int kHalf>
using KeepEntries = schedule::Sequence<
    schedule::Bound<KeepSchedule, KeepOf<kHalf>>,
    schedule::Either<
        LastKept, schedule::Sequence<schedule::Bound<PoseSchedule, PoseOf<kHalf>>, schedule::Serial<ReadoutSum<kHalf>>>,
        schedule::Sequence<>>,
    schedule::Serial<vt::BlockLap<frames_stat::kKeptOutputsMicroseconds>>>;

template <bool kGlobal>
using SegmentEntries = schedule::Sequence<
    schedule::Serial<GateTables<kGlobal>>, schedule::Bound<GateSumSchedule, GateSumOf<kGlobal>>,
    schedule::Bound<GateScaleSchedule, GateScaleOf<kGlobal>>,
    schedule::Serial<vt::BlockLap<frames_stat::kGateMicroseconds>>,
    schedule::With<segment_attention::PlanOf<Segments<kGlobal>>, segment_attention::Entries<Segments<kGlobal>>>,
    std::conditional_t<
        kGlobal, schedule::Either<FirstChunk, schedule::Bound<ValueRowSchedule, ValueRowsOf>, schedule::Sequence<>>,
        schedule::Sequence<>>,
    schedule::Serial<vt::BlockLap<block_stat::kAttentionMicroseconds>>>;

template <int kHalf>
using LayerEntries =
    schedule::With<LayerOf<kHalf>, schedule::Serial<vt::BlockStart>,
                   schedule::Bound<vt::QkvSchedule<3, kHidden, false>, LayerQkv>,
                   schedule::Serial<vt::BlockLap<block_stat::kQkvMicroseconds>>, SegmentEntries<kHalf == 1>,
                   schedule::Bound<vt::ProjectionSchedule<kHidden, kHidden, true>, LayerProjection>,
                   schedule::Serial<vt::BlockLap<block_stat::kOutputMicroseconds>>,
                   schedule::Bound<segment_attention::CacheSchedule, CacheOf>,
                   schedule::Serial<vt::BlockLap<frames_stat::kKvCacheMicroseconds>>,
                   vt::MlpEntries<kHidden, 1e-5f, AggregatorTokens, vt::BlockMlpParts>,
                   schedule::Either<Keeping, KeepEntries<kHalf>, schedule::Sequence<>>>;

struct KdaKept {
    static bool usable(const PairValues & a) { return a.kept >= 0; }
};

struct KdaOf {
    static kda::LayerValues of(const PairValues & a) {
        const int kept = a.kept >= 0 ? a.kept : 0;
        return {{a, a.kda[kept], a.block_timer, a.statistics},
                a.kda_states + static_cast<size_t>(kept) * kHeads * kHeadDimensions * kHeadDimensions,
                a.kda_inputs + static_cast<size_t>(kept) * kda::kCarried * kKdaProjections};
    }
};

using PairEntries = schedule::With<
    PairOf, LayerEntries<0>,
    schedule::Either<KdaKept, schedule::With<KdaOf, kda::Entries<AggregatorTokens>>, schedule::Sequence<>>,
    LayerEntries<1>>;

struct KeptCopy {
    static runtime::Status run(runtime::Session & session, const FramesValues & a) {
        if (a.host_kept == nullptr) return {};
        const size_t values = static_cast<size_t>(a.frames) * a.patch_tokens * kKeptWidth;
        for (int k = 0; k < kKeptOutputs; k++) {
            const runtime::Status status =
                runtime::copy_memory(session, a.host_kept + k * values, a.kept_rows[k], values * sizeof(_Float16));
            if (!status) return status;
        }
        return {};
    }
};

using FramesGraph = schedule::Graph<
    FramesValues, FramesLayout,
    schedule::Sequence<schedule::Serial<LayoutTables>, schedule::Serial<Lap<frames_stat::kWorkspaceMicroseconds>>,
                       Dinov2Entries, schedule::Bound<InputSchedule, InputOf>,
                       schedule::Serial<Lap<frames_stat::kDinov2Microseconds>>, schedule::Repeat<Pairs, PairEntries>,
                       schedule::Serial<KeptCopy>>>;

template <bool kGlobal>
runtime::Status segments_fit(const SegmentValues & v) {
    return segment_attention::plan_status<Segments<kGlobal>>(segment_attention::plan_of<Segments<kGlobal>>(v));
}

}

runtime::Status begin_stream(runtime::Session & session, const StreamArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (a.patch_rows < 1 || a.patch_columns < 1 || a.patch_rows > 126 || a.patch_columns > 126) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    state->begun = false;
    state->patch_rows = a.patch_rows;
    state->patch_columns = a.patch_columns;
    state->patch_tokens = 1 + a.patch_rows * a.patch_columns;
    state->patch_tiles = (state->patch_tokens + 31) / 32;
    state->frames_seen = 0;
    state->window = 0;
    state->frames = 0;
    const size_t state_floats = static_cast<size_t>(kKeptOutputs) * kHeads * kHeadDimensions * kHeadDimensions;
    const size_t input_floats = static_cast<size_t>(kKeptOutputs) * kda::kCarried * kKdaProjections;
    if (!state->kda_states && !runtime::allocate(state->kda_states, state_floats)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    if (!state->kda_inputs && !runtime::allocate(state->kda_inputs, input_floats)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    memset(state->kda_states.get(), 0, state_floats * sizeof(float));
    memset(state->kda_inputs.get(), 0, input_floats * sizeof(float));

    state->begun = true;
    return {};
}

runtime::Status run_frames(runtime::Session & session, const FramesArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (!state->begun || a.frames < 1 || a.frames > kMaximumFrames || (a.first_chunk && state->frames_seen != 0) ||
        (!a.first_chunk && (a.frames != 1 || state->window != kWindow)) || a.rope_start < 0 || a.chunk_frame < 0 ||
        a.rope_start + a.chunk_frame + a.frames >= rope_positions(*state)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    if (a.first_chunk) {
        state->window = a.frames;
        state->frame_tokens = state->patch_tokens + state->window * kPoseTokens;
        state->frame_rows = state->patch_tiles * 32 + state->window * kPoseTokens;
    }
    const runtime::Result<LayerWeights> tail = layer_in_model(session, a.tail);
    if (!tail) return std::unexpected(tail.error());
    LayerWeights blocks[kBlocks];
    for (int block = 0; block < kBlocks; block++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.blocks + block * kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        blocks[block] = *layer;
    }
    LayerWeights kda[kKeptOutputs];
    for (int k = 0; k < kKeptOutputs; k++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.kda + k * kKdaReferences);
        if (!layer) return std::unexpected(layer.error());
        kda[k] = *layer;
    }
    const uint32_t cache_bytes = protocol::horizonstream::kv_cache_bytes(state->patch_tiles);
    uint8_t * cache_keys[kKvCacheLayers];
    uint8_t * cache_values[kKvCacheLayers];
    for (int layer = 0; layer < kKvCacheLayers; layer++) {
        const int slot = a.kv_caches[2 * layer];
        const auto offset = static_cast<uint32_t>(a.kv_caches[2 * layer + 1]);
        if (!session.model_mapped(slot) || offset > session.model_bytes(slot) ||
            session.model_bytes(slot) - offset < cache_bytes) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        cache_keys[layer] = session.model_base(slot) + offset;
        cache_values[layer] = cache_keys[layer] + cache_bytes / 2;
    }

    FramesValues values{};
    static_cast<vt::Geometry &>(values) =
        chunk_geometry(a.frames, state->frame_tokens, state->patch_rows, state->patch_columns);
    static_cast<StreamValues &>(values) = {state->frames_seen, state->window, state->patch_tokens, state->patch_tiles,
                                           a.first_chunk};
    const SegmentValues segments = segment_values(values);
    if (const runtime::Status fit = segments_fit<false>(segments); !fit) return fit;
    if (const runtime::Status fit = segments_fit<true>(segments); !fit) return fit;

    runtime::StageTimer timer(a.statistics);
    state->frames = 0;
    _Float16 * kept_rows[kKeptOutputs];
    for (int k = 0; k < kKeptOutputs; k++) {
        kept_rows[k] = state->kept[k].reserve(static_cast<size_t>(a.frames) * state->patch_tokens * kKeptWidth);
        if (kept_rows[k] == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    }
    float * pose = state->pose.reserve(static_cast<size_t>(a.frames) * state->window * kKeptWidth);
    if (pose == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (a.chunk_frame == 0) {
        memset(state->readout_sum, 0, sizeof(state->readout_sum));
        state->readout_frames = 0;
    }

    runtime::StageTimer block_timer(a.statistics);
    int32_t dinov2_statistics[block_stat::kCount] = {};
    runtime::StageTimer dinov2_timer(dinov2_statistics);
    values.chunk_frame = a.chunk_frame;
    values.rope_start = a.rope_start;
    values.blocks = blocks;
    values.kda = kda;
    values.tail = *tail;
    values.patches = a.patches;
    values.positions = a.positions;
    values.special_tokens = a.special_tokens;
    values.cache_keys = cache_keys;
    values.cache_values = cache_values;
    values.kept_rows = kept_rows;
    values.pose = pose;
    values.readout_sum = state->readout_sum;
    values.kda_states = state->kda_states.get();
    values.kda_inputs = state->kda_inputs.get();
    values.host_kept = a.kept_outputs;
    values.timer = &timer;
    values.block_timer = &block_timer;
    values.dinov2_timer = &dinov2_timer;
    values.statistics = a.statistics;
    values.dinov2_statistics = dinov2_statistics;
    const runtime::Status status = FramesGraph::run(use, values);
    if (!status) return status;

    state->frames = a.frames;
    state->first_chunk = a.first_chunk;
    state->readout_frames += a.frames;
    state->frames_seen += a.frames;
    call_timer.lap(frames_stat::kTotalMicroseconds);
    return {};
}

}
