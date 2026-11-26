#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::kernels::flash_attention {

// Where Q, K and V come from.
enum class Source : uint8_t {
    // Q / O token-major [token][head][D] fp16 (128-byte aligned), K / V token-major [key][kv head][D]. K / V are packed
    // into the caller's tiles (tiles set) or the kept KV tiles first.
    kRows,
    // keys [0, keys) of a packed KV cache (tiles); Q / O token-major
    kKeyValueCache,
    // tiles the qkv GEMM wrote (gemm_w8a8 kAttentionTiles*): Q^T weight tiles query_tiles
    // [head][queries / 32][d tiles], K tiles [head][queries / 32][d tiles], V^T tiles [head][d tiles][queries / 32]
    // (d >= D zero). The padding tokens may hold any finite values. Segments only.
    kTiles,
    // Q / K / V / O rows in VTCM above the session's VTCM use (row_layout; D a multiple of 32). K may be Q. O may
    // overwrite K
    // when K is not Q: the K / V rows are packed before the first O row is written. O's padding columns are written as
    // zeros. Segments only.
    kRowsInVtcm,
};

// Packed K / V^T tiles of `capacity` key tiles per KV head: a KV cache, or the caller's buffers for the packed rows
// (kRows: heads * keys / 32 * ceil(D / 32) tiles of 2 KB, 4 KB aligned).
//   K    [kv head][key tile][d tile]  activation tiles, rows = keys
//   V^T  [kv head][d tile][key tile]  activation tiles of V^T, rows = d
// fp16 tiles of 32 x 32: activation (and output) byte (r / 2) * 128 + c * 4 + (r % 2) * 2, weight byte
// (k / 2) * 128 + c * 4 + (k % 2) * 2.
struct KeyValueTiles {
    void * key_tiles = nullptr;
    void * value_tiles = nullptr;
    int capacity = 0;
};

constexpr int kMaximumKeyRanges = 16;  // per segment

// A run of keys: the first `keys` rows of the key tiles from token first_token on (a multiple of 32) of source 0 (the
// call's K / V: tiles, or the rows of kRows / kRowsInVtcm) or source 1 (Arguments::cache, kTiles only).
struct KeyRange {
    int source = 0;
    int first_token = 0;
    int keys = 0;
};

// Packed images: segment i = tokens [first_tokens[i], + token_counts[i]) of the token-major rows (first tokens
// multiples of 32, rows between images zero), non-causal attention within each segment.
struct Segments {
    int count = 0;
    const int * first_tokens = nullptr;
    const int * token_counts = nullptr;
    const int * key_segments =
        nullptr;  // segment i's queries attend to segment key_segments[i]'s keys (nullptr: its own)
    // The keys of segment i in K / V's own token rows: [key_first_tokens[i], + key_token_counts[i]) (first tokens
    // multiples of 32; nullptr: K / V rows laid out as Q's, keys = queries). With K / V past VTCM a pass holds the key
    // span of consecutive segments: keys in the segments' order keep those spans short.
    const int * key_first_tokens = nullptr;
    const int * key_token_counts = nullptr;
    // Instead of the key fields above (kTiles): segment i's keys are the runs key_ranges[key_range_first[i]] ..
    // [key_range_first[i] + key_range_counts[i] - 1] (1 .. kMaximumKeyRanges of them), in sources 0 and 1. A pass
    // brings the runs of consecutive segments into VTCM once each (a run within or right after one it holds is not
    // brought again); every segment's runs must fit VTCM together.
    const KeyRange * key_ranges = nullptr;
    const int * key_range_first = nullptr;
    const int * key_range_counts = nullptr;
    // [segment][query head]: segment i's O rows of query head h times output_scales[i * Hq + h] (the headwise attention
    // gate; nullptr: no scaling).
    const float * output_scales = nullptr;
    // fp16 in O's layout ([token][query head][D], 128-byte aligned; D a multiple of 64; not kRowsInVtcm): every O
    // value times its output_gates value (the elementwise attention output gate; nullptr: none).
    const _Float16 * output_gates = nullptr;
};

// Token rows in VTCM: token_stride halfwords from one token's row to the next, head h's D values from h * head_stride
// on (head_stride >= D a multiple of 64: whole vectors per head; the columns of a head beyond D are padding).
struct RowLayout {
    int token_stride = 0;
    int head_stride = 0;
};

struct Arguments {
    Source source = Source::kRows;
    int queries = 0;                      // Nq (segments: the padded tokens, a multiple of 32, at most 65536)
    int keys = 0;                         // Nk (segments: = queries, or K / V's padded tokens with key_first_tokens)
    int query_heads = 0;                  // Hq
    int kv_heads = 0;                     // Hkv (Hq a multiple; segments: = Hq)
    int head_dimensions = 0;              // D <= 256, a multiple of 8
    bool causal = false;                  // query t sees keys <= t
    const Segments * segments = nullptr;  // packed images (not causal)
    _Float16 * q = nullptr;
    _Float16 * k = nullptr;
    _Float16 * v = nullptr;
    _Float16 * o = nullptr;
    KeyValueTiles tiles{};               // kKeyValueCache, kTiles; kRows: optional
    const void * query_tiles = nullptr;  // kTiles
    RowLayout row_layout{};              // kRowsInVtcm
    KeyValueTiles cache{};               // key ranges' source 1 (kTiles with Segments::key_ranges)
};

// O = softmax(Q K^T / sqrt(D)) V per query head, query head h with KV head h / (Hq / Hkv). A head's K / V tiles go
// through VTCM in passes that fit it: segment attention in groups of consecutive segments (each segment's keys must
// fit; prepacked query tiles beside them, a head's all at once or, where those leave too little room, a pass's own),
// other non-causal attention over more than 32 queries in key ranges whose running max, sum and O of every query
// block wait in DDR for the next range. Causal attention, or non-causal attention over at most 32 queries (split-K),
// whose K / V do not fit returns kNoMemory. The DMA reads past the caches: this call flushes the data cache first. One
// call at a time (a second caller gets kBadParameter).
runtime::Status run(runtime::Session & session, const Arguments & arguments);

// Writes one key / value row ([kv heads][D] fp16) at key position `position` of a KV cache.
void append_to_cache(const _Float16 * key, const _Float16 * value, int position, int kv_heads, int head_dimensions,
                     const KeyValueTiles & cache);

}  // namespace benzene::kernels::flash_attention
