# Hexagon v75 DSP Template Library: Architecture, Usage, and Programming Guidelines

This document specifies the architecture, template APIs, memory layouts, composition patterns, and engineering conventions of the C++23 DSP library under [`benzene/dsp/`](../benzene/dsp). It is intended as the primary reference for reading, extending, and adding kernels or model graphs to `libbenzene_skel.so` on the Qualcomm QCS8275 Hexagon v75 cDSP (VENTUNO Q).

For empirical hardware PMU measurements, microarchitectural stall mechanisms, and the causal attribution protocol underlying the performance rules in Section 7.5, see [docs/dsp-performance-notes.md](dsp-performance-notes.md). For multi-engine roofline modeling, analytical lower-bound estimation, and the closed-loop optimization workflow, see [docs/dsp-optimization-guide.md](dsp-optimization-guide.md).

---

## Contents

- [1. Overview and Architectural Hierarchy](#1-overview-and-architectural-hierarchy)
  - [1.1 Hardware Execution and Memory Model](#11-hardware-execution-and-memory-model)
  - [1.2 Directory Map and Namespace Organization](#12-directory-map-and-namespace-organization)
  - [1.3 Six-Layer Template Decomposition](#13-six-layer-template-decomposition)
- [2. Fundamental Types and Vector Operations (`scalar/`, `vector/`)](#2-fundamental-types-and-vector-operations-scalar-vector)
  - [2.1 Scalar and `consteval` Math Utilities](#21-scalar-and-consteval-math-utilities)
  - [2.2 Core 128-Byte HVX Vector Types](#22-core-128-byte-hvx-vector-types)
  - [2.3 Memory Access, Masking, Gather, and Prefetch](#23-memory-access-masking-gather-and-prefetch)
  - [2.4 Arithmetic, Conversions, Dot Products, and Lane Movement](#24-arithmetic-conversions-dot-products-and-lane-movement)
  - [2.5 Lookup Tables, Transcendentals, Quantization, Reductions, and Transposes](#25-lookup-tables-transcendentals-quantization-reductions-and-transposes)
- [3. Memory Layouts and Matrix Tile Operations (`tile/`)](#3-memory-layouts-and-matrix-tile-operations-tile)
  - [3.1 HMX Accumulator and Matrix Instructions](#31-hmx-accumulator-and-matrix-instructions)
  - [3.2 FP16 32×32 Matrix Tiles and Row Packing](#32-fp16-3232-matrix-tiles-and-row-packing)
  - [3.3 INT8 / W8A8 64×32 Tiles and Accumulator Byte-Slice Readout](#33-int8--w8a8-6432-tiles-and-accumulator-byte-slice-readout)
  - [3.4 Blocked-Planar Static INT8 2D CNN Feature Maps](#34-blocked-planar-static-int8-2d-cnn-feature-maps)
  - [3.5 Normalization and Tiled FlashAttention Micro-Kernels](#35-normalization-and-tiled-flashattention-micro-kernels)
- [4. Runtime Infrastructure (`runtime/`)](#4-runtime-infrastructure-runtime)
  - [4.1 Error Handling (`Status` and `Result<T>`)](#41-error-handling-status-and-resultt)
  - [4.2 Aligned Heap Allocation and Cache Maintenance](#42-aligned-heap-allocation-and-cache-maintenance)
  - [4.3 Asynchronous 2D User-Mode DMA (`DmaRing`)](#43-asynchronous-2d-user-mode-dma-dmaring)
  - [4.4 Session Resources, Thread Pool, and HMX Lock Coalescing](#44-session-resources-thread-pool-and-hmx-lock-coalescing)
  - [4.5 Compile-Time Toggleable Graph Profiling](#45-compile-time-toggleable-graph-profiling)
- [5. Static Schedulers: `Primitive`, `Pipeline`, `Dataflow`, and `Graph` (`schedule/`)](#5-static-schedulers-primitive-pipeline-dataflow-and-graph-schedule)
  - [5.1 `schedule::Primitive` and Signature-Reflected Storage Descriptors](#51-scheduleprimitive-and-signature-reflected-storage-descriptors)
  - [5.2 `schedule::Pipeline` — Linear Multistage Driver/Worker Execution](#52-schedulepipeline--linear-multistage-driverworker-execution)
  - [5.3 `schedule::Dataflow` — Multi-Rate Spatial DAG Fusion in VTCM](#53-scheduledataflow--multi-rate-spatial-dag-fusion-in-vtcm)
  - [5.4 `schedule::Graph` — Whole-Model Control Flow, Liveness, and Memory Planning](#54-schedulegraph--whole-model-control-flow-liveness-and-memory-planning)
- [6. Composing Primitives, Kernels, Operators, Models, and FastRPC Entrypoints](#6-composing-primitives-kernels-operators-models-and-fastrpc-entrypoints)
  - [6.1 Concept-Constrained Primitives (`primitives/`)](#61-concept-constrained-primitives-primitives)
  - [6.2 Port-Separated Kernel Schedules and VTCM Run Splitting (`kernels/`)](#62-port-separated-kernel-schedules-and-vtcm-run-splitting-kernels)
  - [6.3 Graph Operator Adapters and Partial-Write Edges (`operators/`)](#63-graph-operator-adapters-and-partial-write-edges-operators)
  - [6.4 Assembling Model Graphs, Persistent State, and FastRPC Wrappers (`models/`, `rpc/`)](#64-assembling-model-graphs-persistent-state-and-fastrpc-wrappers-models-rpc)
- [7. Programming Guidelines and Conventions](#7-programming-guidelines-and-conventions)
  - [7.1 Freestanding C++23 and Toolchain Rules](#71-freestanding-c23-and-toolchain-rules)
  - [7.2 Symbol Visibility, Linkage, and Translation-Unit Hygiene](#72-symbol-visibility-linkage-and-translation-unit-hygiene)
  - [7.3 Formatting, Naming, Template Vocabulary, and Profiler-Aware Type Names](#73-formatting-naming-template-vocabulary-and-profiler-aware-type-names)
  - [7.4 Error Propagation and Session Lifecycle Discipline](#74-error-propagation-and-session-lifecycle-discipline)
  - [7.5 Hexagon v75 Hardware, Linker, and LTO Performance Rules](#75-hexagon-v75-hardware-linker-and-lto-performance-rules)
  - [7.6 Implementation and Verification Checklist](#76-implementation-and-verification-checklist)

---

## 1. Overview and Architectural Hierarchy

### 1.1 Hardware Execution and Memory Model

`benzene/dsp` compiles into a single standalone QuRT shared library (`libbenzene_skel.so`) built with `hexagon-clang` 21 (`-std=c++23 -O2 -flto -mhvx-ieee-fp -mhmx -G0 -fpic -Wl,-Bsymbolic`) and loaded on the cDSP over FastRPC without `libc++`, exceptions, or RTTI.

All abstractions in the library map directly onto five architectural resources of the QCS8275 Hexagon v75 cDSP:

- **6 hardware threads (SMT VLIW scalar core @ 1497.6 MHz)**: Dynamic clock and voltage scaling (DCVS) is disabled when opening a session, locking the core clock.
- **4× 128-byte HVX vector contexts**: Driven concurrently by **4 worker threads** (`runtime::kHvxThreads = 4`; the FastRPC caller thread runs worker `0` alongside `3` persistent QuRT worker threads). Workers execute quantization, `im2col`, spatial tap packing, normalization, softmax, elementwise activations, and epilogue stores.
- **1× HMX matrix engine**: Driven exclusively by **1 dedicated persistent driver thread** holding the thread-owned QuRT HMX lock (`Session::lock_hmx()` / `runtime::HmxHold`). HMX operates on `2048 B` (`16` HVX vectors) matrix tiles in FP16 and `uint8 × int8` modes and provides dual integer accumulators toggled via `mxswapacc`.
- **8 MiB VTCM (`schedule::kVtcmBytes = 8 << 20`)**: Software-managed tightly coupled scratchpad memory acquired at session open. Shared deterministically between `schedule::Graph` persistent/intermediate tensors (allocated top-down) and active leaf `Pipeline` / `Dataflow` working sets (allocated bottom-up).
- **Asynchronous 2D User-Mode DMA (`runtime::DmaRing`)**: Hardware descriptor rings (`dmlink` / `dmpoll`) used by the driver thread (and optionally by worker threads via `schedule::Lane`) to stream weights and stage tiles between DDR and VTCM concurrently with compute.

### 1.2 Directory Map and Namespace Organization

C++ namespaces omit the `dsp` path segment and sit directly under `benzene::`:

| Directory | Namespace | Responsibility |
|---|---|---|
| [`benzene/include/benzene/`](../benzene/include/benzene/protocol.h) | `benzene::protocol::*` | Constants, blob reference strides, slot limits, and measurement wire layouts shared across host, Python, and DSP |
| [`benzene/dsp/runtime/`](../benzene/dsp/runtime) | `benzene::runtime` | `Status` / `Result<T>`, 128 B heap wrappers, cache maintenance, `DmaRing`, `ExclusiveUse`, `Session`, `ThreadPool`, and PMU `Marks` |
| [`benzene/dsp/scalar/`](../benzene/dsp/scalar) | `benzene::scalar` | `round_up`, compile-time reciprocal division `fast_div<kDiv>`, `consteval` IEEE-754 double math, and bilinear tap generation |
| [`benzene/dsp/vector/`](../benzene/dsp/vector) | `benzene::vector` | 128 B HVX types (`Vector<Lane>`, `VectorPair<Lane>`, `Mask`), dot products, shuffles, `vlut32`, math, `kInt8Scales`, reductions, 32×32 transposes, and `l2fetch` |
| [`benzene/dsp/tile/`](../benzene/dsp/tile) | `benzene::tile` (`::fp16`, `::int8`, `::rows`, `::attention`, `::cnn_int8`) | HMX inline-assembly instructions (`accumulator.h`), 2 KiB matrix tile layouts and packers, LayerNorm/RMSNorm, FlashAttention, and blocked-planar INT8 2D CNN micro-kernels |
| [`benzene/dsp/schedule/`](../benzene/dsp/schedule) | `benzene::schedule` (`::arena`, `::detail`) | Compile-time static execution and memory schedulers: `Primitive`, `Pipeline`, `Dataflow`, and `Graph` |
| [`benzene/dsp/primitives/`](../benzene/dsp/primitives) | `benzene::primitives::<family>` | Concept-constrained operator building blocks (`layout.h`, input staging/`im2col`, HMX/HVX `multiply`, and `write`/requantization epilogues), decoupled from graph ports |
| [`benzene/dsp/kernels/`](../benzene/dsp/kernels) | `benzene::kernels::<family>` | Reusable `Pipeline` and `Dataflow` schedule aliases binding `primitives/`, including compile-time VTCM column-block run splitting (`Runs<L>`) |
| [`benzene/dsp/operators/`](../benzene/dsp/operators) | `benzene::models::<family>_maps` | `schedule::Graph`-level port bindings (`Placed` / `PlacedIf`) and multi-run `Sequence` builders (`ConvolutionEntries`, `CodesEntry`) |
| [`benzene/dsp/models/`](../benzene/dsp/models) | `benzene::models::<model>` | Reusable model subgraphs (`models/modules/*`: ViT, CSPNeXt, DPT head, segment attention, `layer_weights.h`) and concrete end-to-end model implementations |
| [`benzene/dsp/rpc/`](../benzene/dsp/rpc) | `benzene::rpc` + `extern "C"` QAIC symbols | FastRPC IDL entrypoints ([`benzene.idl`](../benzene/benzene.idl)) performing input validation and `AEEResult` translation |

**Build layout rule**: Never place `.cpp` files directly in [`benzene/dsp/`](../benzene/dsp/CMakeLists.txt); the Hexagon SDK CMake helpers interpret top-level C++ sources as a request to bundle `libc++` into the skel.

### 1.3 Six-Layer Template Decomposition

The library is structured into six composable layers from instruction wrappers up to whole-model static planning:

1. **Fundamental & Vector Layer (`scalar/`, `vector/`)**: Wraps raw Hexagon HVX intrinsics (`Q6_*`) in typed 128-byte value wrappers (`Vector<Lane>`, `VectorPair<Lane>`, `Mask`) with overloaded operators, explicit lane conversions, and register-resident butterfly networks.
2. **Tile & Matrix Layer (`tile/`)**: Defines the exact in-memory layouts required by HMX (`2048 B` tiles, `1024 B` / `2048 B` weight tiles, `256 B` / `1024 B` / `2048 B` `mxmem2` scale/bias descriptors) and provides micro-kernels that convert between row-major or HWC vectors and HMX tiles.
3. **Stage Primitive Layer (`primitives/`)**: Decomposes operators into single-responsibility stage functors (e.g., `Im2col`, `Multiply`, `Write`) parameterized over C++20 `Layout` concepts rather than concrete model structs.
4. **Kernel Scheduler Layer (`schedule::Primitive`, `Pipeline`, `Dataflow`)**: Reflects over each primitive's `static void run(...)` parameter types at compile time to infer VTCM buffers, weight transfers, and per-thread scratch, generating lock-free 1-driver + 4-worker execution loops.
5. **Kernel & Operator Adapter Layer (`kernels/`, `operators/`)**: Binds stage primitives into concrete `Pipeline` or `Dataflow` schedules, splits wide weight matrices across VTCM-fitting runs, and attaches directional graph ports (`Reads`, `Writes`, `Updates`, `If`).
6. **Whole-Model Graph & Memory Planner Layer (`schedule::Graph`, `models/`, `rpc/`)**: Analyzes tensor liveness across sequences, loops (`Repeat` / `Break`), and branches (`Either`) at `consteval` time, solves optimal 8 MiB VTCM residency against `Layout::planned()`, packs remaining intermediates into bounded reusable DDR arenas, and emits relocation-free node name tables for hardware PMU profiling.

---

## 2. Fundamental Types and Vector Operations (`scalar/`, `vector/`)

### 2.1 Scalar and `consteval` Math Utilities

- **[`scalar/round.h`](../benzene/dsp/scalar/round.h)**:
  - `scalar::round_up<T>(value, multiple)`: `constexpr` integer rounding up to a multiple.
  - `scalar::fast_div<kDiv>(int x)` (`1 <= kDiv <= 1024`): `[[gnu::always_inline]]` unsigned division for non-negative `x`, lowering powers of two to right shifts and other divisors to a compile-time 32-bit reciprocal multiply (`(uint64_t(uint32_t(x)) * kMul) >> 32`).
- **[`scalar/constexpr_math.h`](../benzene/dsp/scalar/constexpr_math.h)**:
  - Pure `consteval` double-precision functions (`magnitude`, `nearest_integer`, `exp`, `log`, `pow`, `sine_cosine` with 4-part $\pi/2$ range reduction to `0x1p-60`) used to synthesize quantization (`kInt8Scales`), GELU (`gelu_table.cpp`), and RoPE lookup tables at compile time without `<cmath>` runtime dependencies.
- **[`scalar/bilinear.h`](../benzene/dsp/scalar/bilinear.h)**:
  - `BilinearTap { int i0; int i1; float l0; float l1; }` with half-pixel (`bilinear_tap`, `bilinear_tap_scale`) and corner-aligned (`bilinear_tap_aligned`) coordinate generators.

### 2.2 Core 128-Byte HVX Vector Types

[`vector/vector.h`](../benzene/dsp/vector/vector.h) defines `constexpr int kVectorBytes = 128;` and `#define BENZENE_VECTOR_FUNCTION [[gnu::always_inline]] inline`.

- **`vector::Vector<Lane>`**: Value wrapper around `HVX_Vector bits`. `sizeof(Lane)` must be `1`, `2`, or `4` (instantiated with `int8_t`, `uint8_t`, `int16_t`, `uint16_t`, `_Float16`, `int32_t`, `uint32_t`, `float`).
  - Construction: `Vector<Lane>::zero()`, `Vector<Lane>::splat(value)` (promotes 1- and 2-byte integral splats to `int32_t` via `SplatValue` and bit-casts `float` / `_Float16`), and `Vector<Lane>::splat_bits(bits)`.
  - Bitwise reinterpretation: `vector::reinterpret<To>(Vector<From>)` and `vector::reinterpret<To>(VectorPair<From>)`.
- **`vector::VectorPair<Lane>`**: Value wrapper around `HVX_VectorPair bits` (256 B = two 128 B vectors). Provides `.low()` (`Q6_V_lo_W`), `.high()` (`Q6_V_hi_W`), and `vector::make_pair(high, low)` (`Q6_W_vcombine_VV`).
- **`vector::Mask`**: Value wrapper around `HVX_VectorPred bits` (128-byte lane predicate).
  - Factories: `Mask::first_bytes(count)` (`Q6_Q_vsetq_R`, `0..127`), `Mask::first_bytes_up_to_128(count)` (`Q6_Q_vsetq2_R`, `1..128`), `Mask::uniform(bool)`.
  - Logic and muxing: `&`, `|`, `!`, `and_not(a, b)`, `select(mask, if_true, if_false)` (`vmux`), and `pattern_where<Lane>(mask, uint32_t pattern)` (`Q6_V_vand_QR`).

### 2.3 Memory Access, Masking, Gather, and Prefetch

- **128-byte aligned access** ([`vector/vector.h`](../benzene/dsp/vector/vector.h)):
  - `vector::load<Lane>(ptr)` and `vector::store(ptr, v)` dereference `HVX_Vector *` and require 128-byte alignment. Full-line 128-byte aligned HVX stores to DDR elide L2 write-allocate reads.
  - `vector::vectors(T * ptr)` casts an aligned element pointer to `Vector<T> *`; `vector::vector_at<Lane>(void * ptr)` returns a `Vector<Lane> &` at a byte address.
- **Unaligned and partial-line access**:
  - `vector::load_unaligned<Lane>(ptr)` and `vector::store_unaligned(ptr, v)` dereference `HVX_UVector *`.
  - `vector::store_masked(aligned_ptr, mask, v)` (`Q6_vmem_QRIV`) writes predicated bytes into a 128-byte-aligned line.
  - `vector::store_first_bytes(any_ptr, v, bytes)` handles arbitrary unaligned tail writes of `bytes <= 128` by rotating `v` (`vlalign`) to match `any_ptr & 127` and issuing one or two predicated `Q6_vmem_QRIV` stores across any 128-byte line boundary.
- **VTCM halfword gather and scalar lane extraction**:
  - `vector::gather_halfwords(Vector<Lane> * dst, uint32_t region, int32_t region_bytes_minus_one, Vector<int16_t> byte_offsets)` wraps `Q6_vgather_ARMVh` (`sizeof(Lane) == 2`; `dst` and `region` must reside in VTCM).
  - `vector::extract_word(v, word_index)` (`Q6_R_vextract_VR`) and `vector::extract_lane(v, lane_index)` (`4`-byte lanes).
  - `vector::pin_pointer(ptr)` (`asm volatile("" : "+r"(ptr))`) prevents compiler pointer-offset folding when controlling base-register placement.
- **Hardware cache prefetch** ([`vector/prefetch.h`](../benzene/dsp/vector/prefetch.h)):
  - `vector::prefetch_to_l2(address, width, stride, rows)` (`Q6_l2fetch_AP`): **all three geometry fields (`width`, `stride`, `rows`) pack into 16-bit halfwords (`<= 0xFFFF`)**; guard or clamp strides exceeding `65,535` bytes.
  - `vector::prefetch_bytes(address, bytes)` (contiguous 128 B rows clamped to `0xFFFF`) and `vector::prefetch_to_l1(address)` (`Q6_dcfetch_A`).

### 2.4 Arithmetic, Conversions, Dot Products, and Lane Movement

- **Elementwise arithmetic & conversions** ([`vector/vector.h`](../benzene/dsp/vector/vector.h)):
  - Overloaded `+`, `-`, `*`, `&`, `|`, `^`, `<<`, `>>`, `>`, `==`, `min`, `max`, `absolute`, `add_saturate`, `subtract_saturate` (including `uint8_t`), `multiply_widening`, `multiply_accumulate_widening`, `average`, plus vector–scalar overloads using `std::type_identity_t<Lane>` (compiled with `-mhvx-ieee-fp` so IEEE `Vsf` / `Vhf` instructions are selected).
  - Layout-aware FP32 $\leftrightarrow$ FP16 conversions:
    - `to_float16_interleaved(even_f32, odd_f32)` / `to_float32_deinterleaved(f16)` wrap raw `Q6_Vhf_vcvt_VsfVsf` / `Q6_Wsf_vcvt_Vhf` (which interleave/deinterleave even and odd 32-bit lanes).
    - `to_float16(first_half_f32, second_half_f32)` and `to_float32(f16)` add `vdeal`/`vshuff` (`-4`) so lanes `0..31` and `32..63` remain in contiguous linear order.
    - `round_to_int8_interleaved(f16_a, f16_b)` (`Q6_Vb_vcvt_VhfVhf`), `round_to_int16`, `truncate_to_int16`, `truncate_to_int32`, `to_float`, `to_float16`, `to_float16_on_shift_unit`.
- **Dot products** ([`vector/dot_products.h`](../benzene/dsp/vector/dot_products.h)):
  - 4-way byte/halfword reductions into 32-bit lanes: `dot_product_accumulate` (`uint8×int8 -> int32`, `int8×int8 -> int32`, `uint8×uint8 -> uint32`, `_Float16×_Float16 -> float`), `dot_product_accumulate_scalar` / `dot_product_scalar` (`vrmpyacc_VwVubRb` for HVX GEMV), and 16-bit widening `multiply_accumulate_widening`.
- **Shuffles, packs, and `vlut32`** ([`vector/lane_movement.h`](../benzene/dsp/vector/lane_movement.h)):
  - Byte shifts/rotates: `rotate_right_bytes` (`vror`), `slide_down` (`valign`), `slide_down_immediate<0..7>`, `slide_up` (`vlalign`), `slide_up_immediate<0..7>`.
  - Shuffles/deals: `interleave_chunks<ChunkBytes>` (`vshuff`), `interleave`, `deinterleave_chunks<ChunkBytes>` (`vdeal`), `deinterleave`, `interleave_even_lanes` (`vshuffe`), `interleave_odd_lanes` (`vshuffo`), `interleave_halves`, `deinterleave_halves`, `interleave_four`, `deinterleave_four`.
  - Narrowing/widening: `pack_to_int16_saturating`, `pack_to_uint8_saturating`, `pack_to_uint8_interleaved`, `pack_low_halves`, `pack_high_halves`, `pack_shift_right_round_saturate`, `widen`.
  - Hardware 32-byte bank lookup: `lookup_table32<kBank>(indices, table)` and `lookup_table32_or<kBank>(acc, indices, table)` (`kBank` in `0..7`).

### 2.5 Lookup Tables, Transcendentals, Quantization, Reductions, and Transposes

- **`vlut32` table compositions & native-quad arithmetic** ([`vector/lut.h`](../benzene/dsp/vector/lut.h)):
  - Tables passed to `vlut32` must be pre-shuffled via `interleave_halves(load(raw_128b_table))`.
  - `lookup_u7_table` (banks `0..3`, 128-entry table), `lookup_u8_table` (banks `0..7` across `table_lo` and `table_hi`, full 256-entry `uint8` table), native-quad quantized arithmetic (`combine_u8_native*`, `affine_u8_native`, `multiply_u8_native`), and `[[gnu::noinline]]` channel-block activation kernels (`apply_silu_pc_lut_cb`, `apply_lut_g32_u8_cb`, `apply_lut_g16_u7_cb`, `apply_lut_g32_u7_cb`).
- **Vectorized transcendentals & VTCM GELU table** ([`vector/math.h`](../benzene/dsp/vector/math.h), [`vector/gelu_table.h`](../benzene/dsp/vector/gelu_table.h)):
  - `exp2_softmax`, `exp2_softmax_batch<Count>`, `exp2`, `exp2_batch<Count>`, `reciprocal`, `reciprocal_batch<Count, kNrSteps>`, `log1p_unit`, `exponential`, `sigmoid`, `silu_batch<Count, kNrSteps>`, `gelu_tanh`, `gelu_erf`, `gelu_erf_batch<Count>`, `precise_reciprocal_square_root`, `precise_reciprocal_square_root_batch<Count>`, `l2_normalization_scale`. The `*_batch<Count>` variants unroll software-pipelined Newton-Raphson / polynomial stages across `Count` vectors to hide VLIW instruction latency.
  - `place_gelu_table(vtcm_dst, GeluForm::kErf | kTanh)` populates a 64 KiB (`32,768 × _Float16`) VTCM table indexed by 15-bit FP16 magnitude bits storing $\text{GELU}(-|x|)$, evaluated via `gelu_from_table` as $\text{GELU}(-|x|) + \max(x, 0)$ to avoid FP16 overflow for positive inputs.
- **Division-free dynamic INT8 quantization** ([`vector/quantization.h`](../benzene/dsp/vector/quantization.h)):
  - `kInt8Scales` (`std::array<Int8Scale, 32768>`) maps a 15-bit FP16 max-magnitude bit pattern directly to `{float scale, uint16_t inverse_bits}` (`min(127 / amax, 65504)`).
  - `quantize_four_rows_f32` and `quantize_four_rows_f16` pack 4 rows at a time into HMX `uint8` activation lines using offset-binary encoding (`reinterpret<uint8_t>(signed_codes) ^ 0x80`, zero-point `128`).
- **Cross-lane reductions & 32×32 word transposes** ([`vector/reductions.h`](../benzene/dsp/vector/reductions.h), [`vector/transpose.h`](../benzene/dsp/vector/transpose.h)):
  - Logarithmic butterfly reductions via `rotate_right_bytes`: `sum_to_all_lanes`, `max_to_all_lanes`, `or_to_all_lanes`, `horizontal_sum`, `horizontal_max_nonnegative`, `any_lane`, `max_f16_magnitude_bits_of_four`.
  - `transpose_words_32x32_in_registers` and `untranspose_words_32x32_in_registers` hold all 32 `Vector<uint32_t>` rows in the 32 architectural HVX registers across 5 `vshuff`/`vdeal` (`-4`) butterfly stages with zero stack traffic; `transpose_words_32x32` / `untranspose_words_32x32` guard partial row counts `< 32` via two scratch buffers.

---

## 3. Memory Layouts and Matrix Tile Operations (`tile/`)

### 3.1 HMX Accumulator and Matrix Instructions

[`tile/accumulator.h`](../benzene/dsp/tile/accumulator.h) wraps Hexagon v75 HMX instructions (`tile::kTileBytes = 2048`). Callers must execute on the driver thread while holding the session's HMX lock.

- **Accumulator control**: `clear_fp16_accumulator()` (`mxclracc.hf`), `clear_integer_accumulator()` (`mxclracc`), and `swap_accumulator()` (`mxswapacc`, switching between HMX's two hardware accumulators).
- **Burst sizing**: `tiles_per_load(k_tiles)` splits `k_tiles` into balanced bursts of at most `32` tiles (`range = tiles * 2048 - 1 <= 65535`).
- **Matrix multiply-accumulate**:
  - `multiply_fp16(activations, weights, range)` (`activation.hf = mxmem(...):deep; weight.hf = mxmem(...)`)
  - `multiply_uint8_int8(activations, weights, range)` (`activation.ub :deep`, `weight.b` at 1024 B tile stride)
  - `multiply_uint8_int8_packed(activations, act_range, weights, weight_range)`
  - `multiply_uint8_int8_deep_weights(activations, weights, range)` (both `activation.ub` and `weight.b` `:deep`, processing paired column blocks at 2048 B stride)
- **Scale/bias descriptor load & accumulator readout**:
  - `load_output_block(block)` (`bias = mxmem2(block)`)
  - `store_fp16(output)` (`:after.hf = acc`), `store_uint8_saturated(output)` (`:after:sat.ub = acc`), `store_uint8_and_retain(output)` (`:after:retain.ub = acc`), and `store_uint8(output)` (`:after.ub = acc`).

### 3.2 FP16 32×32 Matrix Tiles and Row Packing

An HMX FP16 tile ([`tile/fp16.h`](../benzene/dsp/tile/fp16.h)) occupies `2048 B` (`16` HVX vectors, `1024` `_Float16` elements) representing a `32 × 32` matrix:

- **In-tile lane mapping**: Vector `line` (`0..15`) stores **two adjacent rows** `2 * line` and `2 * line + 1` across 32 columns, halfword-interleaved:
  $$[\,r_{2l,0},\; r_{2l+1,0},\; r_{2l,1},\; r_{2l+1,1},\; \dots,\; r_{2l,31},\; r_{2l+1,31}\,]$$
- **Row-major $\leftrightarrow$ tile conversion** ([`tile/fp16.h`](../benzene/dsp/tile/fp16.h), [`tile/rows.h`](../benzene/dsp/tile/rows.h)):
  - Two horizontally adjacent `32 × 32` tiles (`64` columns) map directly to two 64-lane `Vector<_Float16>` rows via `fp16::lines_of_rows(even, odd)` (`interleave(odd, even)`) and `fp16::rows_of_lines(tile0_line, tile1_line)` (`deinterleave`).
  - `tile::rows::pair_to_tiles<kChannels>`, `store_pair_to_tiles<kChannels>`, `tiles_to_pair<kChannels>`, and `tile_rows_f32<kChannels>` generalize packing/unpacking to any multiple of `32` channels (handling trailing 32-channel half-vectors with masked 64-byte `store_half`).
  - Transposing 32 rows of 64 `_Float16`s as 32×32 `uint32_t` words (`fp16::transpose_rows` / `transpose_row_block`) directly produces two transposed `32 × 32` HMX tiles because each 32-bit word `[col_{2j}, col_{2j+1}]` becomes `[row_{2i}, row_{2i+1}]` in the transposed tile.
- **FP16 output scale block & multiply**:
  - `fp16::write_output_block(block, Vector<float> scales)` writes 32 per-column FP16 output multipliers interleaved with zeros into vector `0` and zeros vectors `1..15` (`2048 B` total).
  - `fp16::multiply(activations, column_block, k_tiles, output)` accumulates `k_tiles` in `tiles_per_load` bursts, loads the output block at `column_block + k_tiles * 2048`, and stores one `2048 B` FP16 tile (call `tile::clear_fp16_accumulator()` beforehand).

### 3.3 INT8 / W8A8 64×32 Tiles and Accumulator Byte-Slice Readout

HMX integer matrix multiplication ([`tile/int8.h`](../benzene/dsp/tile/int8.h)) multiplies unsigned `uint8_t` activations by signed `int8_t` weights into a `64 × 32` `int32_t` accumulator:

- **Activation tile (`64 rows × 32 channels` of `uint8_t`, `2048 B = 16 vectors`)**:
  - Vector `quad` (`0..15`) holds **4 rows × 32 channels**. Each 32-bit word `c` (`0..31`) packs the 4 rows for channel `c`: `[r0_c, r1_c, r2_c, r3_c]`.
  - Dynamic W8A8 activations represent signed `[-127, 127]` values shifted by `^ 0x80` (zero-point `128`), while offline weight export folds the `-128 * sum(w)` zero-point correction into the output bias/descriptor.
- **Weight column block (`kK` input channels $\rightarrow$ `32` output channels)**:
  - Each `32 × 32` `int8_t` weight tile is `1024 B` (`kWeightBytes = 1024`), followed by a `1024 B` output descriptor block (`column_block_bytes<kK>() = (kK / 32) * 1024 + 1024`).
  - `int8::deep_transfer<kK>(stream, block)` issues a 2D DMA descriptor (`row_bytes = 1024`, `destination_stride = 2048`, `source_stride = 1024`, `rows = kK / 32 + 1`) that interleaves even/odd column blocks in VTCM for `multiply_uint8_int8_deep_weights` (`int8::multiply_deep<kK>`).
- **Two accumulator readout modes**:
  1. **Saturated `uint8` output (`2048 B` native `64 × 32` tile)**: Loads one `256 B` (`kBiasBlockBytes`) requantization descriptor via `load_output_block` and executes `store_uint8_saturated`. Unpacked to HWC via `unpack_saturated_quad` or fused with 2×2 max-pool via `unpack_saturated_pooled_strip` / `unpack_saturated_pooled_raster`.
  2. **Exact `int32` byte-slice readout (`kSumBytes = 8192 B = 4 × 2048 B` slices)**: `store_int32_as_uint8_slices(output, output_blocks)` applies four `256 B` shift descriptors using `:after:retain.ub` (×3) + `:after.ub` (×1) to extract bytes `0..3` of every `int32` sum. `load_int32_row_quad(slices, quad, Vector<int32_t> rows[4])` reconstructs four 32-lane `int32` row vectors (restoring the signed top byte `slice3` via `average(reinterpret<int8_t>(slice3), 0)`), and `quad_values` dequantizes them with `row_scales[r] * column_scale + bias`.
- **Fused quad normalizers**: `normalize_and_quantize_quad<kK>` and `rms_normalize_and_quantize_quad<kK>` fuse FP32 LayerNorm/RMSNorm, FP16 residual output write, `max_f16_magnitude_bits_of_four`, `kInt8Scales` lookup, and 4-row HMX activation tile packing into a single pass.

### 3.4 Blocked-Planar Static INT8 2D CNN Feature Maps

[`tile/cnn_int8.h`](../benzene/dsp/tile/cnn_int8.h) defines the native on-DSP activation format used across static-INT8 CNN backbones, detectors, and pose models (`[C/32][plane_quads][32 ch]`):

- **Spatial rasterization & 2 KiB alignment**:
  - Within each 32-channel block (`cb = 0 .. C/32 - 1`), rows are grouped into horizontal 4-pixel quads (`row_quads_of(W) = (W + 3) / 4`), and each plane is padded to a multiple of 16 quads = 64 pixels = 1 HMX tile (`plane_quads_of(H, W) = round_up(H * row_quads_of(W), 16)`, `tile_count_of(H, W) = plane_quads / 16`).
  - `native_map_bytes(H, W, C)` adds `+ kTileBytes` (`2048 B`) slack so `align_tile_pointer(ptr)` always yields a 2 KiB-aligned HMX tile base regardless of outer 128 B arena alignment.
- **2D DMA weight compaction**: Offline `.hexmodel` blobs store 1024 B weight tiles at 2048 B stride; `push_packed_weights_only<kKTiles, kColBlocks>` and `push_packed_weights_with_output<kKTiles, kColBlocks>` use 2D UDMA (`row_bytes = 1024`, `dst_stride = 1024`, `src_stride = 2048`) to compact weight columns densely in VTCM.
- **Dual-accumulator hardware loops & spatial tap shifting**:
  - `multiply_packed_pair_saturated_tile`, `multiply_packed_saturated_tile`, `multiply_dual_strided_column_pair_saturated`, `multiply_single_tile_stream`, `multiply_dense_3x3_single_column*`, `multiply_dense_3x3_zcc_*`, `multiply_2d_grouped_*`, `multiply_stem7x7_rows_column_pair_saturated`, `multiply_dw7x7_toeplitz_pair_saturated`, and `convolve_3row_segments` interleave `mxswapacc` inside zero-overhead `loop0` hardware loops (combining `:deep` and `:single` activation loads) to share activations across output column-block pairs or weights across spatial tiles.
  - Horizontal `-1 / 0 / +1` 3×3 filter taps are generated directly on packed 4-pixel quads via byte rotations within 32-bit channel words (`shift_row_in_place`, `shift_row_run_lr_exact`, `pack_native_h3_s1_row`, `pack_native_h3_s2_row`), and 2×2 stride-2 max-pooling executes directly in native quad format (`pool_native_quad`, `pool_native_segment`).
  - When activation scales are determined dynamically per image (e.g., XFeat), `encode_saturated_output_blocks<kBlocks>` synthesizes 256 B HMX `mxmem2` requantization descriptors on HVX at runtime.

### 3.5 Normalization and Tiled FlashAttention Micro-Kernels

- **[`tile/layer_norm.h`](../benzene/dsp/tile/layer_norm.h)**: In-register `layer_norm<kRows, kVectors>`, channel-wise `layer_norm_lanes<kCount>`, row-level `layer_norm_row` / `layer_norm_f16_row` / `rms_norm_row`, 4-row unrolled `layer_norm_quad<kVectors>`, and batched descriptor normalization `l2_normalize_batch<kVectors>` (which packs up to 32 multi-vector norms into one 32-lane vector for a single `l2_normalization_scale` reciprocal square root).
- **[`tile/attention.h`](../benzene/dsp/tile/attention.h)**:
  - `write_score_block(block, d)` writes $\log_2(e)/\sqrt{d}$ into the HMX FP16 output block of $Q K^T$ (`multiply_keys`), producing pre-scaled base-2 logits directly from HMX.
  - `softmax_exp2` evaluates a degree-3 FP16 polynomial for $2^{x - m}$ in 8-vector batches, pre-scaled by $2^{-12}$ (`0x0C00`) so `dot_product_accumulate` accumulates FP32 row sums without FP16 overflow.
  - `softmax_finish<kScaled>` writes the reciprocal row sums $1 / \sum_j 2^{s_j}$ directly into the trailing HMX output block at `probabilities + blocks * kVectors`, so the subsequent $P V$ HMX call (`multiply_values`) normalizes attention outputs inside HMX at zero extra vector cost. `merge_weights` and `merge_row` rescale running outputs across online KV passes.

---

## 4. Runtime Infrastructure (`runtime/`)

### 4.1 Error Handling (`Status` and `Result<T>`)

[`runtime/status.h`](../benzene/dsp/runtime/status.h) replaces exceptions with `std::expected` mapped directly to FastRPC `AEEResult` codes (`<AEEStdErr.h>`):

```cpp
enum class Error : unsigned {
    kFailed = AEE_EFAILED,
    kNoMemory = AEE_ENOMEMORY,
    kBadParameter = AEE_EBADPARM,
};
using Status = std::expected<void, Error>;
template <class T>
using Result = std::expected<T, Error>;

int aee_code(Error error);
int aee_code(const Status & status);   // AEE_SUCCESS when status.has_value()
Status status_of_code(int code);
```

### 4.2 Aligned Heap Allocation and Cache Maintenance

- **[`runtime/heap.h`](../benzene/dsp/runtime/heap.h)**: All dynamic DDR allocations route through `memalign` and `free` (`FreeDeleter`) with a **default alignment of 128 bytes** (`HeapArray<T>`, `HeapObject<T>`, `allocate_array<T>`, `allocate<T>`, `allocate_bytes<T>`, `allocate_object<T>`).
  - `GrowingArray<T>::reserve(count, alignment = 128)` reallocates only when `capacity() < count` (dropping previous contents) and never shrinks mid-session, preventing FastRPC reverse-RPC `MUNMAP`/`MMAP` thrashing.
  - Because `FreeDeleter` calls `free()` without invoking destructors, types managed by `HeapArray` / `HeapObject` / `GrowingArray` must be trivially destructible (or explicitly destroyed before release).
- **[`runtime/cache.h`](../benzene/dsp/runtime/cache.h)**:
  - `runtime::invalidate_host_input(buffer, bytes)` (`QURT_MEM_CACHE_INVALIDATE`, `QURT_MEM_DCACHE`): mandatory before reading host-written FastRPC input buffers if stale lines may reside in cDSP data caches.
  - `runtime::flush_data_cache()` (`QURT_MEM_CACHE_FLUSH_ALL`).

### 4.3 Asynchronous 2D User-Mode DMA (`DmaRing`)

[`runtime/dma_ring.h`](../benzene/dsp/runtime/dma_ring.h) implements a 64-descriptor (`DmaRing::kCapacity = 64`) hardware UDMA ring (`alignas(64)`):

- **Hardware descriptor bounds (`DmaDescriptor`)**:
  - `row_bytes`, `source_stride`, and `destination_stride` are **24-bit unsigned fields** (`DmaDescriptor::kStrideBits = 24`, `kMaximumStride = (1u << 24) - 1` = `16,777,215` bytes). Because `push_contiguous(dst, src, bytes)` delegates to `push(dst, src, bytes, 1, bytes, bytes)`, contiguous transfers are also bounded by `kMaximumStride`.
  - `rows` is a **16-bit unsigned field** (`rows_low` + `rows_high`, `<= 65,535`).
- **Cache-allocation bypass (`DmaBypass`)**: `kSource = 1`, `kDestination = 2`, `kBoth = 3` control L2 cache-allocation bypass on the source and destination sides (`kBoth` is standard for read-only DDR $\rightarrow$ VTCM weight streaming; reused mutable `kDdr` arenas pair `kDestination` on loads with `kSource` on stores so the DDR side remains L2-coherent).
- **Initialization & synchronization**:
  - Use `initialize(bypass)` for DDR-resident rings (`Resources::driver_ring`, `LaneRing`), `initialize_single(bypass)` when only one descriptor will be pushed without resetting the whole ring, and `initialize_with_scalar_stores(bypass)` if a ring structure itself resides in VTCM.
  - Callers must ensure `ring.depth() < DmaRing::kCapacity - 1` before `push` (used by `schedule::push_transfer`, which calls `ring.pop()` when full).
  - `pop()`, `drain()`, and `wait_through(sequence)` block via `dmpoll`; `try_wait_through(sequence)` polls once without blocking and returns `false` if `sequence` has not yet completed.

### 4.4 Session Resources, Thread Pool, and HMX Lock Coalescing

- **[`runtime/session.h`](../benzene/dsp/runtime/session.h)**:
  - `Session::open()` pins HVX/HMX/core/bus clocks to maximum performance corners with DCVS and sleep disabled, queries full VTCM capacity (8 MiB), acquires VTCM and HMX via `HAP_compute_res_acquire`, and returns `Result<Session::Owner>`.
  - `map_model(slot, fd, bytes)` / `unmap_model(slot)` manage up to `kModelSlots` (`16`) mapped `rpcmem` `.hexmodel` weight buffers (`model_mapped`, `model_base`, `model_bytes`).
  - `session.with_vtcm_bytes(bytes)` returns a shallow `Session` view with a clamped `vtcm_bytes()` budget (used by `schedule::Graph` to cap leaf schedules below graph-resident VTCM tensors).
  - `session.state<T>()` lazily constructs (via placement `new`) and caches up to 64 per-session singleton state objects, invoking `~T()` in reverse creation order when `Session::Closer` runs at `benzene_close`.
- **[`runtime/thread_pool.h`](../benzene/dsp/runtime/thread_pool.h) & [`synchronization.h`](../benzene/dsp/runtime/synchronization.h)**:
  - `run_parallel(session, thread_count, worker, job)` runs `worker(job, tid)` across `thread_count` threads (`tid = 0 .. thread_count - 1`, using the caller thread as `tid = 0` and persistent `"benzene_worker"` threads for `1..3` when `thread_count <= kHvxThreads`).
  - `run_parallel_with_driver(session, thread_count, worker, driver, job)` additionally dispatches `driver(job)` onto the dedicated persistent `"benzene_driver"` thread.
  - **`runtime::HmxHold`**: QuRT ties HMX lock ownership (`HAP_compute_res_hmx_lock` / `unlock`) to the acquiring thread (`"benzene_driver"`). Wrapping a multi-dispatch or multi-graph call in `const runtime::HmxHold hmx_hold(session);` causes the driver's first `session.lock_hmx()` to hold the lock across dispatches (turning intermediate `unlock_hmx()` / `lock_hmx()` pairs into relaxed-load no-ops) and dispatches a release onto `"benzene_driver"` when `~HmxHold()` exits.
  - `runtime::ExclusiveUse` provides a non-blocking atomic `0 -> 1` RAII try-lock (`if (!use.taken()) return std::unexpected(Error::kBadParameter);`) guarding non-reentrant per-session resources.

### 4.5 Compile-Time Toggleable Graph Profiling

[`runtime/measurement.h`](../benzene/dsp/runtime/measurement.h) defines `inline constexpr bool kMeasurement = BENZENE_MEASUREMENT;`:

- When `BENZENE_MEASUREMENT=OFF`, `Marks` aliases `UnmeasuredMarks` (empty `[[gnu::always_inline]]` methods) and `CallMeasurement` aliases `UnmeasuredCall` (stored with `[[no_unique_address]]`), compiling to zero instructions and zero bytes.
- When `BENZENE_MEASUREMENT=ON`, `GraphMarks` records QTimer ticks (19.2 MHz $\rightarrow$ ns), `HAP_perf_get_pcycles()`, and 8 hardware QuRT PMU counters (`QURT_PMUCNT0..7`) into `.bss`-resident buffers (never on the DSP heap) for nodes selected via `./benzene --names` and `./benzene --measure`.

---

## 5. Static Schedulers: `Primitive`, `Pipeline`, `Dataflow`, and `Graph` (`schedule/`)

### 5.1 `schedule::Primitive` and Signature-Reflected Storage Descriptors

A `Primitive` ([`schedule/primitive.h`](../benzene/dsp/schedule/primitive.h)) is any struct satisfying:

```cpp
template <class P, int kParts = 1>
concept Primitive = requires {
    { P::kEngine } -> std::convertible_to<Engine>; // Engine::kHmx or Engine::kHvx
} && (requires { typename detail::Signature<decltype(&P::template run<kParts>)>::Type; } ||
      requires { typename detail::Signature<decltype(&P::run)>::Type; });
```

Primitives declare no separate trait lists. Instead, `Pipeline` and `Dataflow` **reflect over the parameter types of `P::run`** (`detail::Signature`) to discover every buffer, weight transfer, held region, and thread-local scratch dependency at compile time:

| `run(...)` Parameter Type | Allowed Placement | Backing Descriptor ([`schedule/storage.h`](../benzene/dsp/schedule/storage.h)) | Semantics & Fields |
|---|---|---|---|
| `const Arguments &` | Driver / Workers | Schedule's `ArgumentsType` | Read-only runtime arguments (or bound `Placed<Values, ...>`) |
| `schedule::Unit` | Driver / Workers | Built-in | Work-unit index `unit.index` (`0 .. units - 1`) |
| `schedule::Part<kParts>` | Workers (`Pipeline` only) | `Stage<..., Split<kParts>>` | Sub-unit partition index `part.index` (`0 .. kParts - 1`) |
| `schedule::In<B, Access>` | Driver / Workers | `Buffer<T, kCount, kZeroFrom>` or `RingBuffer<T, kCount, kSlots>` | Read view of inter-stage VTCM ring slot (`in.data`; also `in.stride` for non-`Exact` `Dataflow` access patterns) |
| `schedule::Out<B>` | Driver / Workers | Same as `In<B>` | Write view of inter-stage VTCM ring slot (`out.data`; `nullptr` if an `Optional` consumer is skipped) |
| `schedule::Update<B>` | Driver / Workers (`Dataflow` only) | `RingBuffer` / dynamic buffer | In-place mutation of `B`'s slot ordered after `Out<B>` and any `In<B, BeforeUpdate>` readers |
| `schedule::Shared<B>` | Driver / Workers (`Dataflow` only) | Struct with `Element`, `kBytes`, `B::init(ptr, a)` | Read-only VTCM table initialized once at `Dataflow` startup (`shared.data`) |
| `schedule::When<C, In<...>>` | Driver / Workers (`Dataflow` only) | `C::active(a) -> bool` | Conditionally active input edge (`when.active`, `when.value`) |
| `schedule::Resident<W>` | **Driver only** | `Weights<kB, kByp>`, `BoundedWeights<kMaxB, kByp>`, or `ProgressiveWeights<kMaxB, kByp>` | Driver-DMA'd VTCM weights (`w.data`, `w.bytes`). Whole weights define `W::source(a)`; bounded add `W::bytes(a)`; progressive (`Pipeline` only, max 1) define `W::transfers(a)` & `W::transfer(a, i)` and support `w.wait(i)` |
| `schedule::Streamed<W>` | **Driver only** (`Pipeline` in `Graph`) | `W : Stream<kBypass>` | Multi-slot VTCM stream started by `Graph` `Start<W, ...>` (`w.data`, `w.segment`); defines `Source`, `transfers(src, seg)`, `transfer(src, seg, t)`, `segment(a, unit)`, and slot geometry |
| `schedule::HeldIn<R>` / `schedule::HeldOut<R>` | Driver / Workers (`Pipeline` in `Graph`) | `R : Region<T, kCount>` | Cross-pipeline VTCM region pinned by the enclosing `Graph` (`held.data`) and automatically promoted to `Reads<R>` / `Writes<R>` / `Updates<R>` graph edges |
| `schedule::Local<S>` | **Workers only** | `Scratch<T, kCount>` (DDR) or `Staging<T, kCount>` (VTCM) | Per-worker-thread private storage (`local.data`), 128 B-padded per thread (`4` copies). `Staging<T, 0>` (`Pipeline` only, max 1) sizes VTCM dynamically via `S::count(a)` |

**Worker-thread UDMA lanes ([`schedule/lane.h`](../benzene/dsp/schedule/lane.h))**: Driverless HVX primitives that stream their own tiles (such as `primitives::gemv::Multiply` and `StagedIm2col`) take `Local<schedule::LaneRing>` (`Scratch<runtime::DmaRing, 1>`) and `Local<Slots>` (`LaneSlots<kSlotBytes, kSlots>` or a dynamic `Staging<uint8_t>` defining `kSlots` and `slot_bytes(a)`) and construct `schedule::Lane lane(*lane_ring.data, slots, [a,] bypass);`.

### 5.2 `schedule::Pipeline` — Linear Multistage Driver/Worker Execution

[`schedule/pipeline.h`](../benzene/dsp/schedule/pipeline.h) chains `1` to `8` (`kMaximumStages`) stages across `units` work units:

```cpp
template <class Arguments, class StageChain, class... Units>
using Pipeline = ...;

template <class Arguments, class Primitive, class Units = Primitive>
using WorkerPipeline = Pipeline<Arguments, Chain<Stage<Primitive, OnWorkers<0>>>, Units>;
```

Each stage in `schedule::Chain<Stages...>` has the form `schedule::Stage<PrimitiveOrFuse, Options...>` ([`schedule/options.h`](../benzene/dsp/schedule/options.h)):

- **Thread placement & priority**: Exactly one of `OnDriver<kPriority>` or `OnWorkers<kPriority>`. Priorities within the driver set and within the worker set must be distinct; stages are tried in descending `kPriority` order (`consteval priority_order`).
- **Inter-stage ring buffering**: `Ring<kDepth>` (`kDepth >= 1`) on every stage except the last. If buffer `B` is produced at stage $p$ and last consumed at stage $c$, its VTCM ring depth is $\sum_{s=p}^{c-1} \text{kRings}[s]$. Buffers with `kZeroPaddingFrom < kCount` have their tail vectors zeroed once before execution.
- **Intra-unit worker splitting**: `Split<kParts>` (worker stages only) divides each work unit into `kParts` sub-items passed as `Part<kParts>` to `P::template run<kParts>`; downstream stages observe the unit as ready once all `kParts` complete.
- **Optional suffix stages & intra-stage fusion**: `Optional` stages must form a contiguous suffix of `Chain<...>` controlled by `Units::stages(a)`; `Fuse<P1, P2, ...>` executes multiple same-engine primitives back-to-back within one stage claim.
- **Compile-time enforcement & driverless fast path**: `Pipeline` `static_assert`s engine–thread agreement (`kHmx` on driver, `kHvx` on workers), storage–thread agreement (`Resident`/`Streamed` on driver, `Local` on workers), single-producer buffer lifetimes, and `VtcmLayout` fit (`<= 8 MiB`). When all stages are on workers and no weight streams exist (`kDriverless`), `Pipeline` skips the driver thread and HMX lock entirely—and for single-stage pipelines (`!kChained`), claims parts with a single `atomic_ref::fetch_add(1)` and zero completion bitmaps.

### 5.3 `schedule::Dataflow` — Multi-Rate Spatial DAG Fusion in VTCM

[`schedule/dataflow.h`](../benzene/dsp/schedule/dataflow.h) executes arbitrary acyclic producer–consumer networks of strip or tile primitives concurrently inside VTCM (`Dataflow<Arguments, Chain<Nodes...>, Policy>`):

- **Nodes ([`schedule/dataflow/nodes.h`](../benzene/dsp/schedule/dataflow/nodes.h))**: `schedule::Node<PrimOrFuse, OnDriver<p> | OnWorkers<p>, Options...>` where options include:
  - `Tag<T>`: Names the node for explicit ordering edges (defaults to `Primitive` when omitted; all tags in a `Dataflow` must be unique).
  - `Needs<After<Target>, When<Cond, After<Target>>...>`: Enforces unit-wise ordering without a data buffer.
  - `Boost<kHighPriority, DriverTarget, kLead>`: Inserts an elevated worker scheduling pass whenever the node is fewer than `kLead` units ahead of `DriverTarget`, preventing HVX workers from starving HMX on deep pipelines.
- **Buffers & multi-rate access patterns ([`schedule/dataflow/buffers.h`](../benzene/dsp/schedule/dataflow/buffers.h), [`patterns.h`](../benzene/dsp/schedule/dataflow/patterns.h), [`memory.h`](../benzene/dsp/schedule/dataflow/memory.h))**:
  - Buffers may be fixed-size `RingBuffer<T, kCount, kSlots>` or runtime-shaped structs defining `Element`, `kDepth` (or `depth(a)`), and `stride(a)` (plus optional `kPlanes`, `active(a)`, `init(ptr, a)`). All VTCM regions in `Dataflow` are aligned to `kRegionAlignment = 2048` bytes.
  - Input access mappings `In<B, Access>` decouple producer and consumer unit rates:
    - `Exact` (default 1:1 unit correspondence),
    - `Stencil<kLeft, kRight>` (alias for `Downsample<1, kLeft, kRight>`, e.g., 3-row `1, 1` halo),
    - `Downsample<kFactor, kLeft, kRight>` (strided spatial reduction),
    - `Upsample<kFactor>` (integer spatial expansion),
    - `Window<M>` (arbitrary monotonic interval `[M::first(a, i), M::needed(a, i))` with binary-searched reader release), and
    - `BeforeUpdate` (reads the pre-`Update<B>` value of a buffer before an in-place residual/accumulation node mutates it).
- **Compile-time wiring checks, deadlock verification, and spatial windowing**:
  - `Wiring` rejects cyclic dependencies, missing/duplicate writers, and invalid storage roles at compile time. For non-uniform multi-rate graphs, `verify_can_finish` simulates progress before launch and caches validated shape/depth/guard keys per session (`CanFinishCache`).
  - If `Policy` defines `kWindowQuantum`, `extent(a)`, and `window(a, first, step)` ([`schedule/dataflow/window.h`](../benzene/dsp/schedule/dataflow/window.h)), `Dataflow` satisfies `ElasticSchedule`: whenever the full-frame working set exceeds `session.vtcm_bytes()`, it automatically partitions the spatial extent into maximal VTCM-fitting windows and executes them sequentially.

### 5.4 `schedule::Graph` — Whole-Model Control Flow, Liveness, and Memory Planning

[`schedule/graph.h`](../benzene/dsp/schedule/graph.h) composes `Schedule`s (`Pipeline` and `Dataflow`), scalar `Serial` steps, and asynchronous `Start` streams into a statically analyzed model graph:

```cpp
template <class A, LayoutOf<A> L, EntrySequence S>
    requires Sizing<L, A, S>
using Graph = ...;
```

`L::planned()` must return a `constexpr A` holding representative reference dimensions (for example, `480 × 640`, `1024` keypoints in SuperPoint).

#### Given vs. Placed Tensors and Ports ([`schedule/graph/tensors.h`](../benzene/dsp/schedule/graph/tensors.h), [`placement.h`](../benzene/dsp/schedule/graph/placement.h))

- **Given (external) tensors** define `using Element = T; static [const] T * address(const A & a);`. They resolve directly to caller-supplied or persistent `State`-owned pointers and are excluded from graph arena allocation.
- **Placed tensors** inherit `schedule::Tensor<Element, Memory>` (`Memory::kChosen` [default], `Memory::kVtcm` [pinned], or `Memory::kDdr` [forced to DDR]), `schedule::Region<Element, kCount>` (implicitly pinned in VTCM when referenced via `HeldIn`/`HeldOut`), or `schedule::Stream<kBypass>` (VTCM multi-slot stream).
  - Adding `static constexpr bool kAnchor = true;` to a `Memory::kChosen` tensor prioritizes it ahead of ordinary candidates during VTCM packing.
  - Every placed tensor is sized (rounded up to 128 B) via `T::kCount`, `T::bytes(a)`, `L::bytes(a, const T *)`, or—for held regions that absorb remaining VTCM slack—elastic `L::bytes(a, const T *, size_t room)` (stream slots use `kSlots`/`kSlotBytes`, `W::slots(a)`, or `L::slots(a, const W *)`).
- **Port bindings (`Placed` / `PlacedIf` / `If` / `PagedPort`)**:
  - Schedules and `Serial` functors declare decoupled port types (`struct Input { using Element = _Float16; };`) wrapped in `schedule::Placed<Values, Edges...>` or `schedule::PlacedIf<Values, schedule::If<kPresent, Edge>...>`, where each `Edge` is `Reads<Port>`, `Writes<Port>`, `Updates<Port>`, or `Sized<Region>`.
  - Inside `run`, bound pointers and metadata are accessed via `a.read<Port>()`, `a.write<Port>()` (valid for both `Writes` and `Updates`), `a.bytes<Region>()`, and—when `Port` inherits `schedule::PagedPort`—`a.in_vtcm<Port>()`.

#### Graph Control-Flow Entries ([`schedule/graph/nodes.h`](../benzene/dsp/schedule/graph/nodes.h), [`binding.h`](../benzene/dsp/schedule/graph/binding.h))

| Entry Template | Purpose & Contract |
|---|---|
| `Sequence<Entries...>` | Executes `Entries...` in order, short-circuiting on error `Status` or `Break`. |
| `Bound<Schedule, V, Tensors...>` | Binds `Schedule::ArgumentsType`'s ports positionally to `Tensors...` and supplies `Values` via `V::of(scope, loop_indices...)` (use `schedule::Value<Values>` to forward the enclosing `Values` unchanged). Also accepts `Either<Cond, Schedule1, Schedule2>`. |
| `Serial<F>` | Runs single-threaded `F::run(placed)` (`void`) or `F::run(session, placed)` (`runtime::Status`) on the control thread. |
| `Start<StreamW, V, SourceTensors...>` | Starts asynchronous weight/KV streaming into `StreamW`; `V::of(...)` returns `StreamFeed<StreamW>{source_values, segments}` with optional `SourceTensors...` bound into `StreamW::Source`. Subsequent leaf schedules automatically refill `StreamW` slots on the driver ring. |
| `With<V, Entries...>` | Opens a nested argument scope holding the return value of `V::of(outer_scope, loop_indices...)` across `Entries...`. |
| `Repeat<R, Entries...>` & `Break<C>` | Loops `0 .. R::count(scope) - 1`, appending the `int` loop index to inner `of` / `count` calls (`R::count(L::planned())` weights compile-time traffic estimates). `Break<C>` exits the enclosing `Repeat` when `C::taken(placed)` returns `true`. |
| `Either<C, First, Second>` | Evaluates `C::usable([session,] placed)` (`bool` or `Result<bool>`) at runtime while taking the liveness union and max usage of both branches at compile time. Derive `C` from `schedule::InputCondition` when `C::usable` depends solely on scalar inputs so dynamic VTCM planning only budgets the taken branch. |

**`of()` vs. `plan()` rule**: If a value provider `V::of(...)` reads runtime tensor contents (e.g., `const Placed<GraphValues, Reads<SelectedCounts>> &`), it **must** also provide `static Values plan(const GraphValues &)` reading only inputs and `Sized<R>` edges for the pre-execution VTCM planning pass (`binding.h:88-100`).

#### Bidirectional VTCM Layout and Capped DDR Arena Reuse

1. **Compile-time liveness & VTCM selection (`Liveness` + `GraphPlacement` + `arena`)**:
   - `Liveness` performs backward dataflow analysis across sequences, `With` scopes, `Either` branches, `Repeat` fixed-point loops, and `Start`-to-consumer stream lifetimes (up to `arena::kMaximumTensors = 64` placed tensors).
   - Using sizes at `L::planned()`, `arena::chosen` evaluates both `Order::kBusiest` (traffic density) and `Order::kSmallest` greedy packings within `8 MiB`, keeping whichever eliminates more DDR byte traffic (`bytes * uses`) while respecting pinned tensors and leaf `step_bytes` budgets.
2. **Zero-collision top-down / bottom-up VTCM partitioning**:
   - Graph-placed VTCM tensors are assigned downward from the 2 KiB-aligned **top** of VTCM (`top - placement.end[t]`).
   - Leaf `Pipeline` and `Dataflow` executions are passed `session.with_vtcm_bytes(total - extents[kClass])` and allocate upward from the **bottom** of VTCM (`session.vtcm() + offset`).
   - At runtime, if actual tensor sizes fit the compile-time plan, `place_as_planned` resolves all addresses in straight-line code; otherwise `[[gnu::noinline, gnu::cold]] place_by_fit` repacks dynamically.
3. **Max-tensor-capped DDR arena stacking (`arena::stack` & `choose_slots`)**:
   - Non-VTCM tensors (`kOutsideSet`) are packed in descending runtime byte-size order into non-overlapping stacks, **capping each stack at the runtime byte size of the largest single DDR tensor** (`cap`). This prevents monolithic >100 MiB power-of-two FastRPC IOVA mappings from failing under `dma-buf` fragmentation while cutting `MMAP` chunk counts and peak heap by 16%–63%.
   - `GraphMemory` (stored in `session.state<GraphMemory>()`) retains `GrowingArray<uint8_t>` arenas across calls and matches stacks to existing capacities via best-fit `choose_slots`, eliminating inter-call `MUNMAP`/`MMAP` stalls.

---

## 6. Composing Primitives, Kernels, Operators, Models, and FastRPC Entrypoints

### 6.1 Concept-Constrained Primitives (`primitives/`)

Multi-stage operator families under [`benzene/dsp/primitives/`](../benzene/dsp/primitives) separate geometry/accessor concepts (`layout.h`) from stage implementations (`im2col.h` / `stream.h`, `multiply.h`, `write.h`):

1. **Define a `Shape` base and `Layout` concepts** (e.g., [`primitives/convolution_w8a8/layout.h`](../benzene/dsp/primitives/convolution_w8a8/layout.h), [`primitives/gemm_w8a8/layout.h`](../benzene/dsp/primitives/gemm_w8a8/layout.h)):
   - `Shape<...>` computes compile-time constants (`kKTiles`, `kColumnBlocks`, `kColumnBlockBytes`, `kActivationBytes`) and validates channel/stride invariants via `static_assert`.
   - `Layout<L, A>` constrains static accessor functions (`L::input(a)`, `L::stream(a)`, `L::column_scales(a)`, etc.) with `requires` clauses—keeping `primitives/` completely independent of `schedule::Graph` port types.
2. **Implement decoupled `Primitive` structs**:
   - **Worker input stage (`Engine::kHvx`)**: Packs or dynamically quantizes input rows/pixels into `Out<Activations<L>>` (e.g., `primitives::convolution_w8a8::Im2col`, or `StagedIm2col` selected automatically in [`kernels/convolution_int8.h`](../benzene/dsp/kernels/convolution_int8.h) when input bytes per work unit reach `kLeastStagedUnitBytes = 40 * 1024`).
   - **Driver compute stage (`Engine::kHmx`)**: Declares a nested `Weights` / `ProgressiveWeights` descriptor (or takes `Streamed<SliceStream>`) and runs HMX accumulation from `In<Activations<L>>` (or `HeldIn<ChunkTiles<L>>`) into `Out<Sums<L>>`. With `ProgressiveWeights`, unit `0` overlaps UDMA arrival with HMX compute by calling `weights.wait(block + count - 1)` per column-block pair while units `1+` run at full speed ([`primitives/convolution_w8a8/multiply.h`](../benzene/dsp/primitives/convolution_w8a8/multiply.h)).
   - **Worker epilogue stage (`Engine::kHvx`)**: Dequantizes `In<Sums<L>>`, fuses bias, residual addition, ReLU/SiLU/GELU, or next-layer SmoothQuant scaling + `amax` tracking via a policy concept (`convolution_w8a8::Writer`: `ToRows`, `ToTransposed`, `Scaled<W>`), and issues 128 B-aligned or tail-predicated stores.

### 6.2 Port-Separated Kernel Schedules and VTCM Run Splitting (`kernels/`)

Headers in [`benzene/dsp/kernels/`](../benzene/dsp/kernels) bind `primitives/` onto `Pipeline` or `Dataflow` using the **port-separated `Values` + `Uses` idiom** (see [`kernels/gemv.h`](../benzene/dsp/kernels/gemv.h) and [`kernels/gated_delta_rule.h`](../benzene/dsp/kernels/gated_delta_rule.h)):

```cpp
// Pattern from dsp/kernels/gemv.h
struct Values {
    Format format;
    int k;
    int n;
    const uint8_t * stream;
    const float * column_scales;
    const float * gamma;
    float epsilon;
    const _Float16 * row_smoothing;
    Epilogue epilogue;
    const float * output_smoothing;
};

struct InputRow    { using Element = float; };
struct InputHalves { using Element = _Float16; };
struct OutputRow   { using Element = float; };
struct RowCodes    { using Element = Codes; };

template <RowKind kRow>
using RowPort = std::conditional_t<kRow == RowKind::kHalves, InputHalves, InputRow>;

template <RowKind kRow, bool kAccumulate>
using Uses = schedule::Placed<
    Values,
    schedule::Reads<RowPort<kRow>>,
    std::conditional_t<kAccumulate, schedule::Updates<OutputRow>, schedule::Writes<OutputRow>>,
    schedule::Updates<RowCodes>>;
```

- **Compile-time VTCM column-block splitting (`Runs<L>`)**: When a convolution's full weights plus `kRing` activation/sum buffers exceed VTCM, [`kernels/convolution_w8a8.h`](../benzene/dsp/kernels/convolution_w8a8.h) (`Runs<L>::kRunBlocks` within a `6800 KiB` budget) and [`kernels/convolution_fp16.h`](../benzene/dsp/kernels/convolution_fp16.h) (`7 MiB` budget) compute the maximal even number of column blocks per pass at compile time and expose `kRuns<L>` and `run_arguments<L>(a, run)`.
- **Chunked weight streaming (`StreamSchedule`)**: For multi-megabyte LLM and ViT projections, [`kernels/gemm_w8a8.h`](../benzene/dsp/kernels/gemm_w8a8.h) pairs double-buffered `SliceStream` (`Streamed<W>`) with VTCM-held `ChunkTiles<L>` (`HeldIn<R>`) so normalized activation chunks stay in VTCM while weight slices stream through two VTCM slots.
- **Layout-partitioned static INT8 CNN families**: Static-INT8 2D CNN schedules separate by layout and execution model across [`kernels/convolution_int8.h`](../benzene/dsp/kernels/convolution_int8.h) (DDR HWC `im2col` `Pipeline`s), [`kernels/cnn_int8.h`](../benzene/dsp/kernels/cnn_int8.h) (multi-rate `Dataflow` streaming graphs over VTCM tiles), and [`kernels/planar_int8.h`](../benzene/dsp/kernels/planar_int8.h) (whole-stage `Pipeline`s over blocked-planar maps covering resident weight streams, streamed/fused `Conv1x1` with matched-scale saturating residual add or overlapped pair/tile-chunk DMA store, `Conv3x3Single` [3-plane or zero-copy-center] and block-diagonal HMX grouped 3×3, grouped 2D, Toeplitz 7×7 depthwise with optional pre-expanded weights, row-streamed RGB 3×3 / 7×7 stems, pooling, 2× resize/rearrange, and fused `ActMode` LUT / fast saturating add stages).

### 6.3 Graph Operator Adapters and Partial-Write Edges (`operators/`)

[`benzene/dsp/operators/`](../benzene/dsp/operators) wraps `kernels/` into `schedule::Graph` composite entries:

- **Optional ports with `PlacedIf` + `schedule::If`**: In [`operators/w8a8_maps.h`](../benzene/dsp/operators/w8a8_maps.h) and [`operators/fp16_maps.h`](../benzene/dsp/operators/fp16_maps.h) (as well as [`vision_transformer/qkv.h`](../benzene/dsp/models/modules/vision_transformer/qkv.h)), optional ports (`InputAmax`, `OutputAmax`, `Residual`, `Second`, `QkvPositions`, `QkvGates`) are conditionally included via `schedule::PlacedIf<Values, ..., schedule::If<kPresent, schedule::Reads<Port>>>` rather than duplicating `Placed` specializations.
- **Declaring multi-pass partial writes as `Updates<T>`**: When `ConvolutionEntries` expands `kRuns<S>` passes over output channels, pass `kRun == 0` uses `schedule::Writes<Output>` while passes `kRun > 0` switch to `schedule::Updates<Output>` (`OutputEdge<T, (kRun > 0)>`). Similarly, when multiple `Bound` nodes write disjoint channel planes or chunks into one concatenation tensor, precede them with `schedule::Serial<DeclareTensors<Values, CatTensor>>` (`Writes<CatTensor>` no-op, [`models/modules/cspnext/graphs.h`](../benzene/dsp/models/modules/cspnext/graphs.h)) and mark each partial writer `Updates<CatTensor>` so backward liveness preserves earlier parts.
- **Runtime strip vs. raster dispatch**: [`operators/int8_maps/convolution.h`](../benzene/dsp/operators/int8_maps/convolution.h) (`CodesEntry`) emits `schedule::Either<StripTiles<L>, StripSchedule, RasterSchedule>` whenever `L::kStripRows > 0`, selecting strip tiling when runtime dimensions satisfy `StripTiles::usable(a)`.

### 6.4 Assembling Model Graphs, Persistent State, and FastRPC Wrappers (`models/`, `rpc/`)

1. **Resolve `.hexmodel` weight references safely ([`models/modules/layer_weights.h`](../benzene/dsp/models/modules/layer_weights.h))**:
   - Never index `session.model_base(slot)` with unvalidated host offsets. Use `mapped_region_in_model`, `layer_in_model`, `parts_in_model`, or `layers_in_model<kStride>` to verify `session.model_mapped(slot)` and `offset + bytes <= session.model_bytes(slot)`.
2. **Isolate model internals in an anonymous namespace**:
   - Place all `GraphValues`, `GraphLayout` (`planned()`), `Tensor` / Given-tensor structs, `ValueProvider` structs (`of()` / `plan()`), sub-schedules, and `using ModelGraph = schedule::Graph<...>;` inside `namespace { ... }` in the model's `.cpp` file (see [`models/superpoint/superpoint.cpp`](../benzene/dsp/models/superpoint/superpoint.cpp) and [`models/xfeat/xfeat.cpp`](../benzene/dsp/models/xfeat/xfeat.cpp)).
   - For tile-paged CNN `Dataflow` stages that can operate either directly on VTCM tensors or via DMA tile rings from DDR, derive ports from `schedule::PagedPort` and gate `ReadMap` / `WriteMap` with `static bool active(const auto & a) { return !a.template in_vtcm<Port>(); }` ([`primitives/cnn_int8/tiles.h`](../benzene/dsp/primitives/cnn_int8/tiles.h)).
3. **Manage cross-graph state, `GraphUse`, and `HmxHold`** (see [`models/rtdetrv2/rtdetrv2.cpp`](../benzene/dsp/models/rtdetrv2/rtdetrv2.cpp)):
   - Retrieve persistent buffers or KV caches via `State * state = session.state<State>();` (guarded by `runtime::ExclusiveUse` if stateful across RPCs, as in `cosmos3_edge::LanguageModelState`).
   - Acquire `const schedule::GraphUse use(session);` and check `if (const auto st = use.status(); !st) return st;` once per RPC call, invalidate host-written input buffers via `runtime::invalidate_host_input(...)` (either before `Graph::run` or as an initial `Serial` entry), hold `const runtime::HmxHold hmx_hold(session);` across multi-graph calls, and invoke `ModelGraph::run(use, values)`.
4. **Expose thin C-linkage FastRPC wrappers ([`rpc/rpc_helpers.h`](../benzene/dsp/rpc/rpc_helpers.h), [`rpc/rtdetrv2_calls.cpp`](../benzene/dsp/rpc/rtdetrv2_calls.cpp))**:
   - Include `"dsp/rpc/rpc_helpers.h"` (which defines `#define __QAIC_HEADER_EXPORT __attribute__((visibility("default")))` prior to `"benzene.h"`).
   - Convert `remote_handle64` via `session_from_handle(handle)`, validate non-null pointers, dimension bounds, reference array length against `benzene::protocol::<model>::kReferences`, and exact sequence lengths via overflow-safe `same_length(len, expected)` (`return AEE_EBADPARM;` on mismatch), then delegate to `return aee_code(model::run(*session, arguments));`.

---

## 7. Programming Guidelines and Conventions

### 7.1 Freestanding C++23 and Toolchain Rules

- **Allowed standard headers**: Freestanding and header-only utilities only—`<array>`, `<atomic>`, `<bit>`, `<climits>`, `<cmath>` (compile-time/builtin intrinsics only), `<concepts>`, `<cstddef>`, `<cstdint>`, `<cstdlib>`, `<cstring>`, `<expected>`, `<limits>`, `<memory>` (`std::unique_ptr`, `std::construct_at`), `<new>`, `<string_view>`, `<tuple>`, `<type_traits>`, `<utility>`.
- **Banned language and library features**:
  - No exceptions (`-fno-exceptions`), no RTTI (`-fno-rtti`), no `libc++`-backed containers or streams (`std::vector`, `std::string`, `std::map`, `std::function`, `<iostream>`).
  - No `operator new` or `operator delete`: allocate exclusively via [`runtime/heap.h`](../benzene/dsp/runtime/heap.h) (`memalign` / `free`) or `session.state<T>()`.
  - No thread-safe local statics or exit-time static destructors (`-fno-threadsafe-statics -fno-c++-static-destructors`): global/static objects must be `constexpr` or `constinit` and trivially destructible; heap-owning state must live in `session.state<T>()`.
  - No `.cpp` files directly in `benzene/dsp/` (place sources in `runtime/`, `scalar/`, `vector/`, `models/<name>/`, or `rpc/` and register them in [`benzene/dsp/CMakeLists.txt`](../benzene/dsp/CMakeLists.txt)).

### 7.2 Symbol Visibility, Linkage, and Translation-Unit Hygiene

- All C++ sources compile with `-fvisibility=hidden -fvisibility-inlines-hidden` ([`benzene/dsp/CMakeLists.txt`](../benzene/dsp/CMakeLists.txt)); do not add `#pragma GCC visibility` blocks unless overriding external headers, and never export symbols other than QAIC entrypoints in `dsp/rpc/`.
- Define all `.cpp`-local parameter structs, layouts, tensors, primitives, and schedules inside an anonymous `namespace { ... }`, and keep graph translation units modular (`1` `schedule::Graph` per `.cpp`). Giving internal types internal linkage lets LTO customize register calling conventions, inline `start` / `driver_main` helpers, and keep `.dynsym` and `.got` compact ([dsp-performance-notes.md §5.3.3](dsp-performance-notes.md#533-header-type-visibility-and-lto-internalization)).
- Preserve strict architectural layer boundaries: `schedule/`, `primitives/`, `kernels/`, and `operators/` must never include [`benzene/protocol.h`](../benzene/include/benzene/protocol.h), and `primitives/`, `kernels/`, `operators/`, and new or modified `models/` TUs must route vector/matrix instructions and heap allocations through `vector/`, `tile/`, and `runtime/` rather than raw `Q6_*` intrinsics, inline assembly, or manual `memalign`/`malloc` calls.
- Audit exported dynamic symbols after adding headers or entrypoints:
  ```bash
  hexagon-readelf --dyn-syms -W build/benzene/pkg/lib/libbenzene_skel.so | c++filt
  ```

### 7.3 Formatting, Naming, Template Vocabulary, and Profiler-Aware Type Names

- **Formatting ([`benzene/.clang-format`](../benzene/.clang-format))**:
  - `BasedOnStyle: Google`, `IndentWidth: 4`, `ColumnLimit: 120`, `AccessModifierOffset: -2`.
  - **`PointerAlignment: Middle`**: Always place spaces on both sides of `*` and `&` (`uint8_t * ptr`, `const Session & session`, `const uint8_t * __restrict src`).
  - Begin every header with `#pragma once` on line 1; do not add trailing `// namespace ...` comments (`FixNamespaceComments: false`).
  - **Include block order** (`SortIncludes: Never`, `IncludeBlocks: Preserve`, separated by blank lines):
    1. Matching header in `.cpp` files (`#include "dsp/..."`)
    2. Standard C / C++ headers (`<...>`)
    3. Hexagon SDK / QuRT / FastRPC headers (`<AEEStdErr.h>`, `<hexagon_types.h>`, `<qurt.h>`, etc.)
    4. Project headers (`"dsp/..."`, `"benzene/protocol.h"`)
- **Identifier naming**:
  - Types, structs, classes, concepts, and enum names: `PascalCase` (`StreamWriteRows`, `InputCondition`, `DmaRing`).
  - Constants, non-type template parameters, and enumerators: `kPascalCase` (`kTileBytes`, `kRowBlocks`, `Engine::kHmx`, `Error::kNoMemory`).
  - Functions, methods, variables, and public struct fields: `snake_case` (`vtcm_bytes`, `run_parallel_with_driver`, `row_scales`).
  - Private class data members: trailing underscore `snake_case_` (`vtcm_`, `capacity_`, `tail_`).
  - Single-letter template parameter conventions: `A` (`Arguments`/`Uses`), `L` (`Layout`), `G` (`Tiling`), `W` (`Weights`/`Stream`/`Writer`), `B` (`Buffer`), `R` (`Region`/`Requantization`/Repeat counter), `S` (`Shape`/`Scratch`/`Sequence`), `V` (`Values`/Value provider), `C` (`Condition`/`Context`).
- **Profiler-aware type naming**:
  - [`schedule/graph/names.h`](../benzene/dsp/schedule/graph/names.h) (`GraphNamesOf`) extracts C++ type names from `__PRETTY_FUNCTION__` at `consteval` time (stripping lowercase namespaces and `(anonymous namespace)::`) to build the hierarchical node paths reported by `./benzene --names` and `./benzene --measure`. Choose concise, descriptive type names for `GraphLayout`s, `ValueProvider`s (`V`), `Serial` functors, `Repeat` counters, `Either` conditions, `First` stage primitives, and placed `Tensor`s.
- **Self-documenting types over comments**:
  - Do not write redundant comments restating code. Express structural contracts through C++20 `concept`s, `requires` clauses, directional edge wrappers (`Reads`, `Writes`, `Updates`), and clear prose `static_assert` messages. Reserve comments for non-obvious hardware or compiler constraints (such as 16-bit `l2fetch` field limits or `-fno-lto` isolation rationale).

### 7.4 Error Propagation and Session Lifecycle Discipline

- Propagate errors exclusively via `runtime::Status` and `runtime::Result<T>` (`if (const runtime::Status st = ...; !st) return st;`), translating to `AEEResult` only at the `dsp/rpc/*_calls.cpp` boundary via `runtime::aee_code(...)`.
- Store all persistent allocations in `session.state<T>()` (never in process-global pointers that leak across sessions), guard mutable cross-call model states with `runtime::ExclusiveUse`, and never shrink or free-before-reallocating workspace arenas mid-call.

### 7.5 Hexagon v75 Hardware, Linker, and LTO Performance Rules

1. **Align DDR buffers to 128 B cache lines—never 4096 B pages**: Page-aligned DDR activation traffic contends with non-coherent UDMA weight reads (`+63%` `UDMA_NONCOHERENT_RD_CYCLES`, `+11%` stage latency; [dsp-performance-notes.md §3.3.1](dsp-performance-notes.md#331-weight-dma-slowdown-under-4096-b-ddr-page-alignment)).
2. **Keep scalar-accessed buffers in DDR and high-reuse HVX buffers in VTCM**: Scalar loads/stores to VTCM bypass scalar L1/L2 caches and run slower than cached DDR, whereas high-reuse HVX buffers in VTCM eliminate L2/AXI traffic ([§3.2](dsp-performance-notes.md#32-vtcm-vs-ddr-placement-strategy)).
3. **Audit head-major strides against the unhashed 128 KB L2 set period**: The 1 MB, 8-way, 128 B-line L2 cache indexes physical address bits `16:7` without hashing. When head-major Q/K/V strides alias >8 ways onto the same sets, use zero-bloat K/V head striping ([`head_stripes.h`](../benzene/dsp/models/modules/vision_transformer/head_stripes.h)) within the 24-bit 2D DMA stride limit—never buffer-bloating padding, which triggers DTLB thresholds beyond ~6–8 concurrent large pages ([§3.1.3](dsp-performance-notes.md#313-head-major-qkv-set-overflow-and-kv-head-striping), [§3.4.1](dsp-performance-notes.md#341-dtlb-and-jtlb-threshold-behavior)).
4. **Hoist loop bounds, strides, and pointers into local variables with `__restrict`**: Prevents alias-induced scalar reloads and DDR-backed HVX vector register spills (`r29`-relative `vmem` stores/loads; [§4.1.1](dsp-performance-notes.md#411-vector-register-spills-to-stack), [§5.3.4](dsp-performance-notes.md#534-pointer-aliasing-and-wrapper-struct-abi-lowering)).
5. **Outline heavy HVX compute loops with `[[gnu::noinline]]` when inlining into `worker_main` increases spills, and track `HVX_PKT`**: Judge vector codegen by `HVX_PKT` (`0x111`) and stack `HVXLD_L2`/`HVXST_L2` deltas on hardware rather than total scalar+vector packet count alone ([§4.2](dsp-performance-notes.md#42-kernel-inlining-vs-out-of-line-partitioning), [§4.3](dsp-performance-notes.md#43-hvx-unit-sharing-and-packet-contention)).
6. **Keep dispatch `of()` builders under LLVM's LTO inline threshold (`87`) and inter-dispatch paths free of `memcpy@plt`**: Compute derived tiling geometry lazily inside kernel helpers and keep `Values` structs compact so `{}` initialization and argument passing never emit cold out-of-line calls or PLT `memset`/`memcpy` after multi-million-cycle kernels evict L1/L2 ([§5.3.1](dsp-performance-notes.md#531-callsite-inlining-thresholds-on-dispatch-helpers), [§6.3](dsp-performance-notes.md#63-inter-dispatch-control-path-overhead)).
7. **Avoid pointer-relocated static tables and cold `.rodata` bitset loops**: Pointer tables grow `.data.rel.ro` and can push `.got`/`.got.plt` across a 4 KB page boundary (`PAGE_CROSS_REPLAY`); use flat byte arrays plus integer offsets (as in `GraphNamesOf`), fold subproblem indices as template parameters, and keep instrumentation hooks unconditional outside status-conversion helpers to avoid LTO's 2% entry-frequency cold-block cutoff ([§3.4.2](dsp-performance-notes.md#342-three-sources-of-page-crossing-replays-page_cross_replay), [§5.3.2](dsp-performance-notes.md#532-ltos-2-entry-frequency-cold-block-cutoff), [§6.4](dsp-performance-notes.md#64-cold-single-threaded-setup-and-planning-code)).

### 7.6 Implementation and Verification Checklist

1. **Tile & Primitive Correctness**:
   - Confirm HMX tile geometry (`2048 B` tiles; FP16 row-pair interleave or INT8 4-row quad packing; `clear_*_accumulator()` called on the driver thread) and verify 2D UDMA fields (`<= kMaximumStride`, `rows <= 65535`) and `l2fetch` fields (`<= 0xFFFF`).
   - Hoist hot-loop bounds/pointers into local `__restrict` variables and inspect `hexagon-llvm-objdump -d` for unintended `r29`-relative `vmem` spills.
2. **Schedule & Graph Wiring**:
   - Place `Engine::kHmx` primitives on `OnDriver<p>` and `Engine::kHvx` primitives on `OnWorkers<p>` with distinct priorities per thread group.
   - Use `Updates<T>` (not `Writes<T>`) for multi-run/multi-chunk partial tensor writes, `PlacedIf` + `schedule::If` for optional ports, and provide `V::plan(const GraphValues &)` whenever `V::of(...)` reads runtime tensors.
3. **Hygiene, Build, and Verification**:
   - Wrap `.cpp`-internal types in `namespace { ... }`, format with `hexagon-clang-format` / `clang-format >= 18` ([`benzene/.clang-format`](../benzene/.clang-format)), and build via `benzene/build.sh`.
   - Validate numerical accuracy / bit-exactness offline via `dsp2x86/build.sh` and on-device via `benzene.models.<model>.checks.*`.
   - Profile with `BENZENE_MEASUREMENT=ON benzene/build.sh` (`./benzene --names` and `./benzene --measure`), evaluating coupled stages together in `-falign-functions=64` ABBA runs ([dsp-performance-notes.md §2.4](dsp-performance-notes.md#24-causal-attribution-protocol-and-noise-floor)).
