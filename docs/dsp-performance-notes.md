# Performance Characteristics and Optimization Principles of the Hexagon v75 cDSP (QCS8275)

## Abstract

This paper presents a systematic empirical characterization of the architectural, compiler, and runtime factors that govern execution performance on the Qualcomm QCS8275 Hexagon v75 cDSP. Using 12 computer vision and spatial perception workloads running on the VENTUNO Q platform as an evaluation vehicle, we combine hardware Performance Monitoring Unit (PMU) counters, cycle-accurate simulation, and controlled microbenchmarks across bit-exact binary and memory-layout variants to separate true computational work from hardware and system stalls.

Our measurements demonstrate that realized latency on Hexagon v75 is not determined solely by arithmetic volume or total committed VLIW packets, but is strongly shaped by deterministic interactions across the hardware–software boundary. Unhashed physical-address L2 cache indexing, 4 KB and large-page crossing replays, 32-byte instruction-fetch alignment sensitivity, LLVM/LTO inlining thresholds, cold-block heuristics, and symbol visibility, as well as FastRPC reverse-RPC heap expansion and post-kernel cold control paths, routinely drive latency swings from 0.5% to over 10%. We organize these mechanisms into four layers—memory hierarchy, vector/matrix execution and hardware multithreading, instruction supply and compilation, and OS/runtime services—and distill actionable engineering principles alongside a symptom-to-cause diagnostic matrix.

---

## Contents

- [1. Introduction](#1-introduction)
- [2. Experimental Platform and Measurement Methodology](#2-experimental-platform-and-measurement-methodology)
  - [2.1 Hardware, Toolchain, and Workloads](#21-hardware-toolchain-and-workloads)
  - [2.2 Multithreading, Clock Model, and Terminology](#22-multithreading-clock-model-and-terminology)
  - [2.3 PMU Instrumentation and Sanity Checks](#23-pmu-instrumentation-and-sanity-checks)
  - [2.4 Causal Attribution Protocol and Noise Floor](#24-causal-attribution-protocol-and-noise-floor)
- [3. Memory Hierarchy and Data Movement](#3-memory-hierarchy-and-data-movement)
  - [3.1 L2 Cache Geometry and Set Conflicts](#31-l2-cache-geometry-and-set-conflicts)
  - [3.2 VTCM vs. DDR Placement Strategy](#32-vtcm-vs-ddr-placement-strategy)
  - [3.3 DMA Contention and Staged Buffering](#33-dma-contention-and-staged-buffering)
  - [3.4 TLB Thresholds and Page-Crossing Replays](#34-tlb-thresholds-and-page-crossing-replays)
  - [3.5 Scalar Load Bank Conflicts](#35-scalar-load-bank-conflicts)
- [4. Execution Units, Vectorization, and Hardware Thread Sharing](#4-execution-units-vectorization-and-hardware-thread-sharing)
  - [4.1 HVX Register Spills and Unaligned Memory Access](#41-hvx-register-spills-and-unaligned-memory-access)
  - [4.2 Kernel Inlining vs. Out-of-Line Partitioning](#42-kernel-inlining-vs-out-of-line-partitioning)
  - [4.3 HVX Unit Sharing and Packet Contention](#43-hvx-unit-sharing-and-packet-contention)
  - [4.4 HMX Locks, Driver Threads, and Idle-Spin Spillover](#44-hmx-locks-driver-threads-and-idle-spin-spillover)
- [5. Instruction Supply, Code Generation, and Link-Time Layout](#5-instruction-supply-code-generation-and-link-time-layout)
  - [5.1 Instruction-Fetch Stalls from Code Placement](#51-instruction-fetch-stalls-from-code-placement)
  - [5.2 Cold Code Cost and L2 Instruction Cache Pressure](#52-cold-code-cost-and-l2-instruction-cache-pressure)
  - [5.3 Compiler Optimizations and LTO Behavior](#53-compiler-optimizations-and-lto-behavior)
  - [5.4 Link-Time Layout Propagation](#54-link-time-layout-propagation)
- [6. Runtime Systems: DSP Heap, Thread Pool, and Control-Path Overhead](#6-runtime-systems-dsp-heap-thread-pool-and-control-path-overhead)
  - [6.1 DSP Heap Expansion, IOVA Constraints, and Workspace Packing](#61-dsp-heap-expansion-iova-constraints-and-workspace-packing)
  - [6.2 Thread Pool Cold Start and First-Call Variance](#62-thread-pool-cold-start-and-first-call-variance)
  - [6.3 Inter-Dispatch Control-Path Overhead](#63-inter-dispatch-control-path-overhead)
  - [6.4 Cold Single-Threaded Setup and Planning Code](#64-cold-single-threaded-setup-and-planning-code)
- [7. Design and Engineering Principles for Hexagon v75](#7-design-and-engineering-principles-for-hexagon-v75)
- [8. Open Problems and Limitations](#8-open-problems-and-limitations)
- [9. Conclusion](#9-conclusion)
- [Appendix A: Reference of Key PMU Hardware Events](#appendix-a-reference-of-key-pmu-hardware-events)
- [Appendix B: Symptom-to-Cause Diagnostic Reference](#appendix-b-symptom-to-cause-diagnostic-reference)

---

## 1. Introduction

Embedded computer vision and spatial perception workloads rely heavily on dedicated compute DSPs (cDSPs) to deliver high throughput within strict power envelopes. The Hexagon v75 cDSP in the Qualcomm QCS8275 combines a 6-thread simultaneous multithreaded (SMT) VLIW scalar core with wide vector units (HVX), a matrix engine (HMX), software-managed Tightly Coupled Memory (VTCM), and an asynchronous user-mode DMA engine (UDMA).

On such tightly coupled architectures, high-level algorithmic metrics—operation counts, static instruction counts, or total external memory bytes—frequently fail to explain observed execution time. Shifting byte-identical machine code by a few dozen bytes at link time can move stage latency by 1%–2%; aligning DDR buffers to 4 KB page boundaries instead of 128 B cache lines can stall background weight DMA by 11%; and minor changes in C++ template linkage or branch structure can alter Link-Time Optimization (LTO) decisions and spill hot vector registers to DDR. Without isolating each effect through hardware counters and controlled A/B experiments, routine code changes easily misattribute layout or system artifacts to kernel efficiency.

This paper provides a self-contained empirical reference on what determines performance on the Hexagon v75 cDSP, grounded in hardware measurements across 12 production vision and perception models on the VENTUNO Q board. Every quantitative result reported here was measured on physical hardware; wherever an internal hardware mechanism has not been directly observed, it is explicitly labeled as an *estimate* or *unconfirmed* so that empirical fact remains strictly separated from interpretation.

The paper is organized from hardware microarchitecture upward to compiler and OS/runtime interactions. Section 2 details the platform, SMT clock model, PMU instrumentation, and causal attribution protocol. Section 3 examines the memory subsystem: L2 cache geometry, VTCM vs. DDR placement, DMA contention, TLBs, and scalar data banks. Section 4 analyzes HVX vector execution, register spills, and hardware thread sharing. Section 5 covers instruction fetch, `hexagon-clang` LTO behavior, and link-time section propagation. Section 6 investigates FastRPC heap management, thread-pool cold start, inter-dispatch overhead, and cold single-threaded setup code. Section 7 distills concrete engineering guidelines, Section 8 lists remaining open questions, and Section 9 concludes. Appendices A and B provide a PMU event catalog and a symptom-based diagnostic reference.

---

## 2. Experimental Platform and Measurement Methodology

### 2.1 Hardware, Toolchain, and Workloads

All experiments were conducted on the Hexagon v75 cDSP of a Qualcomm QCS8275 SoC on a VENTUNO Q board, executing DSP shared libraries (`skel` binaries) invoked via FastRPC from Linux (`benzene` runtime). Device binaries were compiled with `hexagon-clang` 21 using `-O2`, LTO, and `-Bsymbolic`.

Table 2.1 lists the 12 neural workloads used across our experiments. Including LightGlue's three feature-extractor pairings (`xfa`, `sga`, `ala`) and SAM 2.1's multiple input configurations (`s2`, `s2s`, `s2m`), these span 15 vision execution modes plus the three stages of Cosmos3-Edge (`vision`, `prefill`, `decode`). Prior to every timing comparison between two binary or layout variants, all device outputs were verified to be bit-exact. (The host-side GPU evaluation summary metric `rot` in HorizonStream varies by ~±0.00003 across runs of the same binary, so equivalence checks were strictly enforced on cDSP outputs.) Every timing difference reported in this paper therefore compares numerically identical computations.

| Model | Abbrev. | Task and Key Architectural Stressors |
|---|---|---|
| XFeat | `xf` | Lightweight keypoint extraction (CNN, small-channel pointwise convolutions) |
| SuperPoint | `sg` | Keypoint extraction and descriptor generation (CNN, multi-pass NMS) |
| ALIKED | `al` | Keypoint extraction (compact CNN where cold-start and setup costs stand out) |
| LightGlue | `xfa` / `sga` / `ala` | Feature matching (adaptive Transformer with many short dispatches) |
| LoMa | `lm` | Dense correspondence matching (DINOv2 backbone, int8 quantization, assignment) |
| VGGT | `vg` | 3D visual geometry (264-block, 16-head ViT, DPT dense prediction head) |
| AnySplat | `as` | 3D Gaussian generation (264-block, 16-head ViT, large unaligned output conv) |
| HorizonStream | `hs` | Streaming 3D perception (segment attention, multi-hundred-MiB KV caches) |
| RoMa v2 | `rv` | Dense feature matching (ViT features, matcher, multi-scale conv refiners) |
| ABOT Recon | `ar` | 3D reconstruction (frame-attention decoder and point head) |
| SAM 2.1 | `s2` (`s2s` / `s2m`) | Segmentation (image/memory encoders, cross-attention, mask decoder) |
| Cosmos3-Edge | `c3` | Vision-language model (vision encoder, LLM Prefill, autoregressive Decode) |

### 2.2 Multithreading, Clock Model, and Terminology

Hexagon v75 provides **6 hardware threads** via barrel/SMT execution. In our runtime, parallel kernels use **4 worker threads** (which share the HVX vector pipeline) alongside an optional **driver thread** (which orchestrates asynchronous UDMA transfers into VTCM and serializes HMX matrix execution), while the FastRPC entry thread either participates as worker 0 or coordinates dispatches.

Interpreting timing counters under this execution model requires three foundational rules:

- **Locked core clock**: Dynamic Clock and Voltage Scaling (DCVS) is disabled when opening a cDSP session, fixing the processor clock at 1497.6 MHz (~1.5 pcycles/ns).
- **`pcycle` vs. wall-clock halt time**: The processor cycle counter (`pcycle`) increments only while at least one hardware thread is in the running state; it pauses whenever all 6 hardware threads are halted (e.g., waiting on futexes or host RPCs). Across every profiled interval, the sum of active-thread-count PMU counters (`CYCLES_1` through `CYCLES_6`) equals `pcycle` exactly. Core-wide halt time $T_{\text{stall}}$ is therefore:
  $$T_{\text{stall}} = T_{\text{wall}} - \frac{\text{pcycle}}{1497.6 \times 10^6}$$
  Whenever effective frequency ($\text{pcycle} / T_{\text{wall}}$) appears lower than 1497.6 MHz, the clock did not slow down—the entire core was halted.
- **Low-overhead cycle reads**: Reading `HAP_perf_get_pcycles()` takes ~3 cycles, permitting microsecond-scale sub-stage instrumentation without distorting execution.

Table 2.2 summarizes recurring terminology.

| Term | Definition |
|---|---|
| Replay | Hardware re-issue of a VLIW packet due to a cache, TLB, or bank hazard; counted per cause by PMU events |
| Stage | A profiled functional block within a model (e.g., `qkv`, `attention`, `fc1`) |
| Work unit | One parallel slice of an operator claimed and processed by a worker thread |
| Dispatch | One parallel kernel invocation, from dispatch entry on the control thread until all workers complete |
| Inter-dispatch gap | Single-threaded control execution on the RPC thread between consecutive dispatches |
| Aligned build | A build pair compiled with `-falign-functions=64` to suppress instruction-fetch variance from function placement (Section 5.1) |

### 2.3 PMU Instrumentation and Sanity Checks

From an unsigned Protection Domain (PD), PMU counters are programmed via `qurt_pmu_set`, `qurt_pmu_get`, and `qurt_pmu_enable`. `qurt_pmu_get_pmucnt` is unexported (referencing it aborts library loading with `0x80000406`), and `HAP_user_pmu` is unavailable.

Eight 32-bit counters are available (`QURT_PMUCNT0..7`, register IDs 0–3 and 6–9), configured via `PMUCFG` (ID 4), `PMUEVTCFG` (ID 5), and `PMUEVTCFG1` (ID 10). Programming must follow `qurt_pmu_enable(0)` → register writes → `qurt_pmu_enable(1)`. Counters accumulate events across all 6 hardware threads.

Hardware event codes differ from the `0x8000 + n` software IDs in `itrace` headers; true v75 encodings match the `pmu_enum_*` symbols in `libhexagonissv75.so`. `PMUEVTCFG` and `PMUEVTCFG1` pack the low 8 bits of counters 0–3 and 4–7, respectively, while `PMUCFG` bits `[2n+1:2n]` hold bits `9:8` for counter $n$, supporting event IDs up to `0x3ff` (verified on hardware by setting all counters to `0x03` and toggling individual `PMUCFG` bit pairs).

Four integrity checks were enforced on all PMU runs:

1. **Cycle conservation**: Confirm $\sum_{i=1}^{6} \text{CYCLES\_}i = \text{pcycle}$ on every stage.
2. **Counter symmetry**: Program identical events across all 8 counters and verify matching totals.
3. **Mid-run overwrite rejection**: External firmware/OS activity occasionally overwrote PMU registers mid-call (observed on SAM 2.1 as sudden I-cache miss spikes). Recording programmed, immediate read-back, and end-of-call register states allowed affected calls to be discarded automatically.
4. **32-bit overflow avoidance**: Long streaming calls (HorizonStream) overflow 32-bit stage totals; per-dispatch means were recorded instead.

### 2.4 Causal Attribution Protocol and Noise Floor

Because stage timings are sensitive to both environmental drift and binary layout shifts, we followed a strict six-step attribution protocol:

1. **Bit-exact verification**: Confirm bit-identical device outputs before comparing latency.
2. **ABBA interleaved trials**: Run variants A and B in A → B → B → A order (typically 3 rounds = 6 runs each) to cancel thermal and system drift.
3. **Aligned builds**: Use `-falign-functions=64` builds when evaluating stage-level changes.
4. **Address-normalized disassembly diffing**: Mask addresses and PC-relative immediates to check whether two binaries execute identical instructions. If identical, compiler codegen is ruled out and attribution narrows to code alignment, DDR placement, cross-stage spillover, or runtime stalls; if different, instruction diffs guide investigation.
5. **Workload vs. stall separation**: Check whether workload counters (committed packets, HVX loads/stores, AXI bytes, DMA descriptors) changed, or only stall counters (cache/TLB misses, fetch bubbles, data-unit/coprocessor stalls, replays).
6. **Bidirectional controls**: Confirm causality from both directions—removing the factor speeds up the slow binary, injecting it into the fast binary reproduces the slowdown, and an inert null modification produces zero change.

Table 2.3 summarizes typical measurement variance on the hardware platform.

| Metric / Condition | Observed Variance |
|---|---|
| End-to-end call latency | ~±0.3% |
| HorizonStream, Cosmos3-Edge decode | ~±1% run-to-run |
| First run of a HorizonStream batch | 1%–2% slower (up to 6% on the initial 3 runs in some batches) |
| First pass of a newly loaded binary (ABOT Recon) | ~1.6% slower across all stages in occasional runs |
| First call in a new OS process (SuperPoint) | 16.7 ms–22.5 ms (+0.9% swing on total run time) |
| Occasional full-call drift (LoMa, Cosmos3-Edge) | Uniform +1% to +3% slowdown across all stages |
| Coarse stage timer resolution | 0.1 ms steps (1 step = 1%–9% apparent delta on 2–8 ms stages) |
| Code placement alone | 0.2%–2.6% per stage (Section 5.1) |
| Host post-processing (AnySplat PLY write) | 312 ms–371 ms across runs with identical host code |

On a shared development board, external activity must also be controlled. Concurrent cDSP sessions cause session open to fail with `0x80000402` while the host binary still exits with status 0, requiring output validation and process-level locking. Copying log files off the board between consecutive runs raised `SYSTEM_BUSY` (`0xef`) on RoMa v2 `fc1` from 1.6M → 2.5M → 2.9M for the exact same binary, inflating pcycles by +1.7%. `SYSTEM_BUSY` exhibits a baseline floor (1.98M on LoMa `fc1`) plus a process- and activity-dependent offset of +0.6M to +1.0M, and must never be interpreted as a codegen difference.

We paired board runs with two offline techniques and lightweight on-device probes. Offline, linking a single `.cpp` file standalone with the full shared-library LTO flags reproduced exact inner loops (non-LTO compilation generates different loops). Stripping `-fPIC` and running the standalone binary under `hexagon-sim -mv75 --timing` at row counts $N$ vs. $0$ yielded per-pixel packet and HVX load counts matching hardware PMU values. On-device probes included per-dispatch boundary counters, `qurt_lookup_physaddr_64` physical-address logging, arena offset shifters, FastRPC `ioctl` tracing, and single-binary variant flags read once at process start (holding code placement strictly invariant across variants). Because cDSP `fopen`/`fprintf` calls reach the host filesystem only during active RPC invocations and fail during session close, buffered trace logs were flushed at the entry of the next RPC call.

---

## 3. Memory Hierarchy and Data Movement

### 3.1 L2 Cache Geometry and Set Conflicts

#### 3.1.1 Microbenchmark Characterization

Table 3.1 lists the Hexagon v75 L2 cache parameters determined via on-device pointer-chasing and streaming microbenchmarks.

| Parameter | Measured Value / Behavior |
|---|---|
| Capacity | 1 MB |
| Associativity | 8-way |
| Line size | 128 B |
| Number of sets | 1024 |
| Set index | Physical address bits `16:7` (unhashed) |
| Set wraparound period | 128 KB (32 × 4 KB pages) |
| Replacement policy | Non-LRU (consistent with PLRU) |
| Miss latency | ~19.7 pcycles / miss |
| Hit latency | ~2.1 pcycles / hit |

Three architectural properties shape tensor memory behavior:

1. **Write-allocate elision on full-line vector stores**: 128 B aligned HVX stores allocate L2 lines without reading prior contents from DDR. Stages that overwrite full output rows incur zero DDR read bandwidth on L2 store misses.
2. **Predictable physical set mapping within heap chunks**: Across DSP heap chunks, virtual-to-physical offsets were always multiples of 1 MB (`(VA - PA) mod 16 MB` $\in \{0, 1, 4, 5, 9, 12, 13, 14\}\text{ MB}$). Because $1\text{ MB}$ is an exact multiple of the 128 KB set period, virtual address bits `16:7` directly reveal the physical L2 set index.
3. **Deterministic physical allocation across runs**: Contiguous row buffers start at page offset `0x80` and receive identical physical addresses across repeated invocations of the same binary.

#### 3.1.2 DDR Placement Sensitivity

Because L2 set indexing applies no XOR hashing of upper address bits, the relative offset between input and output buffers modulo 128 KB dictates how many active cache lines map into the same 8-way set. Identical machine code with identical tensor shapes can therefore vary by 0.5%–2.4% solely from buffer addresses in DDR.

To isolate this effect, we held code and tensor contents fixed while shifting the $k$-th packed DDR arena by $(k+1) \times S$. Table 3.2 shows results for RoMa v2 feature-extractor `output` (accumulating projection; all 36 runs bit-exact), alongside an independent per-tensor allocation layout for comparison.

| Shift $S$ | pcycles (min–max) | HVX Load L2 Misses | HVX Store L2 Misses |
|---|---|---|---|
| 0 | 904k (902k–908k) | 2576 | 1224 |
| 128 B | 903k (895k–930k) | 2676 | 1259 |
| 4 KB | 903k (900k–906k) | 2646 | 1155 |
| 64 KB | 917k (913k–922k) | 2769 | 1411 |
| 256 KB | 884k (877k–893k) | 2208 | 565 |
| 1 MB | 910k (902k–922k) | 2534 | 1200 |
| Independent allocation | 895k (884k–907k) | 2258 | 929 |

Stage latency closely tracks L2 misses: $S = 256\text{ KB}$ halves store misses and runs 2.2% faster than $S = 0$ (−1.3% vs. independent allocation), whereas $S = 64\text{ KB}$ maximizes misses (+1.4% vs. $S = 0$, +2.4% vs. independent allocation). Note that because $S = 256\text{ KB}$ and $S = 1\text{ MB}$ are multiples of the 128 KB set period, their miss changes are not pure intra-chunk set-offset shifts; large padding also alters arena packing and heap-chunk placement, changing inter-buffer physical offsets.

Repeating the sweep on HorizonStream `output` (Table 3.3) favored $S = 4\text{ KB}$ (−1.7% vs. $S = 0$), whereas $S = 256\text{ KB}$ yielded 884.8k (+0.3%, within HorizonStream's ±1% noise floor).

| Shift $S$ | pcycles | HVX Load L2 Misses | HVX Store L2 Misses |
|---|---|---|---|
| 0 | 882.0k | 2305 | 1096 |
| 4 KB | 867.2k (−1.7%) | 1970 | 731 |
| 64 KB | 881.0k | 2328 | 1104 |
| 256 KB | 884.8k | 2297 | 1090 |

When HorizonStream's accumulating row buffer advanced across calls instead of staying at a fixed address, per-call `output` latency tracked that call's L2 misses ($r = 0.68$ for loads, $r = 0.63$ for stores; 754.0k pcycles on low-miss calls vs. 762.1k on high-miss calls). Likewise, shifting VGGT's workspace arena by 4 KB reduced `qkv` from 11.56M to 11.45M pcycles/dispatch (−1.0%), cutting HVX load L2 misses from 4.80k to 2.49k and AXI read requests from 291.2k to 287.9k; sweeping $S \in \{0, 4\text{ KB}, 64\text{ KB}, 256\text{ KB}\}$ spanned 11.608M, 11.488M, 11.564M, and 11.561M (−0.47% to +0.57% around an independently allocated 11.54M reference). Intra-page staggering by $(\text{index} \times 1152) \bmod 4096$ shifted DPT output convolutions and elementwise ops by ±0.5% and AnySplat Gaussian elementwise ops by 14%.

Two conclusions follow. First, a 0.5%–2% stage delta with identical workload counters and differing `HVXLD_L2_MISS` (`0x11a`) / `HVXST_L2_MISS` (`0x124`) alone is a hallmark of DDR address aliasing rather than code quality. Second, optimal shift distances vary across workloads (256 KB on RoMa v2 vs. 4 KB on HorizonStream and VGGT), while $S = 64\text{ KB}$ degrades RoMa v2. Although $S = 4\text{ KB}$ did not regress any of the three tested stages (−0.1% to −1.7%)—meaning these three sweeps alone do not prove that a fixed shift must hurt other workloads—general page-offset coloring triggered severe DTLB penalties elsewhere (Section 3.1.3). Rather than relying on heuristic global offsets, conflict mitigation should target provable structural set overflows.

#### 3.1.3 Head-Major Q/K/V Set Overflow and K/V Head Striping

When a tensor stride shares a large common factor with the 128 KB L2 period, accesses alias onto a small subset of cache sets and cause severe structural thrashing. In Vision Transformer (ViT) `qkv` projections, each token block writes $H$ head tiles of Q (4 KB/head), K (4 KB/head), and two V subtiles (2 KB each/head) in head-major order, spacing adjacent heads by $\text{blocks} \times 4\text{ KB}$. Because one 128 KB L2 cycle spans 32 tiles of 4 KB, whenever $\gcd(\text{blocks}, 32)$ is large, all $H$ heads collapse onto only $32 / \gcd(\text{blocks}, 32)$ set regions.

In VGGT and AnySplat, $\text{blocks} = 264$ ($\gcd(264, 32) = 8$), mapping 16 heads onto 4 set positions with 4 heads per set. When Q, K, and V buffers start at matching offsets modulo 128 KB, a single `qkv` work unit writes $4 \times 3 = 12$ cache lines into the same 8-way set, evicting lines before reuse.

To eliminate this overflow with zero memory bloat, we **stripe K and V across head blocks while leaving Q contiguous**. Let stripe width $g$ be `blocks` halved repeatedly while divisible by 4, giving $R = \text{blocks} / g$ stripes. Writing $b = q \cdot g + c$ ($0 \le c < g$), K block $(h, b)$ is placed at $(q \cdot H + h) \cdot g + c$ (and similarly for V's two tiles per head). Striping is enabled iff:

1. $3 \times (\text{heads per set}) > 8$ (unstriped Q, K, V exceed 8 ways), and
2. $(\text{heads per set}) + 2 \le 8$ (unstriped Q plus one striped K line and one striped V line fit within 8 ways).

For $H = 16$, this holds when $\text{blocks} \bmod 16 = 8$; for $H = 12$, when `blocks` is a multiple of 8 but not 32. On VGGT and AnySplat ($\text{blocks} = 264 \implies g = 66, R = 4$), active lines per set drop from 12 to 6. Downstream attention fetches all $R = 4$ stripes of K in a single $R$-row 2D DMA descriptor, and V in one 2D DMA per tile. Because hardware 2D DMA stride fields are 24 bits wide, striping is bypassed if the stride exceeds `kMaximumStride` ([dma_ring.h](../benzene/dsp/runtime/dma_ring.h), `kStrideBits`; layout logic in [head_stripes.h](../benzene/dsp/models/modules/vision_transformer/head_stripes.h), `head_stripes`).

Table 3.4 shows that K/V striping cut HVX L2 load misses by over 60% and sped up `qkv` by 1.1%–1.2% with negligible effect on `attention` (+21.8 KB `.text`). On AnySplat, downstream `output`, `fc1`, and `fc2` also improved by −0.46% to −0.68%.

| Metric | VGGT `qkv` | AnySplat `qkv` |
|---|---|---|
| pcycles (PMU, per dispatch) | −1.24% | −1.12% |
| HVX Load L2 Misses | −60% | −62% |
| Aligned ABBA (6 runs each) | −1.20 ± 0.04% | −1.09 ± 0.03% |
| Impact on `attention` | +0.03% | +0.02% |

Five alternative remedies failed empirical evaluation:

- **Per-tensor page-offset coloring**: Aligning arenas to 128 KB and choosing per-tensor page offsets sped up VGGT/AnySplat `qkv` by −0.87% (L2 misses −48%), but could not control reuse when input and output pointers advance at different rates (AnySplat `resample`) and crossed TLB thresholds on four models (RoMa v2 features `qkv` DTLB misses rose 5.24×, latency +2.8%).
- **Inter-head stride padding**: Enlarging Q/K/V buffers added first-call heap chunks (ABOT Recon point head +1.41 ms, RoMa v2 workspace +1.87 ms) and inflated RoMa v2 DTLB misses by +36% to +95% with zero L2 gain.
- **2-stripe ($R = 2$) layout**: Cut HorizonStream `qkv` L2 misses by −8% but raised DTLB misses by +6.8%, and slowed RoMa v2 match `qkv` by +0.65% (DTLB +21.5%).
- **Striping 32-block inputs (HorizonStream DINOv2)**: At $\text{blocks} = 32$, Q alone occupies 48 of 64 lines in the target sets; striping K/V still overflowed and regressed latency by +0.25% to +1.2%.
- **Compiling striped K/V paths into segment attention**: Code growth evicted unrelated hot instructions from L2, slowing non-striped ABOT Recon frame attention by +0.2% to +0.7% (Section 5.2).

#### 3.1.4 Cross-Stage Attribution of Dirty-Line Writebacks

Because the 1 MB L2 cache is write-back, dirty lines left by stage A are written to DDR only when stage B (or a subsequent call) evicts them—billing the writeback stall to stage B. Moving an intermediate tensor from DDR into VTCM reduces L2 evictions during stage A, shifting residual dirty writebacks downstream.

In SAM 2.1 memory attention, moving `QueryTiles` (2,359,296 B = 18,432 × 128 B lines) from DDR into VTCM eliminated 5,160,960 HVX L2 loads per run in `cross` (18,432 line loads per interval), cutting AXI reads by −40% (−663 MB/run) and accelerating `cross` by −1.57%. In the immediately following `outputs` stage, loads, stores, misses, and AXI reads were unchanged, yet `AXI_WRITE_REQUEST` (`0x42`) rose +5.4% to +5.7% (+106k–110k 128 B writebacks, ~13.5 MB), slowing `outputs` by +0.6% to +0.8%. Because `cross` no longer evicted dirty state rows, `outputs` absorbed their writebacks; combined 14-call memory-attention time dropped from 1552 ms to 1541 ms.

The same transfer crosses RPC boundaries: SAM 2.1 image-encoder `patch embedding` appeared +0.5% slower with only `AXI_WRITE_REQUEST` elevated (+1.3%, +24k writebacks, ~380 KB/interval) because the immediately preceding `memory encoder` `output` call had improved by 3.4 ms via higher L2 hit rates (AXI reads −98%, −41k writebacks), leaving dirty lines in L2 at call exit. Stage regressions showing elevated `AXI_WRITE_REQUEST` alone with identical workload and miss counts must therefore be evaluated across adjacent stages or full calls.

### 3.2 VTCM vs. DDR Placement Strategy

Choosing between on-chip VTCM and cached DDR follows four empirical rules:

1. **Keep scalar-accessed buffers in DDR**: Scalar loads and stores to VTCM bypass the scalar data caches and run slower than L1/L2-cached DDR accesses.
2. **Place high-reuse HVX buffers in VTCM**: Eliminating repeated L2/DDR traffic yields large gains—e.g., −14.6% on LoMa's final projection (`ProjectedRows` in VTCM) and −40% AXI reads on SAM 2.1 `cross` (Section 3.1.4).
3. **Keep `l2fetch`-streamed inputs in DDR**: Hardware `l2fetch` prefetches DDR into L2 and applies to DDR-resident inputs (such as single-channel images).
4. **Verify low-reuse VTCM candidates and account for orthogonal overheads**: Low-reuse buffers may not benefit from VTCM—moving `FirstUpscaled` in SAM 2.1 mask-decoder upscaling from VTCM (+0.24%) back to DDR yielded −0.39%, and small-channel staged VTCM transfers (XFeat 64/128-channel layers) were slower than direct L2 access. Conversely, even large VTCM data savings can be masked in wall time if control overhead grows: on SAM 2.1 `cross+`, VTCM cut AXI reads by −40% and L2 misses by −41%, yet stage latency rose +0.66% (packets +1.1%, `IU_NO_PKT` +166%) due to cold inter-dispatch overhead (Section 6.3).

### 3.3 DMA Contention and Staged Buffering

#### 3.3.1 Weight DMA Slowdown Under 4096 B DDR Page Alignment

During linear and convolutional layers, UDMA streams weights from DDR into VTCM concurrently with HVX reading and writing DDR activation rows. With identical kernel code, increasing DDR tensor alignment from 128 B to 4096 B (page alignment) slowed Cosmos3-Edge Prefill `fc2` by +11% and also regressed `fc1` (Table 3.5).

| PMU Counter | Change Under 4096 B Alignment |
|---|---|
| `UDMA_NONCOHERENT_RD_CYCLES` | +63% |
| `UDMA_ACTIVE_CYCLES` | +27% |
| `UDMA_RD_BUFFER_LEVEL` | Predominantly `LOW` (starved) |
| `SYSTEM_BUSY` | 2.3× |
| Workload counters | Unchanged |
| TLB misses | No significant change |

Restoring 128 B alignment eliminated the stall entirely. The PMU signature indicates that page-aligned HVX traffic contends with non-coherent UDMA reads inside the memory subsystem and starves the DMA read buffer, though the exact internal arbitration point is unconfirmed. DDR activation buffers should be aligned to 128 B cache lines, never 4096 B pages.

#### 3.3.2 Cross-Boundary Shift of Prefetch DMA

When a normalization stage runs with a driver thread, that driver begins prefetching weights for the following GEMM while HVX workers compute normalization. Total DMA work (descriptors and bytes) stays constant, but DMA cycles shift into the normalization interval and overlap with normalization compute.

In Cosmos3-Edge Prefill, running normalization without a driver shortened normalization by −3% to −5% while slowing `qkv` by +1.5%. Enabling the driver on `norm1` shifted DMA activity into `norm1` (L2-bypass DMA reads 46k → 116k, completed descriptors +253, VTCM writes +133k, coprocessor stalls +570k cycles), adding +437k pcycles to `norm1` while cutting `qkv` by −3.0%—for a combined `norm1 + qkv` speedup of −2.2%. Normalization and the consumer GEMM must always be timed as a pair.

#### 3.3.3 Break-Even Threshold for Staged `im2col` in int8 Pointwise Convolutions

Int8 pointwise convolutions can either gather activations directly from DDR/L2 (`normal im2col`) or DMA-stage input tiles into VTCM (`staged im2col`). Per-layer A/B sweeps across ALIKED, LoMa, and SuperPoint (bit-exact across all combinations) showed per-layer deltas from −43% to +107%.

Across those three models, normal `im2col` duration per work unit was the sharpest predictor, breaking even near 2.0 µs: staging iff normal unit time ≥2.0 µs stayed within 0.04% of the per-layer oracle on all three models (1.5 µs or 2.5 µs widened the gap to 0.6%; fitted and evaluated on the same three-model dataset).

For static compile-time selection, input bytes per work unit ($\text{row blocks} \times 64 \times \text{channels}$) serves as an effective proxy (Table 3.6), with wide output projections and float-output layers benefiting slightly earlier.

| Input Bytes per Work Unit | Net Staged `im2col` Gain/Loss per Unit |
|---|---|
| 2 KB–16 KB | ~0.3 µs loss |
| 24 KB–64 KB | Break-even |
| 128 KB–256 KB | 2 µs–9 µs gain |

Compared against the per-layer oracle, a channel-only heuristic (≥256 channels) lost +0.43% (LoMa), +3.3% (ALIKED), and +6% (SuperPoint descriptor B); never staging lost +7.5% (LoMa) and +4.7% (ALIKED); and always staging lost +16.8% (LoMa). Selecting staged mode statically at ≥40 KB per unit ([convolution_int8.h](../benzene/dsp/kernels/convolution_int8.h), `kLeastStagedUnitBytes`) captures nearly all gains without runtime autotuning. We hypothesize that UDMA setup and transfer latency is amortized only when per-unit compute exceeds ~2 µs (unconfirmed).

### 3.4 TLB Thresholds and Page-Crossing Replays

#### 3.4.1 DTLB and jTLB Threshold Behavior

Targeted TLB microbenchmarks established four properties:

- A 16 MB-aligned 160 MB contiguous buffer incurs zero jTLB misses.
- DTLB misses rise sharply once ~6–8 large pages are touched concurrently (~12 cycles/miss per thread).
- Software jTLB refill is costly (~10,000 cycles/miss estimated from XFeat `block1`, unconfirmed).
- Accessing ≥16 pages at strides ≥8 MB faults the PD (`0x8000040d`); microbenchmarks must keep strides ≤4 MB.

Crossing these page-count thresholds causes abrupt latency steps (e.g., RoMa v2 DTLB misses rose 5.24× with +2.8% latency under page-offset coloring in Section 3.1.3). Similarly, in code-aligned builds, placing non-overlapping tensor groups into separate unpacked arenas rather than packing them slowed VGGT, AnySplat, and RoMa v2 by +0.35% to +0.96% on `qkv` and +0.8% to +2.2% on `output`. L2 access counts and AXI bytes were unchanged, while both DTLB misses (+47% to +52% on `qkv`, +60% to +110% on `output`) and HVX L2 misses (loads +13.7%, stores +25% to +31%) rose together, jointly driving the slowdown. Fixing worker stacks into the initial heap chunk and merging chunks into one allocation left miss counts unchanged, ruling out stack location and chunk count.

#### 3.4.2 Three Sources of Page-Crossing Replays (`PAGE_CROSS_REPLAY`)

In base-plus-offset addressing, if the effective address lands in a different TLB page from the base register, the packet replays (`PAGE_CROSS_REPLAY`, `0xbd`). Writable segments (`.data`, `.got`, stack, heap) use 4 KB pages; read-only segments (`.text`, `.rodata`) use large pages. Three mechanisms triggered hot-loop replays:

**1. GOT straddling a 4 KB page boundary**  
Hexagon PIC computes `_GLOBAL_OFFSET_TABLE_` (`.got.plt` base) via `rX = add(pc, ##..)` and loads `.got` entries at negative offsets via `memw(rX + ##-off)`. When `.got` sits on page $P$ and `.got.plt` starts on page $P+1$, every load of those `.got` entries replays. Inner loops in fp16 `im2col` and int8 quantization reload GOT entries (`kZeroPixel` per iteration, `kInt8Scales` per row).

Adding 28 pointer-relocated static structs grew `.data.rel.ro` by `0x1c0` B, pushing `.got` to offset `0xe78` across a 4 KB boundary. Bidirectional padding controls confirmed the effect (Table 3.7). Padding symbols must be `hidden`; global symbols grow `.dynsym` and shift `.text` by `0x40` B, confounding code alignment (Section 5.1). Storing string tables as relocation-free offset arrays plus flat character buffers eliminates `.data.rel.ro` growth.

| Binary Layout | `PAGE_CROSS_REPLAY` (per run) | Stage Latency Impact |
|---|---|---|
| GOT straddling 4 KB boundary (VGGT / AnySplat DPT) | 27.6M | Reference |
| +512 B `hidden` padding (fits GOT within 1 page) | 6.5k | Output conv −0.5%, Gaussian output conv −1.5% |
| +512 B `hidden` padding (LoMa `qkv` / `output` / `fc1`) | 75.5k / 86k / 150k → 37.9k / 48k / 75k | — |
| Non-crossing binary + 544 B padding (forces crossing) | Matched 27.6M | Reproduced slowdown |

**2. Large `.rodata` lookup table straddling a large-page boundary**  
Int8 quantization indexes the 256 KB table `kInt8Scales[bits]` per row (twice in `fc1`) via `memw(rT + rI<<#3)`. Typical activations (max abs 2–50) access offsets `0x20000`–`0x29200`. With a large-page boundary (256 KB page, or load-shifted 1 MB page) at link VA `0x3c0000`, any table base at 256 KB page offset ≥`0x16e00` (`0x40000 - 0x29200`) pushes the upper hot range across the boundary, and offsets ≥`0x20000` push the entire hot range across.

Shifting a crossing binary's table (`0x3a7168`) to `0x3c7168` via 128 KB padding (or `0x3c0000` via 128 KB alignment) dropped LoMa replays from 37.9k → 1.9k (`qkv`), 48.5k → 14.1k (`output`), and 74.5k → 2.2k (`fc1`). Conversely, padding a non-crossing binary (`0x3893a0`) into the crossing zone inflated replays on LoMa DINOv2 (31k → 155k), Cosmos3-Edge decode (82k → 594k), and ABOT Recon (15k → 70k), while aligning an already non-crossing table changed nothing. Each replay cost ~1.4–3.3 pcycles (+0.13% to +0.33% on LoMa DINOv2 `qkv`; negligible across full DINOv2 at 243.37M vs. 243.33M pcycles).

**3. Stack-allocated pointer table (unconfirmed)**  
The fp16 `im2col` worker places `sources[32]` at `+0x100` inside a 128 B-realigned stack frame (`allocframe #0x280`). If the stack pointer lands at page offset `0xf00` or `0xf80`, every lookup crosses a 4 KB boundary. One build exhibited 384 replays/unit (100% of lookups) and a +10% slowdown on a 448×448 128→96 1×1 convolution, but also had GOT crossing; 0–3968 B stack and heap padding after fixing the GOT did not reproduce it, leaving the stack share unisolated.

#### 3.4.3 Non-Proportionality Between Replay Count and Latency

`PAGE_CROSS_REPLAY` counts do not translate linearly into wall time. In Transformer `attention`, replays rose from 32k to 4.84M (AnySplat) and 4.89M (VGGT) while latency moved by −0.03% and −0.16%. In HorizonStream `depth head`, by contrast, 3.9k → 10.3M replays added 21.6M `DU_BUSY_OTHER` stall cycles and visibly slowed execution. Replay attribution therefore requires a padding control confirming matching time movement. Statically, `.got`/`.got.plt` boundaries can be checked with `hexagon-llvm-objdump -h` and PC-relative cross-page offsets scanned from disassembly (ignoring small negative immediates encoded as `0xfffffeXX`).

### 3.5 Scalar Load Bank Conflicts

Two scalar loads in one VLIW packet access the L1 data cache through separate banks. A 32×32 address-pair hardware sweep (256 iterations/pair) matched simulator rules:

- Two 32-bit word loads replay once when bits `4:2` match and target distinct words (even in the same cache line).
- Two 64-bit doubleword loads replay when bits `4:3` match.
- Loads with identical bits `11:0`, load+store pairs, store+store pairs, and scalar+HVX load pairs never replay.

Three patterns arose in practice: (1) `deallocframe` on 128 B-realigned frames (where the saved frame record sits 8 B below the aligned pointer, in word banks 6–7) paired with an argument-struct load (48 replays per 32-row tile in VGGT `qkv` `head_tiles`); (2) reloading two struct fields separated by 64 B in a loop (`+0x8` and `+0x48` in RoMa v2 `attention` driver, 8.9k → 213k replays, Section 5.3.3); and (3) a GOT load paired with a stack reload sharing `addr mod 64 == 12` (~6 replays/tile).

In isolated testing on VGGT `qkv`, however, reducing `DU_BANK_CONFLICT_REPLAY` (`0xa1`) from 13.2k to 655 per dispatch left 72-dispatch pcycles unchanged (833.6M / 834.2M / 832.6M; aligned ABBA +0.05% to +0.06%). Copying arguments to a 32 B-aligned local added 23.0 KB of code and emitted a cold `memcpy@plt` per `attention` launch (+0.07% to +0.09% regression, Section 6.3), while `alignas(32)` (+26.2 KB) and `alignas(128)` (+29.6 KB) pushed locals past the 4 KB `memw` immediate range in a 6.7 KB frame, multiplying constant extenders. Even a 100× jump in `DU_BANK_CONFLICT_REPLAY` should not be treated as a bottleneck without a timing control.

---

## 4. Execution Units, Vectorization, and Hardware Thread Sharing

### 4.1 HVX Register Spills and Unaligned Memory Access

#### 4.1.1 Vector Register Spills to Stack

Because thread stacks reside in DDR rather than VTCM, spilling an HVX vector register generates DDR-backed L2 vector traffic (`HVXST_L2` / `HVXLD_L2`). A single extra spill per inner-loop iteration measurably slows a kernel, and different C++ template instantiations of identical source code frequently produce different spill counts:

- **LoMa `assignment` (+1.6%)**: One template instantiation of `column_log_sum_exp` emitted 3 vector stores in 126 packets vs. 2 stores in 127 packets across $32 \times 512 = 16,384$ iterations, matching PMU `HVXST_L2` (+16,353). Hoisting `similarity`, `stride`, and `first_image_tokens` into local scalars yielded 2 stores in 125 packets.
- **RoMa v2 `refiner 2` `input` (+0.85% to +1.06%)**: Two instantiations with the exact same instruction count (1205 instructions) differed in register allocation, raising stack vector reloads from 2 to 3 per pixel. Simulator deltas (169.34 → 172.34 packets/pixel, 66 → 67 HVX loads) matched hardware PMU counts (173.4 → 176.2 packets, 65.84 → 66.82 HVX L2 loads, equal misses).
- **RoMa v2 `refiner 1` `blocks` pointwise conv (+4.9%, +474 µs/call)**: Inlining `WriteCodes` into the worker created 29 stack vector reload sites (+108,800 HVX L2 loads/block; 1,961,793 → 2,940,993/call) vs. zero when kept out-of-line, with identical cache misses, stores, and prefetches.

Spills are diagnosed by `HVXLD_L2` or `HVXST_L2` changing by an integer multiple of loop iterations at constant miss counts, verified by counting `r29`-relative `vmem` instructions.

#### 4.1.2 Unaligned HVX Stores and Unaligned Table Loads

AnySplat's final 1×1 convolution (~3.8 ms/frame) reads 51 MB of `GaussianHidden` via L2 and writes 38.5 MB to a host output buffer using unaligned HVX stores. Repacking two pixels per step via `vdeal`×2, `vror`, `valign`, and `vmux` to emit three 128 B-aligned full-line stores accelerated the stage by −4.13% (taking advantage of write-allocate read elision in Section 3.1.1). Similarly, loading a row-position vector per pixel from an unaligned host table slowed an elementwise kernel by +0.7%; hoisting the load to once per output row eliminated the cost.

### 4.2 Kernel Inlining vs. Out-of-Line Partitioning

Inlining a compute body directly into a thread-pool worker entry function (`worker_main`) often degrades performance due to register pressure across surrounding dispatch scaffolding (Table 4.1). Marking the compute body `[[gnu::noinline]]` eliminated all five regressions.

| Kernel Body | Latency Penalty When Inlined into `worker_main` |
|---|---|
| `LastConvolution` | +5.0% |
| `DptTokenRows` | +4.4% |
| `NoMemoryRows` | +1.9% |
| `column_log_sum_exp` | +1.8% |
| `ConvolveStrided` (822 dispatches) | +0.9% |

Outlining is not universally beneficial, however: outlining the `qkv` normalization tile sped up all models (VGGT −0.07%, RoMa v2 −0.65% to −1.06%), whereas outlining the identical tile in `fc1` slowed execution (VGGT +0.20%, RoMa v2 +1.1% to +2.8%).

Static packet counts in scalar loops are equally non-monotonic. Across four variants of SAM 2.1 mask interpolation (~7 packets/element, 455.7 ms out-of-line reference; Table 4.2), a `constexpr` lookup table reduced loop body size to 6 packets/element yet regressed runtime by +1.24%, whereas combining the `constexpr` table with 4× unrolling (19 packets per 4 elements) achieved −1.48%. Inlining and unrolling choices require on-target measurement.

| Mask Interpolation Variant | Delta vs. Out-of-Line Reference (455.7 ms) |
|---|---|
| Inlined into single-stage worker | +0.39% |
| `constexpr` lookup table (6 packets / output) | +1.24% |
| `constexpr` table + 4× loop unroll (19 packets / 4 outputs) | −1.48% |
| Separate out-of-line row/column functions | −0.35% (within noise) |

### 4.3 HVX Unit Sharing and Packet Contention

Because 4 worker threads share the HVX execution units, spreading vector work across more VLIW packets increases inter-thread coprocessor contention even if total scalar+vector packets drop.

In RoMa v2 `refiner 1` `input`, an alternate template instantiation executed 3.2 fewer total packets per pixel (−2.7% in simulation, −6.1% on hardware PMU) but issued 0.75 more HVX packets (`HVX_PKT`, `0x111`, +3.4%). Hardware `COPROC_BUSY` rose +5.75% (+5.4% in simulation), resulting in a net +0.6% stage slowdown. Vector code generation must be judged by `HVX_PKT`, not total packet count alone.

### 4.4 HMX Locks, Driver Threads, and Idle-Spin Spillover

**Driverless execution vs. wake-up latency**  
Kernels that need neither UDMA streaming nor HMX execution can run on worker threads alone without spawning a driver thread or acquiring the HMX lock, and single-pass worker loops can claim work units via atomic `fetch_add` without completion bitmaps—speeding up XFeat extraction by −1.2% and SuperPoint by −0.4%.

Omitting the driver thread on preceding stages has a subtle scheduling side effect: in LightGlue `attention`, the driver thread was no longer kept warm by an immediately preceding stage and went to sleep between head groups, adding +8 µs/layer. Artificially waking the driver with a no-op stage recovered half of that +8 µs at the expense of erasing most extraction gains. Tricks that keep threads spinning or pre-warmed across stages merely displace cycles into unmeasured intervals without reducing total work.

To test whether driver startup or HMX locking caused a +1.5% delta observed on Cosmos3-Edge decode `norm1 + qkv`, we toggled driver modes at runtime inside a single binary: driverless (5.555 ms), full driver (5.505 ms), and no-op driver (5.525 ms) were indistinguishable from the 5.535 ms reference, ruling out driver/HMX overhead (the original +1.5% was run-specific variance with inconsistent sign across 112 PMU intervals).

**Driver idle-spin spillover**  
Upon completing its work queue, the driver thread spins for `kIdleSpinIterations` = 4000 iterations (~100k cycles; [thread_pool.cpp](../benzene/dsp/runtime/thread_pool.cpp)) before sleeping on a futex. Spin cycles after the last dispatch of stage A overlap the start of stage B.

An apparent +2% to +5% regression on XFeat keypoint selection (~0.12 ms) was entirely spin spillover: 5- and 6-thread active cycles (`CYCLES_5`/`CYCLES_6`, `0xa`/`0xb`) fell from 208k → 47k in the preceding stage and rose from 2k → 114k in keypoint selection, while the two stages combined ran −2.4% faster. Reciprocal shifts in `CYCLES_5` and `CYCLES_6` between neighboring stages reliably diagnose spin spillover.

---

## 5. Instruction Supply, Code Generation, and Link-Time Layout

### 5.1 Instruction-Fetch Stalls from Code Placement

Function start addresses determine where hot loop headers and branch targets fall relative to 32-byte instruction-fetch boundaries. Even when two binaries execute byte-identical machine instructions and incur identical L1/L2 I-cache and ITLB misses, fetch-buffer bubbles (`IU_NO_PKT`, `0xe8`) can shift stage runtime by 0.2%–2.6%:

1. **16-byte alignment offset on VGGT `qkv` (2207 instructions)**: Moving an identical cluster of four functions by `+0x490` B (`mod 32 == 16`) added +16.5M pcycles across 72 dispatches (+17M `IU_NO_PKT` cycles). Compiling both builds with `-falign-functions=64` shrank a +1.77% unaligned gap to +0.37% (and HorizonStream `qkv` from +1.30% to +0.53%). Across subsequent builds, landing at `mod 32 == 0` produced zero penalty, whereas `+0x350` B growth in an upstream function shifted the cluster back to `mod 32 == 16` and reproduced +1.80% / +1.71% (AnySplat +1.85%).
2. **Perturbation from 2064 B of dead code**: Linking 2064 B of unused code into a reference binary shifted SAM 2.1 `cross` by +1.21%, memory-encoder `mask` by +0.71%, LoMa LightGlue HVX by +2.6% and `final` by +1.9%, RoMa v2 `fine A` by +2.0%, and SuperPoint `conv` by −2.2%. Across builds with identical kernel instructions, SAM 2.1 `mask` spanned 454–467 ms and LoMa NMS varied by ±0.06 ms/image.
3. **Exact address matching via `nop` padding**: Padding a reference binary with `nop`s so target functions landed at the exact addresses of a slower binary reproduced every slowdown precisely (Table 5.1). Applying four shared `nop` pad sizes (0, 272, 560, 848 `nop`s) to both binaries narrowed ABOT Recon frame 10+ `attention` to +0.056%, while identical-code `qkv` shifted −0.09% from address alone.

| Stage | Binary A | Binary B | Binary A Padded to Binary B's Addresses |
|---|---|---|---|
| SAM 2.1 (`s2s`) image encoder `attention` | 5068.4 ms | 5077.1 ms (+0.18%) | 5077.6 ms (+0.18%) |
| SAM 2.1 (`s2s`) memory encoder `mask` | 456.3 ms | 459.3 ms (+0.64%) | 459.6 ms (+0.67%) |
| HorizonStream first 10 frames `attention` | 2928.5 ms | 2936.9 ms (+0.29%) | 2937.4 ms (+0.30%) |

All stage-level A/B evaluations should pass `-falign-functions=64` at compile time (which survives LTO; linker flag `-Wl,-mllvm,-align-all-functions=6` does not). Residual ±0.1%–±0.3% deltas in aligned builds require `nop`-padding controls. Note that few-byte function size diffs usually stem from address-dependent constant extenders (`immext`) rather than codegen changes.

### 5.2 Cold Code Cost and L2 Instruction Cache Pressure

**Once-per-call cold execution**  
Control and setup routines executed once per RPC call are evicted from both L1 and L2 instruction caches during multi-million-pcycle compute stages. Running an identical setup routine twice back-to-back took 18k cycles on the first pass vs. 3k on the second.

Across workloads, ALIKED's setup path (1935 static instructions) took 62k cycles (~256 cycles per 32 B I-cache line on a static-size basis), while LightGlue's setup (1312–1449 static instructions) took 17k cycles (the difference reflects what fraction of static instructions execute dynamically and how much remains in L2 between calls). On SuperPoint `conv1a` (calls 2+), 21.4k of a +30.0k pcycle delta was single-threaded setup (11.2k `IU_NO_PKT`). Similarly, instantiating per-type `worker_main` wrappers on a 25 µs LightGlue HVX stage ran colder than sharing one generic `parallel_for` entry (+1.3% / ~250 cycles, `IU_NO_PKT` +271%, L1 I-cache misses +38%).

**L2 instruction eviction from unused code growth**  
Compiling unused striped-DMA code paths into segment attention (Section 3.1.3) reduced committed packets (−33k) and L1 I-cache misses (−216) in ABOT Recon frame attention, yet slowed each call by +216.5k pcycles (+0.10%) due to `L2_IU_MISS` (`0x77`) rising +1019 and `IU_NO_PKT` rising +182.5k (+570 `L2_IU_MISS` and +76.9k `IU_NO_PKT` even in aligned builds). Removing the unused code eliminated the regression.

**Unexplained miss-free fetch bubbles**  
In ABOT Recon frame attention, aligned builds retain a +0.05% to +0.15% gap across 104 instruction-identical pipeline functions; sweeping 32 driver-stack offsets in 8 B steps held the gap at +0.05% to +0.10%. With equal or lower packets and L1/L2 misses, `IU_NO_PKT` rose +5.2% (+120k cycles/call; range +3.4% to +6.5%), increasing across every decoder stage while decreasing by 4% in the point head. Whether these miss-free bubbles originate in the worker loop or the thread-pool spin loop remains open.

### 5.3 Compiler Optimizations and LTO Behavior

#### 5.3.1 Callsite Inlining Thresholds on Dispatch Helpers

Under `hexagon-clang` 21 (`-O2`, LTO), small helper functions (`of()`) that assemble per-stage argument structs at dispatch sites faced an effective LLVM inline cost threshold of **87**: helpers below 87 were inlined, whereas those reaching ≥87 were emitted out-of-line and fetched cold on every dispatch (Table 5.2).

| Helper Function | LLVM Inline Cost |
|---|---|
| `CacheOf::of` | −35 |
| `GlobalQkv::of` | 25 |
| `FrameQkv::of` | 40 |
| `GroupPass::of` | 55 |

Adding ~10 IR instructions of bit-manipulation logic (`ct0`, shifts, selects) pushed `Qkv` and `GroupPass` helpers to cost 90, forcing out-of-line calls. Even copying a 16 B sub-struct adds ~20 inline cost, and enlarging argument structs can cause `{}` zero-initialization to emit a cold `memset@plt` call. When forced out-of-line, dispatches slowed by +2 to +5 µs (~+3k cycles of halt and fetch stalls) even on models that never exercised the added logic. Keeping argument structs minimal and computing derived parameters lazily inside kernel layout helpers avoids crossing the threshold; out-of-line regressions can be checked via disassembly or `-fsave-optimization-record -foptimization-record-passes=inline` (`TooCostly` remarks; ~5 GB output).

#### 5.3.2 LTO's 2% Entry-Frequency Cold-Block Cutoff

During LTO, LLVM's inliner treats any call site whose estimated block frequency falls below **2% of the caller's entry frequency** as cold and strips all inlining bonuses—including the −15000 bonus normally granted to single-call `static`/internal functions. Consequently, even a function called from only one site in the entire binary can be forced out-of-line.

Because block frequency is estimated on pre-inlining IR using static branch-probability heuristics, tiny control-flow changes around error checks or instrumentation hooks can flip a call site across the 2% line. In one case, enabling timestamp hooks caused LightGlue's `Pipeline::run` to stop inlining: without hooks, an `i64` error-or-value return lowered to `select` followed by `icmp eq 0`, where LLVM's 37.5%/62.5% zero-comparison heuristic inflated downstream loop frequency; placing a hook inside the status-conversion helper folded that comparison, dropping estimated block frequency below 2%. Placing instrumentation hooks unconditionally around status-producing calls—and never inside status helpers or error-only branches—preserves identical static frequency estimates and identical inlining decisions.

#### 5.3.3 Header Type Visibility and LTO Internalization

In C++ shared libraries built with LTO (even with `-Bsymbolic`), types defined in a `.cpp` anonymous namespace have internal linkage, allowing LTO to customize calling conventions and internalize template instantiations. Moving those same types into header files gives them external linkage, exporting `Pipeline<Args, ...>` instantiations as weak dynamic symbols whose standard ABI LTO must preserve.

Moving kernel parameter types into six headers inflated exported dynamic symbols from 25 → 137 (`vision_transformer`), 1 → 37 (`segment_attention`), 10 → 22 (`dpt_head`), and 10 → 16 (`horizonstream`). Preserving the public ABI caused two regressions: (1) `attention`'s `driver_main` could no longer keep its `0x50` B state struct in registers, emitting a stack `memcpy` and reloading fields per loop iteration (scalar bank conflicts 8.9k → 213k); and (2) a 420 B `start` template method remained out-of-line, adding +1.1k pcycles/dispatch (+0.6% to +1.7% on ABOT Recon `fc2`).

Wrapping internal header namespaces in `#pragma GCC visibility push(hidden)` / `pop` restored internal optimization (Table 5.3).

| Metric | Default Visibility | `hidden` Visibility |
|---|---|---|
| Dynamic symbols | 556 | 319 |
| GOT entries | 225 | 109 |
| `.text` size | Reference | −5.6 KB |
| `attention` `driver_main` stack frame | `0xf0`, with `memcpy` | `0x70`, no `memcpy` |
| ABOT Recon `fc2` (vs. reference) | +0.6% to +1.7% | −0.78% to +0.88% |
| ABOT Recon `qkv` (vs. reference) | +0.2% to +1.1% | −1.06% to −1.21% |
| VGGT / AnySplat `qkv` (vs. reference) | +0.45% / +0.53% | +0.18% / +0.22% |

Because shrinking `.dynsym` and `.text` also shifts function and GOT addresses, the `qkv` improvements in Table 5.3 may include code-placement effects (Section 5.1). Exported template symbols should be audited routinely with `hexagon-readelf --dyn-syms -W | c++filt`.

#### 5.3.4 Pointer Aliasing and Wrapper-Struct ABI Lowering

In loops writing `int` or `char` via pointers, the compiler cannot prove that struct members or `const`-reference bounds do not alias the store target, reloading them every iteration (costing 18k cycles in LightGlue `RotarySetup`, +1.7% in XFeat NMS on `a.width`, and the extra HVX spill in LoMa `column_log_sum_exp`). Caching bounds and coefficients in local variables before the loop resolves all three.

Additionally, passing a single-pointer wrapper struct by value to a non-inlined function causes the Hexagon ABI to coerce it to `i32`, perturbing caller register allocation; passing a raw `uint8_t *` and wrapping it inside the callee preserves codegen.

### 5.4 Link-Time Layout Propagation

Small local edits shift unrelated sections at link time, propagating performance changes across the binary (Table 5.4).

| Local Modification | Shifted Binary Element | Resulting Performance Mechanism |
|---|---|---|
| `.data.rel.ro` / `.data` size (relocated statics) | `.got` / `.got.plt` 4 KB page alignment | GOT page-crossing replays (Section 3.4.2) |
| `.rodata` size or symbol order | Large lookup table base address | `.rodata` page-crossing replays (Section 3.4.2) |
| Dynamic symbol count (`.dynsym`, `.dynstr`) | `.text` start address (`0x40` B shift observed) | 32 B fetch-alignment stalls (Section 5.1) |
| GOT entry count | Individual GOT entry `addr mod 64` | Scalar bank-conflict pairs (Section 3.5) |
| Single function size | All downstream function addresses | 32 B fetch-alignment stalls (Section 5.1) |
| Source directory path length | `.rodata` following `__FILE__` literals | Shifts downstream `.rodata` and `.text` |

Building from a directory path 22 characters shorter shifted `.rodata` symbols after `__FILE__` strings by `0x80` B, changed `.rodata` size by 2048 B, and altered `.text` by 188 B; binary-diff experiments must therefore use equal-length build paths. Finally, the `skel` `LOAD` segment (~3.3–3.9 MiB) is mapped in one `MMAP` at session open, making the library itself the largest single IOVA allocation on small models like XFeat.

---

## 6. Runtime Systems: DSP Heap, Thread Pool, and Control-Path Overhead

### 6.1 DSP Heap Expansion, IOVA Constraints, and Workspace Packing

#### 6.1.1 Core-Wide Stalls from FastRPC Heap Expansion

When a `malloc`/`memalign` request exceeds free DSP heap space, the cDSP issues a reverse FastRPC `MMAP` call to the host OS to map a new physical memory chunk, halting the calling thread until the host returns. Because worker threads sleep on futexes between dispatches, a reverse-RPC `MMAP` on the control thread halts all 6 hardware threads (~1–2.5 ms per chunk). On ALIKED's first `conv1`, 5.7 ms of the 8.0 ms wall time was core-wide halt (active `pcycle` time was only 3.47M cycles = 2.3 ms).

Consolidating per-tensor dynamic allocations into reusable packed workspace arenas sharply reduces first-run `MMAP` counts and stall time, as measured via `ioctl` interception in Table 6.1.

| Model | Per-Tensor Dynamic Allocation (Time / Chunks) | Packed Reusable Arenas (Time / Chunks) |
|---|---|---|
| HorizonStream | 74.4 ms / 50 | 32.7 ms / 15 |
| VGGT | 46.7 ms / 35 | 35.2 ms / 15 |
| AnySplat | 58.3 ms / 37 | 39.7 ms / 16 |
| RoMa v2 | 89.3 ms / 54 | 32.6 ms / 15 |
| LoMa | 77.1 ms / 55 | 2.7 ms / 10 |
| SAM 2.1 | 38.2 ms / 41 | 10.4 ms / 13 |
| ALIKED | 19.0 ms / 26 | 5.9 ms / 6 |

DSP heap state is fragile under instrumentation: allocating ~1 MB of profiling buffers on the DSP heap altered free-list state and triggered an extra 1 MiB chunk expansion (2 `MMAP`s, 1 `MUNMAP`) inside Cosmos3-Edge vision layer 0, adding +1.1 to +1.4 ms of halt on `output` and +0.5 ms on `fc1`. Placing profiling buffers in `.bss` (~1.24 MB) folds them into the single startup `LOAD` `MMAP` and eliminates heap perturbation completely.

#### 6.1.2 4 GB IOVA Power-of-Two Alignment and Oversized Chunk Failures

Each DSP heap chunk is mapped in the session's 4 GB IOVA space at an address aligned to its size rounded up to a power of two, sharing space with `dma-buf` model weights and KV caches (e.g., HorizonStream maps three 236.7 MiB models, one 241.0 MiB model, and eight 216 MiB KV caches across dispersed addresses such as `0x08000000`, `0x04000000`, `0xd0000000`, `0xe8000000`, `0xf4000000`, and `0xf8000000`). Larger chunks require wider power-of-two-aligned contiguous holes and face markedly higher fragmentation risk.

Packing all DDR tensors into a single monolithic arena inflated maximum chunk sizes to 131–245 MiB (Table 6.2), triggering a `kNoMemory` (`0x80000402`) failure on HorizonStream frame 0 (`compute-cb@2: failed to allocate buffer` in kernel logs).

| Model | Per-Tensor Max Chunk (MiB) | Monolithic-Arena Max Chunk (MiB) | Largest Single DDR Tensor (MiB) |
|---|---|---|---|
| HorizonStream | 53 | 216 | 51.8 |
| VGGT | 51 | 133 | 49.6 |
| AnySplat | 50 | 131 | 49.0 |
| RoMa v2 | 102 | 128 | 50.1 |
| LoMa | 98 | 245 | 96.1 |
| SAM 2.1 | 25 | 61 | — |
| ALIKED | 10 | 31 | — |

Capping each packed arena at the **runtime size of the largest single DDR tensor** prevents multi-tensor concatenation from exceeding per-tensor chunk sizes. Static 1-frame size estimates must never be used to set this cap: on HorizonStream, 1-frame estimates (5.2 MiB, 2.6 MiB) let a 15.5 MiB static buffer set the cap, causing 10-frame execution to pack 51.6 + 51.8 + 26.2 = 133.9 MiB into one chunk.

#### 6.1.3 Workspace Allocation Policies and Peak Heap Reduction

Table 6.3 summarizes six DDR workspace allocation designs.

| Workspace Allocation Policy | Measured Behavior |
|---|---|
| Single monolithic DDR arena | 131–245 MiB chunks; fails IOVA allocation under heavy `dma-buf` load |
| Arena cap from static 1-frame sizes | Multi-frame HorizonStream still creates 136 MiB and 80 MiB chunks |
| Separate arena per non-overlapping group (unpacked) | Small chunks, but repeated heap growth slows setup (+51% VGGT, +76% AnySplat) and inflates DTLB misses (Section 3.4.1) |
| Runtime size-descending packing, capped at max single tensor | Fewer arenas and lower footprint (Cosmos3-Edge vision: 7 arenas / 92.5 MiB → 2 arenas / 81.9 MiB vs. 90 MiB per-tensor) |
| Runtime descending packing + intra-call retention | Eliminates mid-call free/reallocate churn |
| Runtime descending packing + cross-call best-fit slot reuse | Eliminates inter-call `MUNMAP`/`MMAP` churn and cuts peak heap by 16%–63% (Table 6.4) |

Containers that free before reallocating (such as `reserve` on a non-shrinking buffer) cause severe `MUNMAP`/`MMAP` thrashing if an arena is resized mid-call (3+2+2+2 MiB `MUNMAP` and 3+3+3 MiB `MMAP` on ABOT Recon, adding ~5 ms to frame-0 DINOv2). Allocated arenas should never be grown mid-call; additional capacity should be appended as a new arena. Table 6.4 shows peak heap reductions achieved by bounded size-descending packing with best-fit slot reuse relative to per-tensor allocation.

| Model | Per-Tensor Peak Heap (MiB) | Bounded Packed Arena Peak Heap (MiB) | Reduction |
|---|---|---|
| HorizonStream | 486 | 408 | −16.0% |
| VGGT | 522 | 362 | −30.7% |
| AnySplat | 589 | 404 | −31.4% |
| RoMa v2 | 824 | 354 | −57.0% |
| LoMa | 695 | 296 | −57.4% |
| SAM 2.1 | 252 | 105 | −58.3% |
| ALIKED | 94 | 35 | −62.8% |

### 6.2 Thread Pool Cold Start and First-Call Variance

Spawning worker threads and allocating stacks on a session's very first parallel dispatch costs 640–1430 µs on ALIKED (vs. 24 µs on subsequent calls); inserting a dummy empty dispatch beforehand absorbed 736–1419 µs and dropped the first real kernel to 26 µs. Exhaustive data-side probes on ALIKED's first `conv1` (pre-touching inputs/pages, pre-zeroing outputs, `memcpy` row staging, disabling prefetch, and touching every 4 KB arena page) had zero effect, whereas initializing the pool beforehand dropped `conv1` from 2.35–2.58 ms to 1.57 ms, confirming that the excess resides on the initial thread-pool startup path (though why two binary layouts differed by 0.7–0.9 ms in pool startup remains open).

Across repeated OS processes on ALIKED `block1` `conv1`, active first-call work stayed invariant at 2.63–2.66 ms (`pcycle`), while core-wide halt time varied from 4.3 to 7.8 ms across processes and vanished on call 2+. First-call benchmarks must therefore inspect `pcycle` separately from wall time and ensure consistent timer placement relative to initial workspace allocation (which alone accounts for 7–8 ms on ALIKED call 1).

### 6.3 Inter-Dispatch Control-Path Overhead

Between consecutive short dispatches, single-threaded dispatch scaffolding stays warm in L1/L2 and differs by <1k pcycles across designs. **Immediately after a multi-million-pcycle kernel**, however, L1 and L2 have evicted the control path's instructions and data structures, turning every extra lookup, `memset`, or call on the dispatch path into cold misses.

In SAM 2.1 mask-decoder `tokens`, traversing a richer dispatch wrapper (session resource lookup, lock acquisition, and 1 KB = eight 128 B lines of progress-struct `memset`) vs. entering `run_parallel` directly added +43.7k pcycles across inter-dispatch gaps—concentrated immediately after large kernels (`fc1` → `fc2`: 2.5–2.8k → 6.8–6.9k pcycles; `fc2` → `key`: 7.7k → 11.4–15.3k; `IU_NO_PKT` 0.9–1.1k → 2.9k; L1 D-cache misses 0.03–0.4k → 0.36–2.1k). Similar post-large-kernel gaps appeared on LoMa LightGlue `attention` (+99k pcycles across 54 dispatches) and HorizonStream `fc2` (`CYCLES_1` rising from 1.96M to 6.04M/run, +2.0k/interval).

Table 6.5 lists measured cold-execution costs of individual operations on the inter-dispatch path.

| Control-Path Addition | Cold Cost per Dispatch | Measured Mechanism |
|---|---|---|
| One `memcpy@plt` call (36 B struct) | +2.25k pcycles | Direct path (5.61k) vs. wrapper without copy (6.98k) vs. wrapper with 4 B-aligned struct copy (9.23k): PLT/GOT/`libc` are cold after a 3M-pcycle kernel, raising L1 D-misses (5.6 → 8.6 → 11.4) and L2 read misses (2.6 → 5.1 → 6.4). Across 1152 VGGT dispatches: +2.6M pcycles (+0.07%–+0.09%). `__builtin_memcpy_inline` avoids the call at +20.2 KB `.text` |
| Out-of-line 420 B `start` method | +1.1k pcycles | Weak dynamic symbol call (Section 5.3.3) |
| Out-of-line argument builder `of()` | +2–+5 µs | Exceeding inline threshold 87 (~+3k halt/fetch cycles; Section 5.3.1) |
| Copying a 144 B context object | ~800 cycles | Triggered PLT `memcpy` (37–40× in LightGlue = +9 µs); replacing with a 12 B handle eliminated the cost and shrank `.text` by 78 KB |

Minimizing zero-initialized progress state and passing resource pointers directly rather than looking them up per dispatch are effective ways to keep inter-dispatch paths compact.

### 6.4 Cold Single-Threaded Setup and Planning Code

When dynamic shapes or scratchpad budgets require per-call setup and planning on the scalar core before launching kernels, three Hexagon v75 characteristics govern single-threaded performance:

1. **Straight-line code vs. table-driven 64-bit bitset loops**: Iterating 64-bit bitmasks over cold `.rodata` metadata tables is slow on Hexagon v75 (15.9k cycles on 26-tensor XFeat, 11.8k on 9-tensor SuperPoint, and 10.5–12.5k on 6-tensor LightGlue), roughly 2× slower than an unconditional straight-line fast path for common-case shapes (8.5k, 5.2k, and 4.0–5.3k cycles, respectively; a purely static single-pass layout without dynamic fit validation or slot selection took 4.8k, 4.2k, and 3.8–4.5k, while per-tensor conditional two-pass branching took 22.9k on XFeat). Pairing a straight-line fast path with a table-driven fallback preserves generality without penalizing common cases.
2. **64-bit arithmetic and integer division on cold paths**: Evaluating a tiling cost function involving 64-bit arithmetic and integer divisions across $6 \times 5 \times 2$ candidates cost 3–4k cycles per invocation. Redundantly invoking it ~156 times during per-call setup on HorizonStream consumed ~542k–544k pcycles (~363 µs across measurement runs); short-circuiting fixed-size cases and hoisting stream-size calculation to run once cut setup to 155k pcycles (Table 6.6).
3. **Runtime `.rodata` table indexing vs. template constant folding**: Passing subproblem indices as runtime integers forced loops over two cold `.rodata` tables, adding +2.7–3.3k cycles on compact workloads (SAM 2.1 conditioning, LightGlue). Promoting indices to C++ template parameters folded lookups into immediates, shrinking `.rodata` by 43 KB at only +608 B `.text` (shared helper instantiations are duplicated where reused) and further reducing HorizonStream setup to 112k pcycles.

| Workload (Per-Call Cold Setup pcycles) | Unoptimized | Redundant Divisions Hoisted | Template Constant-Folded |
|---|---|---|---|
| HorizonStream frames | 542k | 155k | 112k |
| ABOT Recon frames | 227k | 85k | 75k |
| RoMa v2 features | 42k | 35k | 29k |
| RoMa v2 match | 84k | 84k | 80k |
| LoMa | 97k | 87k | 84k |
| SAM 2.1 conditioning | 14.1k | 17.9k | 14.9k |
| LightGlue (XFeat / SuperPoint / ALIKED) | 18.2k / 22.9k / 21.5k | 22.4k / 24.6k / 24.5k | 20.9k / 21.3k / 22.1k |

---

## 7. Design and Engineering Principles for Hexagon v75

### Memory Hierarchy and Allocation

1. **Keep scalar-accessed buffers in DDR** (Section 3.2): L1/L2-cached DDR outperforms uncached scalar VTCM accesses.
2. **Align DDR buffers to 128 B cache lines, never 4096 B pages** (Section 3.3.1): Page alignment stalls concurrent UDMA weight reads (+63% DMA read cycles, +11% `fc2` on Cosmos3-Edge Prefill; internal memory-system contention hypothesized).
3. **Avoid buffer-bloating padding to work around cache conflicts** (Section 3.1.3): Larger footprints add heap chunks and increase DTLB misses.
4. **Audit head-major tensor strides against the 128 KB L2 period** (Section 3.1.3): When $\text{blocks} \times 4\text{ KB}$ causes >8-way collisions, apply zero-bloat K/V striping within the 24-bit 2D DMA stride limit.
5. **Pack DDR workspaces by runtime size, capped at the largest single tensor** (Section 6.1.2): Prevents >100 MiB power-of-two IOVA allocation failures while avoiding multi-chunk DTLB/MMAP overhead.
6. **Never resize an allocated workspace arena mid-call** (Section 6.1.3): Append new arenas instead of triggering free-before-realloc `MUNMAP`/`MMAP` stalls.
7. **Place profiling buffers in `.bss`, never on the DSP heap** (Section 6.1.1): Prevents allocator perturbations and spurious FastRPC `MMAP` halts.

### Kernel Code, Compilation, and Linking

8. **Hoist loop bounds and scalar factors into local variables** (Sections 4.1.1, 5.3.4): Eliminates alias-induced scalar reloads and DDR-backed HVX vector spills.
9. **Keep dispatch argument builders compact and compute derived fields lazily** (Section 5.3.1): Stays under LLVM's callsite inline threshold (87 in our LTO builds) and avoids `memset@plt`.
10. **Wrap internal header namespaces in `visibility(hidden)`** (Section 5.3.3): Prevents weak dynamic symbol export from blocking LTO calling-convention optimization and inflating the GOT.
11. **Keep inter-dispatch control paths free of calls and `memcpy`** (Section 6.3): After multi-million-cycle kernels evict L1/L2, each cold call or PLT jump costs ~1–2k pcycles (up to several µs).
12. **Fold cold setup lookups at compile time and hoist 64-bit divisions** (Section 6.4): Straight-line immediate code outperforms cold `.rodata` bitset loops on Hexagon v75.
13. **Avoid pointer-relocated static tables** (Sections 3.4.2, 5.4): `.data.rel.ro` growth pushes `.got`/`.got.plt` across 4 KB page boundaries; verify large `.rodata` table alignment (`kInt8Scales`) when `.rodata` shifts.
14. **Benchmark worker inlining and loop unrolling on hardware, tracking `HVX_PKT`** (Sections 4.2, 4.3): Neither total packet counts nor outlining wins on sibling kernels generalize reliably.
15. **Keep instrumentation hooks unconditional and outside status-conversion helpers** (Section 5.3.2): Preserves static branch probabilities across LTO's 2% cold-block cutoff.

### Measurement and Attribution

16. **Use `-falign-functions=64` builds and check normalized disassembly first** (Sections 2.4, 5.1): Identical machine code rules out compiler codegen and isolates layout, spillover, or runtime causes.
17. **Evaluate coupled stages and full calls together** (Sections 3.1.4, 3.3.2, 4.4): L2 dirty writebacks, driver weight prefetching, and 4000-iteration driver spin migrate across stage timers.
18. **Require bidirectional timing controls before acting on replay counters** (Sections 3.4.3, 3.5): Millions of page-cross or bank-conflict replays can have zero measurable latency cost in some kernels and major cost in others.
19. **Do not hide startup or wake-up costs outside stage timers** (Sections 4.4, 6.2): Pre-spawning pools or keeping drivers spinning shifts accounting without reducing work.

---

## 8. Open Problems and Limitations

1. **`kInt8Scales` large-page boundary crossing (Section 3.4.2)**: The 256 KB quantization table still straddles a large-page boundary in unpadded builds. Candidate fixes are 256 KB symbol alignment (at the cost of ELF file padding) or indexing relative to an interior pointer near `+0x20000` (preventing compiler base-pointer folding).
2. **Narrow `.got.plt` 4 KB page margin (Sections 3.4.2, 5.4)**: `.got.plt` sits ~400 B (`0x190` B) below a 4 KB boundary; automated link-time assertions should enforce single-page GOT residency.
3. **Pool cold-start delta across binary layouts (Section 6.2)**: Why initial thread-pool creation on ALIKED differed by 0.7–0.9 ms between two binary layouts remains unattributed.
4. **Miss-free `IU_NO_PKT` bubbles in ABOT Recon frame attention (Section 5.2)**: A +0.05% to +0.15% (+5.2% `IU_NO_PKT`) delta across identical machine instructions in aligned builds has not yet been localized between the worker loop and thread-pool spin loop.
5. **Stack-frame table page-crossing share (Section 3.4.2)**: Isolating `sources[32]` stack-page crossings from GOT crossings and testing page-aligned worker stacks remain open.
6. **Normalization-tile L1 store-miss asymmetry (Sections 3.1.2, 3.5)**: Aligned VGGT/AnySplat `qkv` showed ~15k cycles/dispatch of data-unit stall alongside +8k L1 store misses in normalization tiles, whereas `fc1` incurred +14k extra L1 store misses with zero slowdown; the responsible store and reason for asymmetry are unknown.
7. **Internal microarchitectural confirmation**: Direct measurement of software jTLB refill latency (~10k cycles estimated, Section 3.4.1), pinpointing the internal arbiter behind 4096 B alignment UDMA stalls (Section 3.3.1), and directly decomposing compute–DMA overlap in staged `im2col` (Section 3.3.3) remain future work.

---

## 9. Conclusion

Across 12 vision and spatial perception workloads on the Qualcomm QCS8275 Hexagon v75 cDSP, empirical PMU analysis and controlled A/B experiments show that achieved performance is governed as much by deterministic microarchitectural, linker, and OS/runtime interactions as by kernel arithmetic. Unhashed 128 KB-period L2 indexing, 4 KB GOT and large-page `.rodata` boundary replays, 32-byte fetch alignment, LTO callsite thresholds, 2% cold-block heuristics, C++ header visibility, FastRPC `MMAP` core halts, and post-kernel cold control paths each routinely move latency by 0.5% to over 10% without altering algorithmic work.

At the same time, apparent stage regressions frequently represent cross-stage transfers of L2 writebacks, prefetch DMA, or thread spin cycles, while dramatic increases in replay or total packet counts can be timing-neutral. Combining function-aligned builds, normalized disassembly checks, PMU workload-vs-stall separation, and bidirectional controls provides a reliable foundation for performance engineering on Hexagon cDSPs.

---

## Appendix A: Reference of Key PMU Hardware Events

| Category | Event Name | ID | Primary Diagnostic Use |
|---|---|---|---|
| **Execution & Threading** | `COMMITTED_PKT_ANY` | `0x3` | Total workload (committed VLIW packets) |
| | `CYCLES_1..4_THREAD_RUNNING` | `0x3b`–`0x3e` | Cycles with 1–4 hardware threads active |
| | `CYCLES_5_THREAD_RUNNING` / `CYCLES_6_THREAD_RUNNING` | `0xa` / `0xb` | 5–6 active threads (driver spin spillover) |
| **Stall Breakdown** | `IU_NO_PKT_PVIEW_CYCLES` | `0xe8` | Instruction-fetch bubbles (code alignment, cold code) |
| | `DU_CACHE_MISS_PVIEW_CYCLES` | `0xe9` | Data-cache miss stalls |
| | `DU_BUSY_OTHER_PVIEW_CYCLES` | `0xea` | Other data-unit stalls (replays, etc.) |
| | `COPROC_BUSY_PVIEW_CYCLES` | `0xed` | HVX / HMX coprocessor contention stalls |
| | `SYSTEM_BUSY_PVIEW_CYCLES` | `0xef` | System bus / external environmental contention |
| **L1 / L2 Cache** | `ICACHE_DEMAND_MISS` | `0x12` | L1 instruction misses (cold code) |
| | `DCACHE_DEMAND_MISS` / `DCACHE_STORE_MISS` | `0x13` / `0x14` | L1 data load / store misses |
| | `L2_IU_ACCESS` / `L2_IU_MISS` | `0x76` / `0x77` | L2 instruction accesses and misses (code eviction) |
| | `L2_DU_READ_MISS` | `0x7d` | L2 scalar data read misses |
| **Replays & TLB** | `ANY_DU_REPLAY` | `0x21` | Total data-unit packet replays |
| | `DU_BANK_CONFLICT_REPLAY` | `0xa1` | Scalar load bank conflicts (Section 3.5) |
| | `L2_FIFO_FULL_REPLAY` | `0xa3` | L2 request queue full replays |
| | `PORT_CONFLICT_REPLAY` | `0xba` | Cache port conflict replays |
| | `PAGE_CROSS_REPLAY` | `0xbd` | TLB page-boundary crossing replays (Section 3.4.2) |
| | `DTLB_MISS` / `JTLB_MISS` / `ITLB_MISS` | `0xb3` / `0x58` / `0x6c` | TLB miss counts (Section 3.4.1) |
| **AXI & HVX** | `AXI_READ_REQUEST` / `AXI_WRITE_REQUEST` | `0x40` / `0x42` | Off-chip DDR 128 B read / write requests |
| | `HVXLD_L2` / `HVXLD_L2_MISS` | `0x118` / `0x11a` | HVX L2 loads and misses |
| | `HVXST_L2` / `HVXST_L2_MISS` | `0x123` / `0x124` | HVX L2 stores and misses |
| | `HVX_PKT` | `0x111` | Packets containing HVX instructions (Section 4.3) |
| **UDMA** | `UDMA_ACTIVE_CYCLES` | `0x240` | Active DMA cycles |
| | `UDMA_STALL_DESCRIPTOR_FETCH` | `0x241` | DMA descriptor fetch stalls |
| | `UDMA_DESCRIPTOR_DONE` | `0x24d` | Completed DMA descriptors (DMA workload) |
| | `UDMA_NONCOHERENT_RD_CYCLES` | `0x262` | Non-coherent DMA read cycles (Section 3.3.1) |
| | `UDMA_RD_BUFFER_LEVEL_LOW..FULL` | `0x266`–`0x269` | DMA read-buffer occupancy distribution |

---

## Appendix B: Symptom-to-Cause Diagnostic Reference

Use this table after confirming that workload counters (`COMMITTED_PKT_ANY`, HVX loads/stores, AXI bytes, `UDMA_DESCRIPTOR_DONE`) match across builds. If workload counters differ, inspect generated instructions first (Sections 4.1, 5.3).

| Observed Symptom | Likely Root Cause | Section |
|---|---|---|
| Wall time grows while `pcycle` does not | Core-wide halt from FastRPC heap `MMAP`/`MUNMAP` or first-call thread startup | 6.1.1, 6.2 |
| Only the first call is slow | Initial workspace `MMAP`, thread-pool creation, or process-level halt variance | 6.2 |
| Only `HVXLD_L2_MISS` / `HVXST_L2_MISS` differ | DDR buffer set aliasing or head-major L2 set overflow | 3.1.2, 3.1.3 |
| Only `AXI_WRITE_REQUEST` is elevated | Dirty L2 line writebacks deferred from a preceding stage or call | 3.1.4 |
| `HVXLD_L2` / `HVXST_L2` up by $k \times \text{iterations}$; misses equal | HVX vector register spills/reloads on the DDR stack | 4.1.1 |
| `IU_NO_PKT` elevated with unchanged L1/L2 I-cache misses | Function/loop offset relative to 32 B fetch boundaries | 5.1, 5.2 |
| `IU_NO_PKT` and `ICACHE_DEMAND_MISS` elevated between dispatches | Longer control path running cold after multi-million-cycle kernels | 6.3 |
| `L2_IU_MISS` elevated | Code growth elsewhere evicting hot instructions from L2 | 5.2 |
| `CYCLES_1` elevated | Longer single-threaded execution (inter-dispatch path or per-call setup) | 6.3, 6.4 |
| `CYCLES_5` / `CYCLES_6` shift reciprocally between adjacent stages | Driver thread 4000-iteration idle-spin spillover | 4.4 |
| `PAGE_CROSS_REPLAY` in $10^4$–$10^7$ range | GOT, 256 KB `.rodata` table, or stack array straddling a page boundary | 3.4.2 |
| `DU_BANK_CONFLICT_REPLAY` up 10×–100× | `deallocframe` + arg load or loop struct reload (confirm impact via control) | 3.5 |
| Sharp jump in `DTLB_MISS` | Unpacked/staggered buffers exceeding concurrent large-page capacity (~6–8 pages) | 3.4.1 |
| `UDMA_NONCOHERENT_RD_CYCLES` up; read buffer mostly `LOW` | 4096 B DDR buffer alignment contending with weight UDMA reads | 3.3.1 |
| DMA descriptors/cycles shift between normalization and GEMM | Driver thread weight-prefetch overlap across stage boundary | 3.3.2 |
| Fewer total packets yet higher `COPROC_BUSY` | Higher `HVX_PKT` increasing 4-thread HVX contention | 4.3 |
| Elevated `SYSTEM_BUSY` | External board activity (log transfers, concurrent sessions, host load) | 2.4 |
| Identical machine code and counters yet different latency | Code alignment against 32 B fetch boundaries; verify with `-falign-functions=64` and `nop` padding | 5.1 |
