# Hexagon v75 DSP Optimization Guide: Roofline Modeling, Lower-Bound Estimation, and Closed-Loop Workflow

This guide defines a methodology for implementing and optimizing operators and end-to-end neural network graphs in [`benzene/dsp/`](../benzene/dsp) on the Qualcomm QCS8275 Hexagon v75 cDSP (VENTUNO Q). It combines a calibrated multi-engine hardware roofline model, closed-form lower-bound and production-target latency estimators, and a deterministic two-altitude closed-loop optimization workflow designed for both human engineers and automated coding agents.

Use this guide alongside its two companion references:

- **[`docs/dsp-template-library.md`](dsp-template-library.md)** for the C++23 template APIs, tile memory layouts, `schedule::{Primitive, Pipeline, Dataflow, Graph}` contracts, and coding conventions.
- **[`docs/dsp-performance-notes.md`](dsp-performance-notes.md)** for empirical microarchitectural measurements (L2 set indexing, VTCM vs. DDR placement, UDMA page-alignment contention, HVX register spills, LTO/linker layout effects, and hardware PMU event definitions).

---

## Contents

- [1. Optimization Philosophy and Two-Altitude Closed-Loop Architecture](#1-optimization-philosophy-and-two-altitude-closed-loop-architecture)
  - [1.1 First-Principles Lower-Bound and Target Latency Modeling](#11-first-principles-lower-bound-and-target-latency-modeling)
  - [1.2 Two-Altitude Fractal Optimization Architecture](#12-two-altitude-fractal-optimization-architecture)
  - [1.3 Separation of Deterministic Gates and Design Synthesis](#13-separation-of-deterministic-gates-and-design-synthesis)
- [2. Hexagon v75 Multi-Engine Roofline Model](#2-hexagon-v75-multi-engine-roofline-model)
  - [2.1 Clock Domain, Concurrency Model, and Calibrated Engine Ceilings](#21-clock-domain-concurrency-model-and-calibrated-engine-ceilings)
  - [2.2 Tri-Engine Roofline Formulation and Ridge Points](#22-tri-engine-roofline-formulation-and-ridge-points)
  - [2.3 HMX Tile-Occupancy Crossover Law ($\rho_{\min}$)](#23-hmx-tile-occupancy-crossover-law-rho_min)
- [3. Analytical Lower-Bound ($T_{\text{floor}}$) and Production-Target ($T_{\text{target}}$) Estimation](#3-analytical-lower-bound-t_textfloor-and-production-target-t_texttarget-estimation)
  - [3.1 Operator-Level Cycle Equations](#31-operator-level-cycle-equations)
  - [3.2 Calibrated HVX Per-Vector Cost Reference](#32-calibrated-hvx-per-vector-cost-reference)
  - [3.3 Graph-Level Composition: $T_{\text{floor}}$ vs. $T_{\text{target}}$](#33-graph-level-composition-t_textfloor-vs-t_texttarget)
  - [3.4 Empirical Validation Across CNN, ViT, and LLM Workloads](#34-empirical-validation-across-cnn-vit-and-llm-workloads)
- [4. Altitude 1: End-to-End Graph Optimization Workflow](#4-altitude-1-end-to-end-graph-optimization-workflow)
  - [4.1 Phase 1 — Preflight, Precision–Schedule Co-Design, and Functional Baseline](#41-phase-1--preflight-precisionschedule-co-design-and-functional-baseline)
  - [4.2 Phase 2 — Analytical Budget, System-Boundary Attribution, and Warm Graph Profiling](#42-phase-2--analytical-budget-system-boundary-attribution-and-warm-graph-profiling)
  - [4.3 Phase 3 — Amdahl Triage by Recoverable Slack](#43-phase-3--amdahl-triage-by-recoverable-slack)
  - [4.4 Phase 4 — Cheapest-First Graph, Algebraic, Memory, and System Levers](#44-phase-4--cheapest-first-graph-algebraic-memory-and-system-levers)
  - [4.5 Phase 5 — Coupled Whole-Graph Integration and Regression Verification](#45-phase-5--coupled-whole-graph-integration-and-regression-verification)
- [5. Altitude 2: Single-Kernel Closed-Loop Optimization Workflow](#5-altitude-2-single-kernel-closed-loop-optimization-workflow)
  - [5.1 Iterative Loop Structure (`Specify` $\rightarrow$ `Synthesize` $\rightarrow$ `Gate` $\rightarrow$ `Diagnose`)](#51-iterative-loop-structure-specify-rightarrow-synthesize-rightarrow-gate-rightarrow-diagnose)
  - [5.2 Gate 1 — Compile, Static Disassembly, and Layer-Boundary Audit](#52-gate-1--compile-static-disassembly-and-layer-boundary-audit)
  - [5.3 Gate 2 — Cascaded Numerical Correctness and Invariance Verification](#53-gate-2--cascaded-numerical-correctness-and-invariance-verification)
  - [5.4 Gate 3 — Controlled Hardware Timing and PMU Attribution](#54-gate-3--controlled-hardware-timing-and-pmu-attribution)
- [6. Bottleneck Diagnosis and Transformation Playbook](#6-bottleneck-diagnosis-and-transformation-playbook)
  - [6.1 Roofline Regime Classification](#61-roofline-regime-classification)
  - [6.2 Transformation Catalog by Limiting Resource](#62-transformation-catalog-by-limiting-resource)
  - [6.3 Proven Anti-Patterns and Dead Ends on Hexagon v75](#63-proven-anti-patterns-and-dead-ends-on-hexagon-v75)
- [7. Stopping Criteria and Optimization Sign-Off Checklist](#7-stopping-criteria-and-optimization-sign-off-checklist)
  - [7.1 Quantitative Convergence Criteria](#71-quantitative-convergence-criteria)
  - [7.2 Final Hygiene and Sign-Off Checklist](#72-final-hygiene-and-sign-off-checklist)

---

## 1. Optimization Philosophy and Two-Altitude Closed-Loop Architecture

### 1.1 First-Principles Lower-Bound and Target Latency Modeling

On a statically scheduled VLIW + matrix/vector scratchpad processor such as the Hexagon v75 cDSP, execution time is governed by deterministic physical capacities: HMX tile issue slots, 4-thread HVX vector pipe issue slots, 8 MiB VTCM residency, and 2D UDMA / LPDDR5 transfer rates. When DCVS is locked at `1497.6 MHz` ([`runtime/session.h`](../benzene/dsp/runtime/session.h)), warm steady-state execution exhibits `~±0.3%` end-to-end variance.

Every optimization task therefore begins by computing two analytical bounds directly from tensor shapes and data types:

1. **$T_{\text{floor}}$ (Hardware Roofline Floor)**: The physical minimum latency assuming 100% overlap across HMX, 4-thread HVX, and interior UDMA streams, zero register spills, hardware `loop0`/`loop1` inner loops, and zero inter-stage barrier stalls.
2. **$T_{\text{target}}$ (Practical Production Target)**: Adds irreducible accumulator readout costs, realistic pipeline fill/drain tails across synchronization boundaries, and sustained UDMA transfer rates (`1.04×–1.14×` $T_{\text{floor}}$, corresponding to `88%–96%` roofline efficiency). Matching or beating $T_{\text{target}}$ indicates near-saturation hardware utilization across the active engines.

### 1.2 Two-Altitude Fractal Optimization Architecture

Optimization operates across two coupled altitudes—a whole-model **Graph Workflow** at the outer loop that prioritizes bottlenecks and tunes cross-operator scheduling, and a **Kernel Workflow** invoked recursively on individual stages whose measured latency still exceeds $T_{\text{target},i}$:

```mermaid
flowchart TD
    A["Altitude 1: End-to-End Graph Workflow"] --> B["1. Preflight & Reference Baseline (FP32 / Q-sim)"]
    B --> C["2. Analytical Floor (T_floor, T_target) & Warm Graph Profile"]
    C --> D["3. Amdahl Triage by Recoverable Slack (T_meas - T_floor)"]
    D --> E["4. Cheapest-First Graph Levers (VTCM, WStream, Algebraic Rewrite, Cross-Op Overlap)"]
    E --> F{"Any Stage Still > T_target with Meaningful E2E Slack?"}
    F -- "Yes" --> G["Altitude 2: Single-Kernel Closed-Loop Workflow"]
    G --> H["Synthesize Candidate -> Gate 1 (Disasm) -> Gate 2 (Correctness) -> Gate 3 (Aligned ABBA + PMU)"]
    H --> I{"Keep if Correct & Faster"}
    I --> C
    F -- "No (Converged)" --> J["5. Coupled Whole-Graph Verification & Hygiene Sign-Off"]
```

Optimizing at **Altitude 1** first is mandatory on Hexagon v75: co-designing quantization contracts, applying algebraic operator rewrites, splitting oversized weight streams, selecting per-stage batch chunk sizes, or overlapping an HVX stage against an adjacent HMX-bound stage routinely eliminates `10%–60%` of latency without writing low-level kernel code, and alters the exact shape or fusion contract that **Altitude 2** would otherwise optimize in isolation.

### 1.3 Separation of Deterministic Gates and Design Synthesis

Whether executed manually or driven by an autonomous coding agent, the optimization loop strictly separates **creative technical judgment** from **deterministic acceptance gates**:

- **Design synthesis (human / agent judgment)**: Co-designing quantization contracts, selecting algebraic reformulations and fusion boundaries, choosing per-stage chunking and residency, restructuring stage pipelines, and interpreting PMU + disassembly diffs to form falsifiable hypotheses.
- **Deterministic gates (non-negotiable programmatic checks)**:
  1. **Static Disassembly & Boundary Gate**: Zero DDR-stack vector spills, hardware `loop0` generation, zero unintended software divisions or PLT `memcpy`/`memset`, and strict architectural layer-boundary compliance across DSP, host, and Python packages.
  2. **Correctness & Invariance Gate**: Export-time headroom/packer unit tests, batch-invariance parity ($B > 1$ vs. $B = 1$), and on-board numerical + task-metric accuracy vs. reference FP32 / fake-quant oracles. **Candidates failing correctness are never timed or kept.**
  3. **Controlled Timing Gate**: Function-aligned (`-falign-functions=64`) ABBA interleaved hardware runs (`A -> B -> B -> A`) attributing both host FastRPC wall time and on-DSP QTimer/PMU counters across coupled stage pairs and full graphs—never trusting single unaligned runs or static total-packet counts.

---

## 2. Hexagon v75 Multi-Engine Roofline Model

### 2.1 Clock Domain, Concurrency Model, and Calibrated Engine Ceilings

With DCVS disabled by `Session::open()`, QCS8275 Hexagon v75 runs at a locked core clock:

$$f_{\text{clk}} = 1497.6\text{ MHz} = 1.4976\text{ pcycles/ns} = 1497.6\text{ pcycles/µs}, \qquad f_{\text{qtimer}} = 19.2\text{ MHz}\;\;(1\text{ tick} = 78.0\text{ pcycles})$$

In `benzene`, active schedules drive **three hardware engines concurrently**:

1. **1× HMX matrix engine** on the dedicated `"benzene_driver"` thread (holding `runtime::HmxHold`),
2. **4× 128-byte HVX vector contexts** across 4 worker threads (`tid = 0..3`, sharing HVX execution pipes via 6-thread SMT), and
3. **2D User-Mode DMA (`runtime::DmaRing`)** transferring weights and boundary tiles asynchronously between 64-bit LPDDR5-6400 DRAM (`51.2 GB/s` theoretical peak) and 8 MiB VTCM.

Table 2.1 summarizes the architectural peaks and empirically calibrated sustained ceilings measured on VENTUNO Q hardware.

| Engine / Subsystem | Operation / Mode | Granularity | Architectural Peak | Sustained Production Rate (`benzene`) |
|---|---|---|---|---|
| **HMX (INT8)** | `uint8 × int8 -> int32` `:deep` | `64×32 × 32×32` (`65,536` MACs) | **`4` pcycles/tile** (`16,384` MACs/cyc, `49.07` TOPS) | `4.3–5.2` cyc/mul (dual-acc `mxswapacc`; `~5.0–5.2` under 4-worker HVX SMT) + `6–10` cyc/output-tile `:after:sat.ub` (`35–42` TOPS sustained) |
| **HMX (INT8)** | `uint8 × int8 -> int32` `:single` | `64×32 × 32×32` strided (`65,536` MACs) / `32×32 × 32×32` crouton (`32,768` MACs) | **`4` pcycles/tile** (`16,384` / `8,192` useful MACs/cyc) | `4.3–5.3` cyc/tile when dual-acc pipelined via `mxswapacc` |
| **HMX (INT8)** | Exact `int32` byte-slice store | `4 × 2048 B` (`64×32` `int32`) | `24–32` pcycles/output tile | `~28` cyc/output tile (`:after:retain.ub` ×3 + `:after.ub`) |
| **HMX (FP16)** | `_Float16 × _Float16 -> _Float16` | `32×32 × 32×32` (`32,768` MACs) | **`16` pcycles/tile** (`2,048` MACs/cyc, `6.13` TFLOPS) | `16.0` cyc/mul + `8` cyc/output-tile scale+store (`4.8–5.6` TFLOPS) |
| **HVX (4 workers)** | `vrmpy` INT8 dot product | `128 B` (`512` MACs / instr) | `1,024` MACs/cyc (`2` instr/cyc, `3.07` TOPS) | `650–850` MACs/cyc in zero-spill `loop0` (`2.0–2.5` TOPS) |
| **HVX (4 workers)** | `vlut32` table lookup (`VPERM`) | `32 B` bank / `vlut32` instr | `1` `VPERM` instr/cyc (`128 B` `u7` in `4` cyc) | `5.0–5.5` cyc/vec (`u7`, `4` ops) · `9.0–10.0` cyc/vec (`u8`, `8` ops) |
| **HVX (4 workers)** | `VALU` byte/word vector math | `128 B` / instr | `2` `VALU` instr/cyc (`256 B/cyc`) | `3.0–3.5` cyc/vec (4-op `FastAdd`, including `2` VTCM loads + `1` store) |
| **VTCM (8 MiB)** | On-chip scratchpad R/W | `128 B` HVX / `2048 B` HMX | `> 300 GB/s` (`> 200 B/cyc`) | Non-limiting for HVX/HMX/UDMA; **slow for uncached scalar accesses** |
| **L2 Cache (1 MiB)** | 8-way, `128 B` line, unhashed `128 KiB` period | `128 B` line (`~2.1` cyc hit, `~19.7` cyc miss) | `~192 GB/s` | `110–150 GB/s` across 4 HVX workers (full-line `128 B` stores elide read) |
| **DDR Sequential** | Large UDMA stream or 4-thread `l2fetch` GEMV | `>= 1 MiB` (`128 B` aligned) | `51.2 GB/s` (`34.2 B/cyc`, LPDDR5-6400) | **`44–47 GB/s`** (`29.5–31.5 B/cyc`, `86%–92%` of DRAM peak) |
| **DDR Medium UDMA** | Multi-layer CNN `ResidentConvStream` / tile DMA | `16–512 KiB` (`128 B` aligned) | `51.2 GB/s` | **`34–40 GB/s`** (`23–27 B/cyc`) + `0.6–0.9 µs` ring setup/drain |

### 2.2 Tri-Engine Roofline Formulation and Ridge Points

Unlike a standard 2D CPU/GPU roofline (compute vs. DRAM bandwidth), a Hexagon v75 kernel is bounded by the maximum of **three concurrent resource timelines**:

$$T_{\text{stage}} \;\ge\; \max\!\left(\,T_{\text{HMX}},\;\; T_{\text{HVX}},\;\; T_{\text{DMA}}\,\right) + T_{\text{tail}}$$

Two dimensionless ratios determine which engine governs latency:

1. **Matrix-to-DDR Operational Intensity ($I_{\text{HMX}}$)**:
   $$I_{\text{HMX}} = \frac{\text{MACs}_{\text{HMX}}}{B_{\text{DDR}}} \quad [\text{MACs / byte}]$$
   Comparing peak HMX rate against sustained DDR bandwidth yields the **compute–memory ridge points**:
   - **INT8 (`uint8 × int8`)**: $I_{\text{ridge,INT8}} = \frac{16384\text{ MACs/cyc}}{26\text{–}31\text{ B/cyc}} \approx \mathbf{530\text{–}630\text{ MACs/B}}$ (`1,060–1,260 OPs/B`; `~420–530 MACs/B` against sustained HMX).
     - Single-batch `1×1` pointwise layers on small feature maps (e.g., $20 \times 20 = 400\text{ px} < 530\text{–}630$ when activations are VTCM-resident and weights stream once from DDR) fall *below* the ridge point unless weights are prefetched while an adjacent `3×3` layer runs on HMX.
     - Multi-image batches ($B \ge 2$) or spatial resolutions $\ge 32 \times 32$ ($1024\text{ px}$) sit cleanly in the compute-bound regime once weights stream via `Start<WStream>`.
   - **FP16 (`_Float16 × _Float16`)**: $I_{\text{ridge,FP16}} = \frac{2048\text{ MACs/cyc}}{30\text{ B/cyc}} \approx \mathbf{68\text{ MACs/B}}$ (`136 FLOPs/B`, or `~136` tokens per FP16 weight matrix).
2. **Matrix-to-Vector Balance Ratio ($R_{\text{HMX/HVX}}$)**:
   $$R_{\text{HMX/HVX}} = \frac{T_{\text{HMX}}}{T_{\text{HVX}}}$$
   - **$R_{\text{HMX/HVX}} > 1.2$ (HMX-dominated)**: HVX workers have idle slack during HMX execution. Fuse or co-schedule auxiliary HVX work (`im2col` tap packing, pooling, next-layer Toeplitz weight expansion, residual addition) into this pipeline so HVX runs for free behind HMX.
   - **$R_{\text{HMX/HVX}} < 0.85$ (HVX-dominated)**: HMX stalls waiting for HVX ring slots (`In<ActSlot>` / `Out<SumSlot>`). Attack `HVX_PKT` count: replace per-channel FP16 activations with `vlut32` `g32_u7` (halving `VPERM` ops vs. `g32_u8`), replace widening residual adds with matched-scale 4-op `FastAdd`, eliminate HVX spills, or offload HVX convolutions onto HMX.
   - **$0.85 \le R_{\text{HMX/HVX}} \le 1.2$ (Balanced co-issue)**: Both engines sit near the critical path. Do *not* inject extra HVX work into a `VPERM`-saturated stage; relocate auxiliary HVX transforms into an adjacent HMX-dominated stage whose vector epilogue has spare pipe capacity.

### 2.3 HMX Tile-Occupancy Crossover Law ($\rho_{\min}$)

HMX INT8 peak throughput (`16,384 MACs/pcycle`) exceeds 4-thread HVX `vrmpy` sustained throughput (`~750 MACs/pcycle`) by **$\approx 21.8\times$**. Suppose a non-standard spatial or channel-sparse operator can be embedded into `32 × 32` HMX weight tiles with fraction $\rho \in (0, 1]$ of non-zero weight entries, incurring HVX pack/unpack overhead $c_{\text{pack}}$ cycles per tile. Mapping the operator onto HMX beats a direct 4-thread HVX implementation whenever its useful HMX rate exceeds the **operator class's actual sustained HVX throughput** $R_{\text{HVX,op}}$ (not merely theoretical `vrmpy` peak) and its packing overhead stays below the HVX alternative:

$$\frac{\text{MACs}_{\text{useful}}}{T_{\text{HMX}}(\rho)} > R_{\text{HVX,op}} \quad \Longleftrightarrow \quad \rho \;>\; \rho_{\min} = \frac{R_{\text{HVX,op}}}{R_{\text{HMX}}}$$

Against `vrmpy`-amenable dense reductions ($R_{\text{HVX,op}} \approx 750\text{ MACs/cyc}$), $\rho_{\min} \approx \mathbf{4.6\%\text{–}6.2\%}$. Against layout-constrained spatial operators (such as blocked-planar depthwise convolutions dominated by shifts, widening multiplies, requantization, and LUT epilogues, where $R_{\text{HVX,op}}$ is often an order of magnitude below `vrmpy` peak), $\rho_{\min}$ drops to **$\sim 1\%\text{–}2\%$**—provided the HMX embedding avoids heavy `im2col` expansion overhead (and even lower when HVX is already the graph bottleneck and HMX would otherwise sit idle). Table 2.2 illustrates how this crossover law predicts the winning engine across CNN operators:

| Operator Pattern | HMX Embedding Strategy | Tile Occupancy $\rho$ | Effective HMX Rate | Winning Engine & Measured Outcome |
|---|---|---|---|---|
| Grouped Conv (`C/G >= 32`) | Dense per-group `32×32` weight blocks (`StreamedGroupedHmx2dPipe`) | **`100%`** (`32/32`) | `~12,500–14,500` MACs/cyc | **HMX** (`>15×` faster than HVX) |
| RGB `7×7` Stride-2 Stem | Pack `3 ch × 7 dx = 21` taps per row into one 32-lane K-tile (`7` K-tiles total) | **`65.6%`** (`21/32`) | `~8,000–9,500` MACs/cyc | **HMX** (`StreamedRowStem7x7S2FromStreamPipe`, `~18 µs` for `256×256×3 -> 128×128×64`) |
| `ConvTranspose` `4×4` s2 (`Ci -> Co`) | Algebraic fold into dense `3×3` s1 (`Ci -> 4·Co`) + `DepthToSpace2x` | **`100%`** (`4/4` active taps per phase) | `~12,500–14,500` MACs/cyc | **HMX** (`Conv3x3Single` + 1-pass HVX `DepthToSpace2x`) |
| `7×7` Depthwise @ `32×32` | Per-channel `[32 y, 32 x_in] × [32 x_in, 32 x_out]` Toeplitz `:single` (`7` row taps) | **`21.9%`** (`7/32`) | `~1,790` MACs/cyc | **HMX** (`StreamedDw7x7ToeplitzPreExpPipe`: `11.0 µs` vs. `44.8 µs` HVX = **`4.1×` speedup**) |
| `5×5` Depthwise (`32×32`, `384 ch`) | Block-diagonal `G = C/32` (`25` K-tiles) vs. HVX `Dw5x5Stage` | `3.1%` (`1/32`) | `~400–512` MACs/cyc | **Context-dependent**: HVX `Dw5x5Stage` avoids `25×` `im2col` amplification on large $H \times W$; HMX `StreamedGroupedHmx2dPipe` wins when `im2col` fits cheaply or HVX is `VPERM`-saturated |
| `3×3` Depthwise (`C % 32 == 0`) | Block-diagonal `G = C/32` with direct shifted-plane `:single` reads (`StreamedGrouped3x3SinglePipe`) vs. HVX `Dw3x3Stage` | `3.1%` (`1/32`) | `~400–512` MACs/cyc | **HMX** when direct shifted-plane reads avoid `9×` `im2col` expansion (`3–4×` faster than 4-thread HVX); **HVX** when channels cannot fill 32-ch blocks or weight expansion is disallowed |

---

## 3. Analytical Lower-Bound ($T_{\text{floor}}$) and Production-Target ($T_{\text{target}}$) Estimation

### 3.1 Operator-Level Cycle Equations

Given spatial dimensions $(H_{\text{out}}, W_{\text{out}})$, batch size $B$, input channels $C_{\text{in}}$, output channels $C_{\text{out}}$, kernel $K_h \times K_w$, and groups $G$:

1. **Blocked-planar spatial tile count & padded channel blocks** ([`tile/cnn_int8.h`](../benzene/dsp/tile/cnn_int8.h)):
   $$R_q = \left\lceil \frac{W_{\text{out}}}{4} \right\rceil, \qquad T_{\text{spatial}} = B \cdot \left\lceil \frac{H_{\text{out}} \cdot R_q}{16} \right\rceil, \qquad C_{b,\text{out}} = \left\lceil \frac{C_{\text{out}}}{32} \right\rceil, \qquad K_t = \left\lceil \frac{(C_{\text{in}} / G) \cdot K_h K_w}{32} \right\rceil$$

2. **HMX cycle lower bound ($C_{\text{HMX}}$)**:
   - **Static INT8 saturated-output Conv / GEMM (`64×32 × 32×32` `:deep` or strided `:single` tiles)**:
     $$N_{\text{deep}} = T_{\text{spatial}} \cdot C_{b,\text{out}} \cdot K_t, \qquad N_{\text{out}} = T_{\text{spatial}} \cdot C_{b,\text{out}}$$
     $$C_{\text{HMX,INT8}} = 4 \, N_{\text{deep}} + 6 \, N_{\text{out}} \quad [\text{pcycles}]$$
     *(Architectural floor; dual-acc `mxswapacc` production loops sustain `~4.3–4.6` pcycles/mul when HVX workers are idle and `~5.0–5.2` pcycles/mul under concurrent 4-worker HVX SMT load, plus `~6–10` pcycles/output-tile.)*
   - **Toeplitz `7×7` Depthwise @ `32×32` (`:single` croutons, `2` croutons $\times$ `7` taps per channel)**:
     $$N_{\text{single}} = 14 \, B \, C_{\text{out}}, \qquad N_{\text{out}} = B \, C_{\text{out}}, \qquad C_{\text{HMX,DW7}} = 4 \, N_{\text{single}} + 6 \, N_{\text{out}} = 62 \, B \, C_{\text{out}} \quad [\text{pcycles}]$$
   - **Dynamic W8A8 Conv / GEMM (`int32` 4-slice readout)**:
     $$C_{\text{HMX,W8A8}} = 4 \, N_{\text{deep}} + 28 \, N_{\text{out}} \quad [\text{pcycles}]$$
     *(Architectural floor; single-accumulator loops without `mxswapacc` sustain lower effective throughput than dual-accumulator schedules.)*
   - **FP16 Conv / GEMM / FlashAttention ($Q K^T$ or $P V$)**:
     With $T_{32} = \lceil M / 32 \rceil$, $N_{b} = \lceil N / 32 \rceil$, $K_{b} = \lceil K / 32 \rceil$:
     $$C_{\text{HMX,FP16}} = 16 \, (T_{32} \cdot N_{b} \cdot K_{b}) + 8 \, (T_{32} \cdot N_{b}) \quad [\text{pcycles}]$$

3. **Compact DDR weight & descriptor bytes ($B_{\text{weights}}$)**:
   - Packed INT8 column stride: $\text{ColBytes}(K_t) = \text{round\_up}(1024 \, K_t,\; 2048)$, plus $256\text{ B}$ `mxmem2` descriptor per output column block (and optional $128\text{–}640\text{ B}$ LUT/add parameter block):
     $$B_{\text{weights,INT8}} = C_{b,\text{out}} \cdot \bigl(\text{ColBytes}(K_t) + 256 + B_{\text{aux,cb}}\bigr)$$
   - `4`-bit / `8`-bit LLM Decode GEMV (`M = 1`, pure DDR-bandwidth bound):
     $$T_{\text{floor,GEMV}} = \frac{B_{\text{weights}} + B_{\text{scales}}}{BW_{\text{DDR,seq}}}, \qquad BW_{\text{DDR,seq}} \approx 45\text{–}47\text{ GB/s}$$

### 3.2 Calibrated HVX Per-Vector Cost Reference

For a tensor occupying $V = 16 \cdot T_{\text{spatial}} \cdot C_{b,\text{out}}$ vectors of `128 B` in VTCM, compute $C_{\text{HVX}} = \sum_{\text{op}} c_{\text{op}} \cdot V_{\text{op}}$ using the calibrated 4-worker rates in Table 3.1 (valid when compiled into zero-spill hardware `loop0` bodies):

| HVX Stage / Epilogue Primitive | Backing Implementation | Vectors Counted ($V_{\text{op}}$) | Calibrated Cost $c_{\text{op}}$ (pcycles / `128 B` vec, 4 workers combined) |
|---|---|---|---|
| `ReLU` / clip in HMX `sat.ub` | `cnn_output_blocks` (`z_out`, clip) | $V_{\text{out}}$ | **`0.0`** (folded into HMX `:after:sat.ub`) |
| `AvgPool2x2` / `Upsample2x` / `DepthToSpace2x` / `SpaceToDepth2x` | [`pool.h`](../benzene/dsp/primitives/planar_int8/pool.h), [`resize.h`](../benzene/dsp/primitives/planar_int8/resize.h) | $V_{\text{out}}$ | **`2.5 – 3.5`** |
| Matched-scale 1-ZP residual add (`FastAdd`) | `StreamedConv1x1FastAddHvx` (`kTwoZp=false`, 4 `VALU` ops) | $V_{\text{out}}$ | **`3.0 – 3.5`** |
| `3×3` / `5×5` spatial tap packing (`im2col` in VTCM) | `Pack3x3Stage` / `PackGrouped2dStage` (skipped when `Conv3x3Single` reads planes directly!) | $V_{\text{packed}}$ | **`3.2 – 4.0`** |
| 2-row fused `MaxPool3x3` stride-2 / `Bilinear2x` | `MaxPool3x3S2Stage` (0 spills) / `Bilinear2xStage` | $V_{\text{out}}$ | **`4.0 – 5.0`** |
| Matched-scale 2-ZP residual add (`FastAdd` ReLU) | `StreamedConv1x1FastAddHvx` (`kTwoZp=true`, 7 `VALU` ops) | $V_{\text{out}}$ | **`4.2 – 4.8`** |
| `vlut32` 128-entry unary LUT (`g32_u7` / `g16_u7`) | `apply_lut_g32_u7_cb` / `apply_lut_g16_u7_cb` (4 `VPERM` ops, `loop0`) | $V_{\text{out}}$ | **`5.0 – 5.5`** |
| General integer residual add (`5` / `7` widening ops) | `Conv1x1AddHvxBase` / `ResAddStage` | $V_{\text{out}}$ | **`5.5 – 6.5`** |
| Quantized FP16 multiply / SE channel gating | `MulPipe` / `MulChannelPipe` | $V_{\text{out}}$ | **`6.0 – 7.0`** |
| `vlut32` 256-entry unary LUT (`g32_u8`) | `apply_lut_g32_u8_cb` (8 `VPERM` ops, `loop0`) | $V_{\text{out}}$ | **`9.0 – 10.0`** |
| Per-channel FP16 + `vlut32` SiLU (`ActMode::kSiluPc`) | `apply_silu_pc_lut_cb` | $V_{\text{out}}$ | **`12.0 – 14.5`** |
| FP16 LayerNorm / RMSNorm + HMX tile pack | `layer_norm_quad` / `tile_rows_f32` ([`tile/layer_norm.h`](../benzene/dsp/tile/layer_norm.h), [`tile/rows.h`](../benzene/dsp/tile/rows.h)) | $V_{\text{out}}$ | **`7.0 – 10.0`** |
| FlashAttention online `exp2` + row-sum rescale | `softmax_exp2` + `softmax_finish` ([`tile/attention.h`](../benzene/dsp/tile/attention.h)) | $V_{\text{scores}}$ | **`5.5 – 7.5`** |
| LayerNorm / RMSNorm + dynamic W8A8 quad quantize | `normalize_and_quantize_quad` ([`tile/int8.h`](../benzene/dsp/tile/int8.h)) | $V_{\text{quant}}$ | **`10.0 – 14.0`** |
| W8A8 `int32` byte-slice dequantize + bias/SmoothQuant | `convolution_w8a8::Write` / `gemm_w8a8::Write` | $V_{\text{out}}$ | **`11.0 – 16.0`** |

**Extensible cost-model calibration**: Treat Table 3.1 as a living empirical model rather than a closed catalog. Whenever a workload introduces an uncalibrated HVX operator class (such as irregular interpolation, custom gating, or novel reductions), run a minimal isolated benchmark on device, derive its sustained per-vector cost $c_{\text{op}}$ and limiting engine, and update the analytical budget before triaging the full graph.

### 3.3 Graph-Level Composition: $T_{\text{floor}}$ vs. $T_{\text{target}}$

For a multi-layer `schedule::Graph` whose intermediate feature maps fit inside the 8 MiB VTCM budget:

1. **Separate unoverlapped boundary DMA from interior streamed DMA**:
   - $B_{\text{DMA,boundary}}$: Cold-start input bytes + first-layer weight bytes that must arrive before HMX starts (e.g., initial input load + layer-0 weight slice), plus final output store bytes *unless* overlapped via input row-strip streaming (`StreamedRowStem7x7S2FromStreamPipe`) or chunked epilogue DMA (`StreamedConv1x1FastAddStorePipe` / `StreamedConv1x1AddStorePipe`).
   - $B_{\text{DMA,interior}} = B_{\text{DDR,total}} - B_{\text{DMA,boundary}}$: All remaining weight streams prefetched asynchronously via `Start<WStream>` while prior layers execute.
   - Convert to microseconds using $BW_{\text{UDMA}} = 36\text{–}40\text{ GB/s}$ (`16–512 KiB` CNN streams) or $45\text{ GB/s}$ (`>= 1 MiB` GEMM streams):
     $$T_{\text{DMA,boundary}} = \frac{B_{\text{DMA,boundary}}}{BW_{\text{UDMA}}}, \qquad T_{\text{DMA,interior}} = \frac{B_{\text{DMA,interior}}}{BW_{\text{UDMA}}}$$

2. **Compute the Hardware Roofline Floor ($T_{\text{floor}}$)**:
   Evaluate both the **global-overlap bound** (summing $T_{\text{HMX}} = \sum_i C_{\text{HMX},i} / 1497.6$ and $T_{\text{HVX}} = \sum_i C_{\text{HVX},i} / 1497.6$ across all stages) and the **stage-serialized bound** across `Bound<Pipeline>` synchronization barriers:
   $$T_{\text{floor,global}} \;=\; T_{\text{DMA,boundary}} \;+\; \max\!\left(\,T_{\text{HMX}},\;\; T_{\text{HVX}},\;\; T_{\text{DMA,interior}}\,\right) \quad [\text{µs}]$$
   $$T_{\text{floor,stage}} \;=\; T_{\text{DMA,boundary}} \;+\; \sum_{s} \max\!\left(\,T_{\text{HMX},s},\;\; T_{\text{HVX},s},\;\; T_{\text{DMA},s}\,\right) \quad [\text{µs}]$$
   - $T_{\text{floor,stage}}$ is the realistic lower bound for an unfused sequence of synchronized pipelines (especially when driverless pure-HVX stages sit between HMX stages), while $T_{\text{floor,stage}} - T_{\text{floor,global}}$ quantifies how much latency cross-stage HVX$\parallel$HMX fusion can recover.
   - **Model sanity invariant**: If any isolated stage beats its predicted $T_{\text{floor}}$ on hardware, treat that as a calibration fault in the analytical ceiling or operation count—recalibrate against hardware PMU before trusting downstream triage.

3. **Compute the Practical Production Target ($T_{\text{target}}$)**:
   Each synchronized `Bound<Pipeline>` boundary incurs a pipeline fill/drain and thread-claim tail of $\tau_{\text{sync}} \approx 0.55\text{–}0.75\text{ µs}$ (`~800–1,100 pcycles` when dispatch helpers inline cleanly); for HMX-bound INT8 stages running concurrently with 4 active HVX workers, use the SMT-sustained HMX rate (`~5.0` pcycles/mul) in $T_{\text{target}}$:
   $$T_{\text{target}} \;=\; T_{\text{floor,sustained}} \;+\; 0.60\text{ µs} \times N_{\text{sync}}$$
   - **Interpretation**:
     - $T_{\text{measured}} > 1.25 \, T_{\text{target}}$: Major structural bottleneck present (wrong engine assignment, missing fusion, register spills, unoverlapped weight DMA, or cold out-of-line helpers).
     - $T_{\text{floor}} < T_{\text{measured}} \le T_{\text{target}}$: **Production-optimal regime** (`85%–98%` of the sustained hardware floor).

### 3.4 Empirical Validation Across CNN, ViT, and LLM Workloads

Table 3.2 compares the closed-form equations in Sections 3.1–3.3 directly against measured steady-state cDSP latencies on VENTUNO Q across representative HMX-bound CNN, HVX-bound ViT, and DDR-BW-bound LLM workloads.

| Workload & Dominant Regime | $T_{\text{HMX}}$ (Peak Floor) | $T_{\text{HVX}}$ | $T_{\text{DMA}}$ | $T_{\text{floor}}$ (Hardware Floor) | $T_{\text{target}}$ (Sustained Target) | Measured `benzene` Latency | Efficiency vs. $T_{\text{floor}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense INT8 `1×1` Conv** (`256 -> 1024`, `150` VTCM tiles, `5` strips, pure HMX) — *HMX-bound* | `121.8 µs` | `~0 µs` | `0 µs` | `121.8 µs` | `144.0 µs` | **`138.8 µs`** (`36.3` TOPS) | **`87.8%`** |
| **Dense INT8 `3×3` Conv + `g32_u7` SiLU** (`256 -> 256` @ `160²`, `5` strips, `Single3x3`) — *HMX-bound (SMT∥HVX)* | `628.2 µs` | `~400 µs` | `0 µs` | `628.2 µs` | `789.3 µs` | **`805.8 µs`** (`37.5` TOPS) | **`78.0%`** (`98%` SMT ceiling) |
| **VGGT-1B ViT Global `qkv` Dispatch** (`8448` tok, `1024 -> 3072` W8A8 + LayerNorm + QK-Norm + 2D RoPE) — *HVX-epilogue-bound* | `1.32 ms` | `7.08 ms` | `2.00 ms` | `7.15 ms` | `7.75 ms` | **`7.65 ms`** (`11.45M` cyc) | **`93.5%`** |
| **Cosmos3-Edge 28-Layer LLM Decode (8-bit)** (`M=1`, `~2.20 GB` DDR weights) — *DDR-BW-bound* | — | `~18 ms` | `46.8 ms` | `46.8 ms` | `49.5 ms` | **`47.8 ms/tok`** | **`97.9%`** |
| **Cosmos3-Edge 28-Layer LLM Decode (4-bit)** (`M=1`, `~1.18 GB` DDR weights+scales) — *DDR-BW-bound* | — | `~14 ms` | `25.1 ms` | `25.1 ms` | `27.5 ms` | **`25.8 ms/tok`** | **`97.3%`** |

---

## 4. Altitude 1: End-to-End Graph Optimization Workflow

### 4.1 Phase 1 — Preflight, Precision–Schedule Co-Design, and Functional Baseline

Never begin optimizing before locking down an automated, deterministic numerical reference and co-designing the quantization contract with the target hardware primitives:

1. **Treat quantization as a co-design variable, not a frozen precondition**:
   - **Disjoint calibration & task-metric evaluation**: Strictly separate calibration inputs from evaluation inputs, and validate quantization recipes against **end-to-end task metrics** (not intermediate tensor cosine similarity alone, which can mask localized sensitivity in geometric or regression heads).
   - **Offline structural equivalence transforms**: Apply zero-runtime-cost weight/channel equivalence transforms whenever a faster hardware epilogue requires coarser scale sharing—for example, permuting channels across adjacent affine layers to equalize dynamic range within LUT/scale groups, or absorbing affine input-normalization remainders into the leading layer's bias.
   - **Sensitivity-driven mixed precision**: Place operators along the accuracy–latency Pareto frontier—applying coarse group/LUT quantization to high-compute interior stages while preserving finer granularity or higher precision on low-compute, high-sensitivity boundary and output projections.
   - **Export-time arithmetic headroom invariants**: Enforce hardware dynamic-range constraints during offline packing (guarding scale ratios against intermediate FP16/fixed-point overflow, handling zero-weight/dead channels safely, and bounding integer accumulator bit-widths).
2. **Compose a clean baseline `schedule::Graph` from existing `kernels/*` pipelines**:
   - Wire operators using reusable kernel schedules (`kernels/*`) inside an anonymous `namespace { ... }` ([dsp-template-library.md §6.4](dsp-template-library.md#64-assembling-model-graphs-persistent-state-and-fastrpc-wrappers-models-rpc)), keeping graph translation units modular (one `schedule::Graph` per `.cpp`).
   - Validate functional equivalence on-board via `python -m benzene.models.<model>.checks.end_to_end --compare`.

### 4.2 Phase 2 — Analytical Budget, System-Boundary Attribution, and Warm Graph Profiling

1. **Build an analytical budget for the graph**:
   - Compute $(T_{\text{HMX},i}, T_{\text{HVX},i}, T_{\text{DMA},i}, T_{\text{floor},i}, T_{\text{target},i})$ for every stage $i$ and $(T_{\text{floor}}, T_{\text{target}})$ for the whole graph using Section 3.
2. **Separate host-boundary latency from on-DSP compute**:
   - Measure **both** host-side FastRPC wall time and on-DSP QTimer/`pcycles` time. A significant gap ($T_{\text{wall}} - T_{\text{dsp}}$) points to host marshaling, buffer copies, or cache maintenance overhead rather than DSP kernel inefficiency and should be resolved at the host/RPC boundary first.
3. **Capture warm per-node hardware timings and PMU counters**:
   ```bash
   BENZENE_MEASUREMENT=ON benzene/build.sh
   # Push build, then on VENTUNO Q (or via board.run_benzene):
   ./benzene --names <model> ...
   ./benzene --measure selections.txt <model> ... --repeat 20
   ```
   - Discard cold warmup calls (which include thread-pool creation, initial `GrowingArray` reverse-RPC `MMAP` halts, and clock stabilization; [dsp-performance-notes.md §6.1–6.2](dsp-performance-notes.md#61-dsp-heap-expansion-iova-constraints-and-workspace-packing)) when profiling steady-state compute, and audit call 0 separately by comparing `pcycles / 1497.6` against wall time to verify `GraphMemory` arena packing incurs minimal `MMAP` chunks.

### 4.3 Phase 3 — Amdahl Triage by Recoverable Slack

Rank stages by **recoverable latency slack**, never by percentage of runtime alone:

$$\Delta T_i = \max\!\left(0,\;\; T_{\text{measured},i} - T_{\text{floor},i}\right), \qquad \text{Share}_{\text{recoverable},i} = \frac{\Delta T_i}{\sum_j \Delta T_j}$$

A stage already operating near its hardware floor offers minimal upside regardless of its share of total runtime, whereas a stage with a wide gap between $T_{\text{measured},i}$ and $T_{\text{floor},i}$ (e.g., an HVX-executed operator eligible for HMX mapping or algebraic folding) yields high end-to-end return. Always attack the largest $\Delta T_i$ first.

### 4.4 Phase 4 — Cheapest-First Graph, Algebraic, Memory, and System Levers

Before writing custom C++ primitives or low-level vector code, exhaust four high-leverage graph- and system-level transformation classes in order:

1. **Algebraic, Fusion, and Quantization-Contract Simplification**:
   - **Fold monotone clipping/ReLU into HMX `sat.ub` descriptors** (`0` HVX cycles).
   - **Share quantization `(scale, zero_point)` across residual chains**: Replaces general widening integer requantization (`5.5–6.5 cyc/vec`) with matched-scale saturating byte adds (`3.0–3.5 cyc/vec`), accelerating epilogues while reducing skip-branch requantization error.
   - **Use compact `vlut32` `u7` tables for smooth elementwise nonlinearities**: Halves `VPERM` lookup ops relative to `u8` tables (combining with offline channel permutation when channel dynamic ranges diverge).
   - **Horizontal input-sharing fusion**: Concatenate independent projections sharing an identical input tensor and precondition (normalization or dynamic quantization) into a single wider matrix multiply so input quantization, UDMA launch, and barrier synchronization are paid once instead of $K$ times.
   - **Eliminate structural copies and redundant expansion buffers**: Rewrite structured transposed convolutions into dense convolution + spatial rearrange; eliminate `Concat` copies by writing parallel branches directly into disjoint channel offsets via `DeclareTensors` + `Updates<T>` ([dsp-template-library.md §6.3](dsp-template-library.md#63-graph-operator-adapters-and-partial-write-edges-operators)); and prefer direct blocked-planar HMX reads over explicit `im2col` buffers on stride-1 spatial convolutions.

2. **VTCM Residency, Per-Stage Chunking, and Graph Partitioning**:
   - **Prioritize irregular-access residency and anchor long-lived tensors**: Keep active feature maps in VTCM (`Memory::kVtcm` or `kAnchor = true`), giving highest VTCM priority to compressed feature tables consumed by data-dependent or indirect access patterns (gather, interpolation, sparse attention) over strictly sequential streaming tensors. Because the static arena stacks each stage's transient scratch above the highest live buffer offset rather than inside dead interior holes, anchor tensors that outlive larger predecessors (`kAnchor = true`) while leaving short-lived streams unanchored to minimize peak VTCM extent.
   - **Decouple batch chunk size by stage working set**: Because spatial activation volume shrinks monotonically while weight-to-activation ratio rises with depth, partition multi-item batches into per-stage maximal balanced chunks inside `schedule::Repeat` so working sets stay within 8 MiB VTCM while amortizing weight DMA across the largest feasible chunk at every depth.
   - **Respect static planner limits and tighten DDR arena liveness**: Partition graphs cleanly when placed tensor counts approach `arena::kMaximumTensors` (`64`), reserving `Given` tensors strictly for cross-graph boundaries, and anchor `DeclareTensors` scopes immediately before the first writer to maximize `GraphMemory` DDR arena reuse.
   - **Enforce hardware alignment**: Preserve `2048 B` (`kTileBytes`) alignment on HMX buffers and `128 B` (never `4096 B` page) alignment on DDR tensors ([dsp-performance-notes.md §3.3.1](dsp-performance-notes.md#331-weight-dma-slowdown-under-4096-b-ddr-page-alignment)).

3. **System-Boundary I/O, Coherency Contracts, and Progressive Weight Streaming**:
   - **Eliminate host–DSP copy overhead**: Allocate large FastRPC input/output tensors in shared zero-copy RPC memory (with heap fallback) whenever host wall time exceeds on-DSP QTimer time.
   - **Enforce explicit engine-pair coherency contracts**: Classify every DDR buffer by producer and consumer engine (Host CPU, DSP CPU/HVX, UDMA). Invalidate host-written inputs before DSP CPU/HVX reads; for mutable activation and intermediate DDR transfers, default reused internal `kDdr` arenas to L2-coherent UDMA (`kDestination` on DDR $\rightarrow$ VTCM loads, `kSource` on VTCM $\rightarrow$ DDR stores), reserving L2-bypass UDMA (`kBoth`) for read-only `.hexmodel` weight streams and explicitly cache-maintained persistent buffers where preventing L2 eviction matters on small batches.
   - **Fine-grained progressive weight streaming (`Start<WStream>`)**: Never bundle large multi-layer weight blobs into the initial stream alongside cold-start input DMA; split the first layer's weights from subsequent layers, launch `Start<WStream>` `1–2` stages ahead of consumption, and overlap boundary I/O via row-strip streaming or fused epilogue DMA stores.

4. **Cross-Operator Engine Overlap (`HVX || HMX || UDMA`)**:
   - Whenever a pure-HVX stage (e.g., pooling, spatial packing, or auxiliary weight expansion) sits adjacent to an HMX-dominated projection with light vector epilogues, co-schedule them inside a two-engine `schedule::Pipeline` (`OnWorkers` concurrent with `OnDriver`) so the shorter engine executes behind the longer engine at zero marginal latency.

### 4.5 Phase 5 — Coupled Whole-Graph Integration and Regression Verification

Because Hexagon v75's 1 MiB L2 cache is write-back, UDMA prefetching crosses stage boundaries, and `"benzene_driver"` spins for `4000` iterations (`~100k pcycles`) before sleeping ([dsp-performance-notes.md §3.1.4, §3.3.2, §4.4](dsp-performance-notes.md#314-cross-stage-attribution-of-dirty-line-writebacks)), a valid optimization on stage $k$ frequently shifts `AXI_WRITE_REQUEST`, `UDMA_ACTIVE_CYCLES`, or `CYCLES_5`/`CYCLES_6` into stage $k \pm 1$. Always judge graph edits by **coupled multi-stage totals, end-to-end `Graph::run` QTimer latency, and host FastRPC wall time**, followed by full numerical, batch-invariance, and task-metric verification on device.

---

## 5. Altitude 2: Single-Kernel Closed-Loop Optimization Workflow

### 5.1 Iterative Loop Structure (`Specify` $\rightarrow$ `Synthesize` $\rightarrow$ `Gate` $\rightarrow$ `Diagnose`)

When Altitude 1 triage identifies a leaf `Primitive`, `Pipeline`, or `Dataflow` whose measured time $T_{\text{meas},i}$ still exceeds $T_{\text{target},i}$, run a disciplined hypothesis-driven loop:

1. **Specify**: Record the exact shape, port contract (`Placed` / `Layout`), baseline cycles, and analytical floor $(C_{\text{HMX}}, C_{\text{HVX}}, C_{\text{DMA}})$.
2. **Diagnose current limiter**: Inspect normalized disassembly + 8-counter PMU profile to state **one specific, falsifiable causal hypothesis** tying an observed hardware symptom (e.g., `r29` vector spills, `VPERM` saturation, or cold-start UDMA wait) to a single structural mechanism and expected cycle reduction.
3. **Synthesize**: Implement the minimal C++23 change in `vector/`, `tile/`, or `primitives/` (and Python packer if weight layout changes).
4. **Execute Cascaded Gates 1 $\rightarrow$ 2 $\rightarrow$ 3** (Sections 5.2–5.4).
5. **Decide & Record**:
   - Keep the change **only** if Gate 1 and Gate 2 pass and Gate 3 shows a statistically clean latency reduction beyond the noise floor.
   - If a hypothesis fails, **revert cleanly** (never leave dead experimental code or unused template paths in headers, as `.text` / `.rodata` / `.dynsym` growth evicts hot L2 instructions and shifts 32 B fetch alignment across unrelated models; [dsp-performance-notes.md §5.1–5.2](dsp-performance-notes.md#51-instruction-fetch-stalls-from-code-placement)) and record the falsified hypothesis so it is not retried.

### 5.2 Gate 1 — Compile, Static Disassembly, and Layer-Boundary Audit

Build the LTO shared library (`libbenzene_skel.so`)—never judge inner loops from non-LTO object files, as LTO changes register allocation and loop unrolling—and audit disassembly before touching the board:

```bash
hexagon-llvm-objdump -d --demangle build/benzene/pkg/lib/libbenzene_skel.so > /tmp/skel.s
hexagon-readelf --dyn-syms -W build/benzene/pkg/lib/libbenzene_skel.so | c++filt
```

Every hot kernel and modified module must pass six static checks:

1. **Zero HVX stack spills**: Search the function body for `vmem(r29+#...)` and corroborate with dynamic `HVXLD_L2` (`0x118`) counts in Gate 3 to weigh spills by loop trip count. Because worker stacks live in DDR and HVX has no callee-saved vector registers, every spilled vector per loop iteration—including compiler-hoisted loop-invariant constants or live caller vectors across a `[[gnu::noinline]]` call—adds DDR-backed `HVXST_L2` / `HVXLD_L2` traffic. Fix spills by hoisting struct bounds/strides into local scalars, adding `__restrict`, reducing register-live unroll factors, avoiding live vector state across non-inlined call boundaries, or isolating the hot loop body in a self-contained `[[gnu::noinline]]` helper so `worker_main` scaffolding registers do not collide with the 32 architectural HVX registers.
2. **Hardware `loop0` / `loop1` generation**: Confirm counted inner loops emit `loop0(label, rN)` and `:endloop0` rather than scalar compare-and-branch packets (`if (p0) jump:nt`). Write counted trip loops explicitly (`const int pairs = n >> 1; for (int i = 0; i < pairs; i++)`) rather than pointer/index inequality loops (`for (; v + 1 < v1; v += 2)`), which frequently block LLVM from proving trip count and emit mispredicted branches on every iteration.
3. **Zero unintended software divisions**: Confirm no calls to `__hexagon_divsi3`, `__hexagon_udivsi3`, or `__hexagon_modsi3` appear in worker/driver stages. Replace constant divisors with `scalar::fast_div<kDiv>(x)` ([`scalar/round.h`](../benzene/dsp/scalar/round.h)) and guard single-chunk fast paths (`if (a.tiles <= kTileChunk)`) so unit-to-tile index decomposition uses shifts or constants.
4. **Inlined dispatch `of()` builders and zero PLT `memcpy`/`memset`**: Confirm `ValueProvider::of` helpers do not appear as out-of-line functions (keep LLVM inline cost `< 87` by computing derived strides inside the primitive; [dsp-performance-notes.md §5.3.1](dsp-performance-notes.md#531-callsite-inlining-thresholds-on-dispatch-helpers)) and no `memcpy@plt` / `memset@plt` calls appear on inter-dispatch paths.
5. **Hidden symbol visibility**: `hexagon-readelf --dyn-syms` must list **only** `extern "C"` FastRPC QAIC entrypoints—zero leaked C++ `Pipeline` or helper symbols.
6. **Architectural layer-boundary compliance**: Confirm programmatically that lower reusable layers (`schedule/`, `primitives/`, `kernels/`, `operators/`) do not depend on model-specific protocol headers, that operator and model layers (`primitives/`, `kernels/`, `operators/`, and new or modified `models/` TUs, outside `schedule/` SMT `pause` backoff) route vector/matrix ops and allocations through `vector/`, `tile/`, and `runtime/` rather than raw `Q6_*` intrinsics, inline assembly, or manual `memalign`/`malloc` calls, that graph translation units preserve single-graph modularity (one `schedule::Graph` per `.cpp`), and that Python packages maintain strictly acyclic dependencies (no `kernels -> models` reverse imports, no cross-imports between concrete sibling models except one-way imports from shared base packages under `models/`, and no cross-package private `_` imports).

### 5.3 Gate 2 — Cascaded Numerical Correctness and Invariance Verification

Run correctness checks from fastest/cheapest to full on-board validation; abort immediately on any mismatch:

1. **Host Python Packer & Headroom Unit Tests (< 1 s)**:
   - Every new or modified binary packer in `benzene/python/benzene/kernels/` must have a unit test in [`benzene/python/tests/`](../benzene/python/tests) verifying exact byte sizes, alignment padding, arithmetic headroom/overflow invariants, and numerical equivalence against reference operators (including explicit checks on spatial boundaries and corners to catch zero-point padding bugs).
2. **On-Device Numerical & Task-Metric Verification (VENTUNO Q)**:
   - Execute on physical cDSP hardware (`--compare`) and verify tensor error (`Cos`, max absolute error) and end-to-end task metrics against reference FP32 and `Q-sim` oracles. Pay special attention to `2048 B` HMX buffer alignment (`mxmem` silently masks low address bits if misaligned, causing silent numerical corruption without crashing).
3. **Batch & Structural Invariance Parity**:
   - Whenever an operator or model supports multi-item batching ($B > 1$), verify bit-exact (or tolerance-bounded) equivalence against single-item execution ($B = 1$) across all supported batch sizes—a deterministic catch-all oracle for cross-sample padding, chunk-splitting, tile-boundary, and thread-partitioning bugs.

### 5.4 Gate 3 — Controlled Hardware Timing and PMU Attribution

Once Gate 1 and Gate 2 pass, measure true causal speedup following the attribution protocol in [dsp-performance-notes.md §2.4](dsp-performance-notes.md#24-causal-attribution-protocol-and-noise-floor):

1. **Suppress 32-byte fetch-alignment noise**: Compile A/B stage comparisons with `-falign-functions=64` (`0.2%–2.6%` swings regularly occur from function start address `mod 32` alone even when machine instructions are identical).
2. **Run ABBA interleaved trials and track both clock domains**: Measure `A -> B -> B -> A` (e.g., 3 rounds = 6 warm runs each, `>= 20–50` internal iterations per run after warmup, using sample counts divisible by the batch size so partial tail batches do not skew per-item PMU averages) on an otherwise idle board (no concurrent `scp`/`rsync` transfers, which inflate `SYSTEM_BUSY` `0xef`), reporting both host FastRPC wall time and on-DSP QTimer/`pcycles` so host/RPC regressions are never masked.
3. **Judge vector codegen by `HVX_PKT` (`0x111`), not total VLIW packets (`0x3`)**: Because 4 worker threads share the HVX pipes, an edit that lowers `COMMITTED_PKT_ANY` (`0x3`) while raising `HVX_PKT` (`0x111`) increases `COPROC_BUSY` (`0xed`) and slows execution ([dsp-performance-notes.md §4.3](dsp-performance-notes.md#43-hvx-unit-sharing-and-packet-contention)).
4. **Offline per-unit packet check (optional)**: Strip `-fPIC` on a standalone LTO harness and run `hexagon-sim -mv75 --timing` (where available in the toolchain) at $N$ vs. $0$ units to read exact noise-free per-unit `HVX_PKT` and `HVXLD_L2` deltas.

---

## 6. Bottleneck Diagnosis and Transformation Playbook

### 6.1 Roofline Regime Classification

Combine your analytical bounds $(T_{\text{HMX}}, T_{\text{HVX}}, T_{\text{DMA}})$ with the 8-counter PMU starter set below to classify any stage in one run:

- **Starter 8-Counter PMU Diagnostic Set**:
  `0x3` (`COMMITTED_PKT_ANY`), `0x111` (`HVX_PKT`), `0xed` (`COPROC_BUSY`), `0xe8` (`IU_NO_PKT`), `0xe9` (`DU_CACHE_MISS`), `0x118` (`HVXLD_L2`), `0x11a` (`HVXLD_L2_MISS`), `0x240` (`UDMA_ACTIVE_CYCLES`) *(swap in `0x123`/`0x124` `HVXST_L2*`, `0x262` `UDMA_NONCOHERENT_RD_CYCLES`, `0xb3` `DTLB_MISS`, or `0xbd` `PAGE_CROSS_REPLAY` for targeted follow-up; see [dsp-performance-notes.md Appendix A](dsp-performance-notes.md#appendix-a-reference-of-key-pmu-hardware-events))*.

| Regime | Analytical & PMU Signature | Primary Optimization Target |
|---|---|---|
| **1. HMX Compute-Bound** | $T_{\text{meas}} \approx T_{\text{HMX}} > \max(T_{\text{HVX}}, T_{\text{DMA}})$; dual accumulators active in `loop0` | Reduce `K_tiles` / padding waste; pair output columns with `mxswapacc`; hide adjacent HVX stages concurrently on workers |
| **2. HVX Pipe-Bound (`COPROC_BUSY`)** | $T_{\text{HVX}} > T_{\text{HMX}}$; high `HVX_PKT` (`0x111`) & `COPROC_BUSY` (`0xed`); low L2 miss rate | Cut `HVX_PKT`/vec (`g32_u8 -> g32_u7`, widening add `->` 4-op `FastAdd`, `Conv3x3Single` to skip `im2col`, or offload onto HMX whenever $\rho > R_{\text{HVX,op}} / R_{\text{HMX}}$ without excessive pack expansion) |
| **3. HVX Spill / L2 Traffic-Bound** | `HVXLD_L2` (`0x118`) / `HVXST_L2` (`0x123`) exceeds tensor vectors by $k \times \text{iters}$, or high `HVXLD_L2_MISS` | Eliminate `r29` stack spills; pin high-reuse tensor in VTCM; apply zero-bloat K/V head striping if stride aliases `128 KiB` L2 period |
| **4. UDMA / DDR Bandwidth-Bound** | `UDMA_ACTIVE_CYCLES` (`0x240`) or `AXI_READ_REQUEST` (`0x40`) spans stage; HMX/HVX idle on ring waits | Split layer-0 weights from multi-layer streams; launch `Start<WStream>` earlier; verify `128 B` (not `4096 B`) DDR alignment; use `DmaRing::initialize_single`; quantize weights (`8-bit -> 4-bit` for `M=1` GEMV) |
| **5. Control / Sync / Fetch-Bound** | High `CYCLES_1` (`0x3b`), `IU_NO_PKT` (`0xe8`), or `T_wall >> pcycles / 1497.6` | Inline `of()` builders (`cost < 87`); remove inter-dispatch `memcpy`/`memset`; merge tiny sequential pipelines or use `kDriverless` `WorkerPipeline`; check `GraphMemory` arena reuse |

### 6.2 Transformation Catalog by Limiting Resource

- **Maximizing HMX utilization (`Engine::kHmx`)**:
  - Always accumulate **pairs of output column blocks** (or pairs of spatial tiles when $C_{b,\text{out}} = 1$) across HMX's two hardware accumulators using `mxswapacc` inside a hardware `loop0` so each VTCM activation or weight load is reused twice ([`tile/cnn_int8.h`](../benzene/dsp/tile/cnn_int8.h), [`tile/int8.h`](../benzene/dsp/tile/int8.h) `deep_transfer`).
  - Use `:deep` (`2048 B`, `64 rows` INT8 / `32 rows` FP16) everywhere possible; use `:single` (`1024 B` / strided crouton masks) selectively for 1-tile boundary rows (`Conv3x3Single`) or structured Toeplitz convolutions (`multiply_dw7x7_toeplitz_pair_saturated`) so no `im2col` expansion buffer is needed.
  - Fold FlashAttention pre-scaling ($\log_2(e)/\sqrt{d}$ on $Q K^T$) and post-softmax reciprocal row sums ($1 / \sum_j 2^{s_j}$ on $P V$) directly into HMX FP16 `2048 B` output scale blocks ([`tile/attention.h`](../benzene/dsp/tile/attention.h)) so HMX scales logits and normalizes attention outputs at zero extra HVX pass cost.
  - Wrap multi-graph or multi-dispatch FastRPC calls in `const runtime::HmxHold hmx_hold(session);` so intermediate `lock_hmx()` / `unlock_hmx()` pairs become relaxed-load no-ops.

- **Minimizing HVX `VPERM` / `VALU` / `VMULT` packets (`Engine::kHvx`)**:
  - Unroll Newton-Raphson and polynomial transcendentals across multi-vector batches (`exp2_batch<Count>`, `reciprocal_batch<Count>`, `gelu_erf_batch<Count>`, `precise_reciprocal_square_root_batch<Count>` in [`vector/math.h`](../benzene/dsp/vector/math.h)) to hide VLIW instruction latency, and execute 32×32 word transposes in the 32 architectural HVX registers (`transpose_words_32x32_in_registers`, [`vector/transpose.h`](../benzene/dsp/vector/transpose.h)).
  - Prefer immediate shift intrinsics `slide_down_immediate<0..7>` (`valign`) and `slide_up_immediate<0..7>` (`vlalign`) over general `slide_down`/`slide_up` when byte shifts are `1..7`—they avoid scalar shift-register setup and reduce register pressure in spatial tap packing and pooling.
  - Use 4-way butterfly helpers (`interleave_four` / `deinterleave_four` + `interleave_chunks<4/8/16>` / `deinterleave_chunks<4/8/16>`) to transpose 8-channel blocked-planar quads in registers with zero scratch spills.
  - When a worker stage issues only a single UDMA transfer (e.g., `DmaStoreAddChunkStage`, `ContiguousDmaStage`), call `ring.initialize_single(kBypass)` (`8` volatile word stores) instead of zeroing the entire 64-descriptor `DmaRing` (`528` stores).
  - Keep pure-HVX stages driverless (`WorkerPipeline` / all stages `OnWorkers`) so `Pipeline` takes the single-atomic `fetch_add` fast path without waking `"benzene_driver"`.

- **Maximizing UDMA & Memory Hierarchy Efficiency**:
  - For multi-megabyte ViT and LLM projections, pair double-buffered `SliceStream` (`Streamed<W>`) with VTCM-pinned activation chunks (`HeldIn<ChunkTiles>`, [`kernels/gemm_w8a8.h`](../benzene/dsp/kernels/gemm_w8a8.h)); for multi-rate spatial `Dataflow` graphs whose full-frame working set exceeds `session.vtcm_bytes()`, define an `ElasticSchedule` windowing policy (`kWindowQuantum`, `extent`, `window`; [dsp-template-library.md §5.3](dsp-template-library.md#53-scheduledataflow--multi-rate-spatial-dag-fusion-in-vtcm)) to partition frames automatically into VTCM-fitting windows.
  - Compact `1024 B` INT8 weight tiles densely offline (`pack_compact_int8_weights` in [`planar_int8.py`](../benzene/python/benzene/kernels/planar_int8.py)) when streaming via contiguous `ResidentConvStream`, cutting weight DMA volume nearly in half compared to `2048 B`-strided weight streams.
  - For DDR-resident `im2col` pointwise layers ([`kernels/convolution_int8.h`](../benzene/dsp/kernels/convolution_int8.h)), enable UDMA input staging only when input bytes per work unit reach `kLeastStagedUnitBytes = 40 * 1024` (`~2.0 µs` unit compute break-even; [dsp-performance-notes.md §3.3.3](dsp-performance-notes.md#333-break-even-threshold-for-staged-im2col-in-int8-pointwise-convolutions)).

### 6.3 Proven Anti-Patterns and Dead Ends on Hexagon v75

Avoid repeating optimization attempts that consistently lose on QCS8275 silicon:

1. **Folding residual branches directly into HMX via repeated identity weight tiles**: In static INT8, the residual-to-weight scale ratio $s_{\text{res}} / s_w$ is typically $10^3\text{–}10^4$, requiring `17–80` repeated HMX accumulate passes (`int8` weights max out at `127`)—far slower than a 4-op matched-scale HVX `FastAdd`.
2. **Co-scheduling auxiliary HVX work inside a `VPERM`-saturated stage**: Stages running `vlut32` saturate HVX `VPERM`; piggybacking extra HVX shuffles stalls the LUT epilogue directly. Co-schedule auxiliary HVX transforms inside an adjacent **HMX-dominated** stage with light HVX epilogues instead.
3. **Splitting small VTCM-resident tensors with fine-grained 2D strided DMA**: Sub-tiling a small contiguous activation transfer into multiple 2D strided descriptors adds descriptor/synchronization overhead; split *weight streams* instead while keeping activation DMA contiguous.
4. **4096 B page-aligning or stride-padding DDR tensors**: `4096 B` alignment triggers `+63%` UDMA read contention (`+11%` GEMM latency), and stride padding bloats workspaces across the `~6–8` large-page DTLB threshold (`DTLB_MISS` up `5×`; [dsp-performance-notes.md §3.1.3, §3.3.1, §3.4.1](dsp-performance-notes.md#313-head-major-qkv-set-overflow-and-kv-head-striping)).
5. **Scalar table lookups or metadata loops in VTCM**: Scalar loads/stores to VTCM bypass L1/L2 scalar caches; keep scalar-accessed state and scratch (`Scratch<T>`) in cached DDR, and fold static planning tables via `constexpr` / template immediates.
6. **Leaving unused template pipelines or dead helpers in headers**: Even uncalled code or extra dynamic symbols shift `.text`, `.rodata`, and `.got.plt` page alignments, degrading unrelated models by `0.5%–2.6%`.

---

## 7. Stopping Criteria and Optimization Sign-Off Checklist

### 7.1 Quantitative Convergence Criteria

Terminate the optimization loop on a stage or model graph when **all** correctness gates hold and **any** of the following quantitative stopping conditions is reached:

1. **Roofline Target Achieved**:
   $$T_{\text{measured}} \;\le\; T_{\text{target}} \qquad \text{or} \qquad \eta = \frac{T_{\text{floor}}}{T_{\text{measured}}} \;\ge\; 0.90$$
   (For deeply coupled multi-layer Transformers with dynamic quantization and causal attention, $\eta \ge 0.85$ across the full end-to-end call indicates strong saturation.)
2. **Amdahl Noise-Floor Cutoff**:
   The remaining recoverable slack of every individual stage satisfies $\Delta T_i = T_{\text{measured},i} - T_{\text{floor},i} < 0.005 \cdot T_{\text{e2e}}$ (less than `0.5%` of end-to-end latency, comparable to the `±0.3%` hardware measurement noise floor).
3. **Empirical Plateau Under Controlled ABBA Testing**:
   Workload counters (`HVX_PKT`, HMX tile issues, `AXI_READ_REQUEST`, `UDMA_DESCRIPTOR_DONE`) match their analytical minimums (`0` spills, `loop0` active, `0` software divisions) and two consecutive distinct structural hypotheses yield `< 0.5%` delta in `-falign-functions=64` ABBA trials.

### 7.2 Final Hygiene and Sign-Off Checklist

Before committing an optimized primitive, kernel, or model graph:

- [ ] **Analytical table recorded**: $T_{\text{HMX}}, T_{\text{HVX}}, T_{\text{DMA}}, T_{\text{floor}}, T_{\text{target}}$, and measured steady-state VENTUNO Q latencies (both host FastRPC wall time and on-DSP QTimer) documented and consistent.
- [ ] **Dead code purged**: All falsified experimental helpers, unused `Pipeline` aliases, and temporary debug probes deleted.
- [ ] **Disassembly, symbol, and layer-boundary hygiene verified**: Zero `r29` HVX spills in hot loops, hardware `loop0` active, zero `__hexagon_*div*` calls, `hexagon-readelf --dyn-syms` exports only QAIC entrypoints, and layer-boundary checks pass (no `protocol.h` in `schedule/`–`operators/`, no raw `Q6_*` / inline `asm` / manual heap in `primitives/`–`operators/` or new/modified `models/` TUs, single-graph `.cpp` modularity, acyclic Python package dependencies).
- [ ] **Formatting & style rules met**: Formatted with `hexagon-clang-format` ([`benzene/.clang-format`](../benzene/.clang-format)), anonymous `namespace { ... }` around `.cpp`-internal types, and freestanding C++23 rules respected ([dsp-template-library.md §7](dsp-template-library.md#7-programming-guidelines-and-conventions)).
- [ ] **Unit tests & full build passing**: Packer and headroom unit tests added under [`benzene/python/tests/`](../benzene/python/tests) and passing, `benzene/build.sh` clean with `BENZENE_MEASUREMENT=OFF`.
- [ ] **End-to-end device, batch-invariance & regression check passing**: Target workload (including $B > 1$ vs. $B = 1$ invariance where batched) and existing shared-primitive models verified on VENTUNO Q (`benzene.models.<model>.checks.end_to_end`) for latency, numerical accuracy, and task-level metrics.
