---
name: optimize
description: >-
  Closed-loop Hexagon v75 performance optimization workflow for benzene models and kernels using
  roofline bounds, Gate 1 disassembly audits, Gate 2 bit-exact verification, and Gate 3 on-board
  ABBA + PMU attribution. Use when reducing latency, VTCM/DDR traffic, or HVX/HMX/UDMA stalls.
---

# Optimize a benzene Model or Kernel

Execute the two-altitude closed-loop methodology in [docs/dsp-optimization-guide.md](../../../docs/dsp-optimization-guide.md) end-to-end until convergence (**do not stop after Stage 1 while recoverable slack remains**). Pair this skill with `profile-pmu` for measurement builds, PMU capture, ABBA runs, and disassembly commands.

## Stage 1 — Precision–Schedule Co-Design & Macro Structure

Skip directly to the Checkpoint below if the quantization contract is already locked and the task is bit-exact polish only.

1. Compute initial per-stage and end-to-end $(T_{\text{HMX}}, T_{\text{HVX}}, T_{\text{DMA}}, T_{\text{floor}}, T_{\text{target}})$ ([docs/dsp-optimization-guide.md §2–§3](../../../docs/dsp-optimization-guide.md#3-analytical-lower-bound-t_textfloor-and-production-target-t_texttarget-estimation)), capture warm PMU profiles and host–DSP gap ([§4.2](../../../docs/dsp-optimization-guide.md#42-phase-2--analytical-budget-system-boundary-attribution-and-warm-graph-profiling)), and triage by recoverable slack ([§4.3](../../../docs/dsp-optimization-guide.md#43-phase-3--amdahl-triage-by-recoverable-slack), [§6.1](../../../docs/dsp-optimization-guide.md#61-roofline-regime-classification)).
2. Apply high-leverage precision–schedule co-design and macro structural levers ([§4.1](../../../docs/dsp-optimization-guide.md#41-phase-1--preflight-precisionschedule-co-design-and-functional-baseline), [§4.4](../../../docs/dsp-optimization-guide.md#44-phase-4--cheapest-first-graph-algebraic-memory-and-system-levers)), validating each wave through Gate 1 ([§5.2](../../../docs/dsp-optimization-guide.md#52-gate-1--compile-static-disassembly-and-layer-boundary-audit)), Gate 2 (packer unit tests + full task-metric accuracy, [§5.3](../../../docs/dsp-optimization-guide.md#53-gate-2--cascaded-numerical-correctness-and-invariance-verification)), and Gate 3 ([§5.4](../../../docs/dsp-optimization-guide.md#54-gate-3--controlled-hardware-timing-and-pmu-attribution)).
3. Once accuracy and macro engine assignment settle, save the **Stage 1 Golden output binary** and baseline ABBA + PMU measurements.

## Checkpoint — Residual-Slack Audit (Auto-Continue to Stage 2)

1. Recompute $(T_{\text{floor}}, T_{\text{target}})$ and per-stage $\Delta T_i = \max(0, T_{\text{measured},i} - T_{\text{floor},i})$ on the Stage 1 Golden baseline ([§4.2–§4.3](../../../docs/dsp-optimization-guide.md#43-phase-3--amdahl-triage-by-recoverable-slack)), and audit cross-stage/system slack (inter-graph DDR round-trips, unoverlapped DMA/stores, redundant tile/strip overlap, and host–DSP gap).
2. Proceed automatically into Stage 2 unless [§7.1](../../../docs/dsp-optimization-guide.md#71-quantitative-convergence-criteria) is satisfied.

## Stage 2 — Bit-Exact Tightening & Polish (Run to Convergence)

Hold numerical outputs strictly **bit-exact** against the Stage 1 Golden and iterate one falsifiable hypothesis at a time across remaining Altitude 1 and Altitude 2 slack ([§4.4–§4.5](../../../docs/dsp-optimization-guide.md#44-phase-4--cheapest-first-graph-algebraic-memory-and-system-levers), [§5](../../../docs/dsp-optimization-guide.md#5-altitude-2-single-kernel-closed-loop-optimization-workflow), [§6](../../../docs/dsp-optimization-guide.md#6-bottleneck-diagnosis-and-transformation-playbook)):

1. **Gate 1 (Compile, Disassembly & Boundaries)**: Build `./benzene/build.sh` and verify all checks in [§5.2](../../../docs/dsp-optimization-guide.md#52-gate-1--compile-static-disassembly-and-layer-boundary-audit) before touching the board.
2. **Gate 2 (Bit-Exact & Regression)**: Verify `cmp -s` parity against the Stage 1 Golden plus batch/chunk invariance ([§5.3](../../../docs/dsp-optimization-guide.md#53-gate-2--cascaded-numerical-correctness-and-invariance-verification)). Whenever shared `vector/`, `tile/`, `primitives/`, `kernels/`, or `operators/` headers change, verify no correctness or latency regression on a peer model using that family and run `benzene/python/tests/`.
3. **Gate 3 (ABBA & PMU Causality)**: Measure on an idle VENTUNO Q via interleaved ABBA (`--repeat >= 20`) and confirm coupled-stage totals plus expected PMU counter movement ([§4.5](../../../docs/dsp-optimization-guide.md#45-phase-5--coupled-whole-graph-integration-and-regression-verification), [§5.4](../../../docs/dsp-optimization-guide.md#54-gate-3--controlled-hardware-timing-and-pmu-attribution)).
4. Keep only changes passing Gates 1–3; revert failed hypotheses cleanly without leaving dead template code.

## Sign-Off

Terminate when any criterion in [§7.1](../../../docs/dsp-optimization-guide.md#71-quantitative-convergence-criteria) holds, complete [§7.2](../../../docs/dsp-optimization-guide.md#72-final-hygiene-and-sign-off-checklist) (including final full evaluation on VENTUNO Q and board cleanup), and hand off to the `commit` skill when ready.
