---
name: port-model
description: >-
  End-to-end runbook for porting, quantizing, exporting, implementing, and verifying a new
  neural network model in benzene for the Hexagon v75 cDSP (VENTUNO Q). Use when adding a new
  model package under benzene/dsp/models/ and benzene/python/benzene/models/.
---

# Port a Model to benzene

Follow [docs/dsp-optimization-guide.md §4.1](../../../docs/dsp-optimization-guide.md#41-phase-1--preflight-precisionschedule-co-design-and-functional-baseline) for precision–schedule co-design and [docs/dsp-template-library.md §6–§7](../../../docs/dsp-template-library.md#6-composing-primitives-kernels-operators-models-and-fastrpc-entrypoints) for DSP architecture, graph assembly, and coding conventions. Pick a peer model from the same architecture family as a structural reference:

- **Static-INT8 / hybrid CNNs**: `rtmdet`, `rtdetrv2`, `rtmpose`, `yolo11m_seg`
- **FP16 CNNs, segmentation & matchers**: `sam2`, `superpoint_lightglue`, `xfeat_lightglue`
- **Dynamic W8A8 ViTs & 3D perception**: `vggt`, `romav2`, `horizonstream`, `abot_recon`
- **W8A8 / 4-bit VLMs & autoregressive decode**: `cosmos3_edge`

## 1. Python Reference, Calibration & Baseline Quantization Recipe

1. Create `benzene/python/benzene/models/<model>/` with `paths.py`, `network.py`, and `evaluate.py` (plus `calibrate.py` and `recipes.py` when quantized).
2. Verify standalone PyTorch parity against the upstream checkpoint and record the FP32 / BF16 task-metric baseline on the standard evaluation set.
3. Co-design an initial hardware-exact quantization recipe per [docs/dsp-optimization-guide.md §4.1](../../../docs/dsp-optimization-guide.md#41-phase-1--preflight-precisionschedule-co-design-and-functional-baseline) (disjoint calibration, full task-metric evaluation, export-time arithmetic headroom). Treat this recipe as a baseline co-design contract that may be revisited during optimization rather than a frozen precondition.

## 2. Exporter, Shared Packers & Wire Protocol

1. Add `export_hexmodel.py` sharing the quantization plan from `recipes.py` and writing `work/<model>/out/<model>.hexmodel` + `.tab`.
2. Add any new shared Python packers to `benzene/python/benzene/kernels/` with headroom and equivalence unit tests in `benzene/python/tests/`.
3. Add wire constants, blob part enums, and `kReferences` to [benzene/include/benzene/protocol.h](../../../benzene/include/benzene/protocol.h), and add the RPC signature to [benzene/benzene.idl](../../../benzene/benzene.idl).

## 3. DSP Graph, RPC Wrapper & Host CLI

1. Add any missing generic ops to `benzene/dsp/{vector,tile,primitives,kernels,operators}/` following [docs/dsp-template-library.md §6–§7.2](../../../docs/dsp-template-library.md#72-symbol-visibility-linkage-and-translation-unit-hygiene).
2. Implement `benzene/dsp/models/<model>/` (`<model>.h`, `state.h`, `graphs.h`, `<model>.cpp`, and modular single-graph `.cpp` TUs) following [docs/dsp-template-library.md §6.4](../../../docs/dsp-template-library.md#64-assembling-model-graphs-persistent-state-and-fastrpc-wrappers-models-rpc).
3. Add the FastRPC validation wrapper in `benzene/dsp/rpc/<model>_calls.cpp` and register sources in [benzene/dsp/CMakeLists.txt](../../../benzene/dsp/CMakeLists.txt).
4. Add the host runner command in `benzene/host/<model>_commands.cpp` and wire it into [benzene/host/commands.h](../../../benzene/host/commands.h), [benzene/host/main.cpp](../../../benzene/host/main.cpp), and [benzene/CMakeLists.txt](../../../benzene/CMakeLists.txt).

## 4. Build & Functional Baseline Verification

1. Build `./benzene/build.sh` and verify symbol exports and layer boundaries per [docs/dsp-optimization-guide.md §5.2](../../../docs/dsp-optimization-guide.md#52-gate-1--compile-static-disassembly-and-layer-boundary-audit).
2. Add `benzene/python/benzene/models/<model>/checks/` (e.g., `end_to_end.py`) and run the cascaded checks in [docs/dsp-optimization-guide.md §5.3](../../../docs/dsp-optimization-guide.md#53-gate-2--cascaded-numerical-correctness-and-invariance-verification) (host packer `unittest`, optional `./dsp2x86/build.sh`, on-board `--compare`, batch/chunk invariance, and full task-metric evaluation).
3. Once the functional baseline passes on VENTUNO Q, use the `optimize` skill for Altitude 1 / Altitude 2 performance tuning.
