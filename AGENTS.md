# AGENTS.md

Workspace rules and operational quick-reference for `benzene` — a direct, compile-time-scheduled C++23 inference library for the Qualcomm QCS8275 Hexagon v75 cDSP (Arduino VENTUNO Q).

## Design Philosophy

- **Compile-time static scheduling over runtime interpreters**: Resolve thread assignment (1 HMX driver + 4 HVX workers), ring depths, tensor liveness, bidirectional 8 MiB VTCM packing, and bounded DDR arena reuse at compile time via `schedule::{Primitive, Pipeline, Dataflow, Graph}`. Prefer `static_assert` and `consteval` verification over runtime branching or dynamic graph interpretation.
- **Tri-engine & precision co-design**: Treat HMX, 4× HVX, and 2D UDMA as three concurrent engines feeding from VTCM. Co-design quantization recipes (static INT8, dynamic W8A8, 4-bit block formats, FP16), offline weight/channel packing (e.g., Hadamard rotation, SmoothQuant, zero-cost channel permutations, algebraic folds, `vlut32` LUTs), and native 2 KiB tile / blocked-planar layouts in Python so DSP inner loops remain branchless, division-free, and spill-free.
- **Zero-cost layered abstractions**: Keep hardware wrappers (`scalar/`, `vector/`, `tile/`), schedulers (`schedule/`), concept-constrained stages (`primitives/`), reusable pipelines (`kernels/`), graph port adapters (`operators/`), and model graphs (`models/`) cleanly decoupled. Express structural contracts through C++20/23 concepts, directional edges (`Reads`, `Writes`, `Updates`), and `constexpr` geometry rather than runtime flags or virtual dispatch.
- **Hardware-grounded, decoupled iteration**: Separate accuracy engineering (quantization recipes verified against PyTorch FP32/Q-sim on full evaluation sets) from kernel/schedule optimization (strictly bit-exact and batch-invariant). Drive every optimization from analytical roofline bounds, disassembly inspection, and controlled on-board ABBA + PMU measurements.

## Repository Map

- `benzene/dsp/` — Freestanding C++23 DSP skel (`libbenzene_skel.so`) layered as `runtime/`, `scalar/`, `vector/`, `tile/`, `schedule/`, `primitives/`, `kernels/`, `operators/`, `models/`, `rpc/`.
- `benzene/host/` — `aarch64` Linux FastRPC runner (`benzene`) and CLI model commands.
- `benzene/include/benzene/protocol.h` & `benzene/benzene.idl` — Shared wire constants, blob layouts, and FastRPC IDL.
- `benzene/python/` — PyTorch reference models, calibration/quantization recipes, `.hexmodel`/`.tab` exporters, board verification checks (`benzene.models.*`), and unit tests (`benzene/python/tests/`).
- `dsp2x86/` — Bit-exact Hexagon v75 → x86_64 AOT translator (`build/dsp2x86/benzene_x86`).
- `scripts/` — Shared environment config (`scripts/_common.sh`), dataset/checkpoint downloads, venv setup.
- `work/` — Local checkpoints, datasets, calibration caches, and exported `.hexmodel` files (gitignored).
- `docs/` — Primary engineering references (do not duplicate their contents here).

## Authoritative Documentation

Consult these references on demand before designing kernels, changing schedules, or diagnosing latency:

- `docs/dsp-template-library.md` — DSP template architecture, tile/memory layouts, `schedule::{Pipeline, Dataflow, Graph}` APIs, layer boundaries, naming/formatting, and verification checklist.
- `docs/dsp-optimization-guide.md` — Tri-engine (HMX / HVX / UDMA) roofline model, analytical lower bounds, precision-schedule co-design, and Gate 1/2/3 closed-loop optimization workflow.
- `docs/dsp-performance-notes.md` — Empirical Hexagon v75 PMU characterization, L2/VTCM/UDMA/TLB stalls, LTO/inlining behavior, and ABBA causal attribution protocol.
- `README.md` — Supported models, VENTUNO Q benchmark table, and end-to-end check commands.

## Build, Test, Format, and Board Commands

- **Release build** (runs inside `$SNAPDRAGON_TOOLCHAIN_IMAGE` from `scripts/_common.sh`):
  ```bash
  ./benzene/build.sh                                             # -> build/benzene/pkg/{bin/benzene, lib/libbenzene_skel.so}
  ```
- **PMU / profiling build** (uses a separate `BENZENE_OUT` so release artifacts stay intact):
  ```bash
  BENZENE_MEASUREMENT=ON BENZENE_OUT=$PWD/build/benzene_pmu ./benzene/build.sh
  ```
- **Offline x86_64 AOT check**:
  ```bash
  ./dsp2x86/build.sh
  ```
- **Python environment & unit tests** (use the project venv; system `python3` lacks `numpy`/`torch` and `pytest` is not installed):
  ```bash
  export PYTHONPATH=$PWD/benzene/python
  PY=/opt/torch/venv-models/bin/python
  $PY -m unittest discover -s benzene/python/tests -v
  ```
- **Board deploy & execution** (`config/board.env` defines `BOARD_HOST`/`BOARD_USER`):
  ```bash
  $PY -c "from benzene import board; board.push_build()"
  ```
  When invoking `benzene` directly over SSH on the board, **`ADSP_LIBRARY_PATH` must be semicolon-separated (`;`), not colon-separated**:
  ```bash
  ADSP_LIBRARY_PATH="/home/arduino/benzene;/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp;/dsp" /home/arduino/benzene/benzene ...
  ```
- **C++ formatting & binary inspection** (tools live inside `$SNAPDRAGON_TOOLCHAIN_IMAGE` under `$HEXAGON_TOOLS_ROOT/Tools/bin/`):
  - Format modified/added C++ files with `hexagon-clang-format -i` (uses `benzene/.clang-format`) inside the toolchain container.
  - Inspect generated assembly and dynamic exports with `hexagon-llvm-objdump -d` and `hexagon-readelf --dyn-syms -W`.

## Hard Invariants

1. **Freestanding C++23 DSP rules**: No exceptions, no RTTI, no `libc++` containers/streams, no `operator new`/`delete` (allocate via `runtime/heap.h` or `session.state<T>()`), no non-trivial static destructors, and **never place `.cpp` files directly in `benzene/dsp/`** (SDK CMake treats top-level `.cpp` files as a request to bundle `libc++`).
2. **Strict layer boundaries**:
   - `schedule/`, `primitives/`, `kernels/`, and `operators/` must never include `benzene/protocol.h`.
   - `primitives/`, `kernels/`, `operators/`, and new/modified `models/` TUs must route vector/matrix ops and allocations through `vector/`, `tile/`, and `runtime/` — not raw `Q6_*` intrinsics, inline asm, or `memalign`/`malloc`.
   - Only `dsp/rpc/*_calls.cpp` entrypoints may have default symbol visibility; wrap all `.cpp`-local structs, tensors, scopes, and graphs in `namespace { ... }`.
3. **Bit-exactness and regression safety**:
   - Kernel and schedule changes must remain **bit-exact** (and batch-invariant across batch sizes) against pre-change reference outputs; re-run full accuracy evaluations whenever quantization recipes change.
   - Verify no regression in existing models when editing shared `vector/`, `tile/`, `primitives/`, or `kernels/` headers.
4. **Measured attribution**:
   - Check disassembly (Gate 1: zero unintended `r29` HVX stack spills, hardware `loop0`, no `__hexagon_divsi3`, no `memcpy@plt`) before benchmarking.
   - Measure speedups on an idle board with interleaved ABBA trials (`--repeat >= 20`) and confirm DSP + PMU causality (`0x240`, `0x111`, `0xed`, `0x118`).

## Code Style & Repository Hygiene

- Follow `benzene/.clang-format` (`IndentWidth: 4`, `ColumnLimit: 120`, `PointerAlignment: Middle`, `#pragma once`, preserved include blocks, no trailing namespace comments).
- Match existing model layout across `benzene/dsp/models/<model>/`, `benzene/dsp/rpc/<model>_calls.cpp`, `benzene/host/<model>_commands.cpp`, and `benzene/python/benzene/models/<model>/`, referencing a peer model from the same architecture family (CNN, ViT/3D, FP16, or VLM/LLM).
- Keep comments minimal and factual: reserve them for non-obvious hardware, layout, or compiler constraints. Avoid ASCII banner dividers, exclamation marks, narrative/history comments, and unused helpers, constants, or imports.
- Choose concise, descriptive type names for `schedule::Graph` layouts, tensors, scopes, and value providers (`GraphNamesOf` exposes them directly in `--names` and `--measure`).
- Clean up temporary files, backup directories, and scratch outputs on both the local workspace and the target board before finishing.
- Keep `README.md` (supported models/benchmarks) and `docs/dsp-template-library.md` (new shared primitives/kernels) in sync at the existing level of granularity; do not duplicate implementation minutiae into docs.
