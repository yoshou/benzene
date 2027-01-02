---
name: profile-pmu
description: >-
  Build and run Hexagon v75 PMU measurements (--names, --measure, --events), interleaved ABBA
  benchmarks, and hexagon-llvm-objdump disassembly audits on the VENTUNO Q board. Use whenever
  profiling DSP stages, diagnosing stalls, or attributing speedups.
---

# Profile & Inspect on VENTUNO Q

Refer to [docs/dsp-optimization-guide.md §5.2, §5.4, §6.1](../../../docs/dsp-optimization-guide.md#61-roofline-regime-classification) and [docs/dsp-performance-notes.md §2, Appendix A/B](../../../docs/dsp-performance-notes.md#appendix-a-reference-of-key-pmu-hardware-events) for PMU event definitions, stall diagnosis, and noise-floor rules.

## 1. Build and Deploy a Separate PMU Binary

```bash
BENZENE_MEASUREMENT=ON BENZENE_OUT=$PWD/build/benzene_pmu ./benzene/build.sh
scp build/benzene_pmu/pkg/bin/benzene build/benzene_pmu/pkg/lib/libbenzene_skel.so arduino@ventunoq:~/benzene_meas/
```

## 2. Dump Graph Node Paths (`--names`)

`ADSP_LIBRARY_PATH` over SSH **must be semicolon-separated (`;`)**:

```bash
ssh arduino@ventunoq 'ADSP_LIBRARY_PATH="/home/arduino/benzene_meas;/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp;/dsp" \
  /home/arduino/benzene_meas/benzene --names <model_cmd> <model.hexmodel> <inputs.bin> <out_tmp.bin> --batch 1 --repeat 1'
```

## 3. Measure QTimer, `pcycles` & 8-Event PMU Sets

Upload [resources/events_starter.txt](./resources/events_starter.txt) (the starter 8-counter set from [docs/dsp-optimization-guide.md §6.1](../../../docs/dsp-optimization-guide.md#61-roofline-regime-classification)). Note: `benzene/host/measurement.cpp` does **not** ignore `#` comments — every non-empty line must contain exactly 8 space-separated event IDs (`0 .. 0x3ff`).

Write exact paths from `--names` into a selection file (one per line) and run with a sample count divisible by `--batch`:

```bash
scp .agents/skills/profile-pmu/resources/events_starter.txt arduino@ventunoq:~/events_starter.txt
ssh arduino@ventunoq 'ADSP_LIBRARY_PATH="/home/arduino/benzene_meas;/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp;/dsp" \
  /home/arduino/benzene_meas/benzene --measure ~/sel.txt --events ~/events_starter.txt \
  <model_cmd> <model.hexmodel> <inputs.bin> <out_tmp.bin> --batch 4 --repeat 5'
```

Check both clock domains: warm `set 0` DSP ms per item, host gap (`wall_ms - dsp_ms`), and core halt time (`wall_ms - pcycles / 1497600`).

## 4. Interleaved ABBA Benchmarking (Release Binaries)

Run on an idle board comparing baseline (`~/benzene_ref`) vs. candidate (`~/benzene`) in `A1 -> B1 -> B2 -> A2` order (`--repeat >= 20`):

```bash
ssh arduino@ventunoq 'set -e
for B in 1 2 4; do
  echo "=== ABBA B=$B (repeat=20) ==="
  for round in A1 B1 B2 A2; do
    if [ "$round" = A1 ] || [ "$round" = A2 ]; then D=/home/arduino/benzene_ref; else D=/home/arduino/benzene; fi
    ADSP_LIBRARY_PATH="$D;/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp;/dsp" \
      "$D/benzene" <model_cmd> <model.hexmodel> <inputs.bin> <out_tmp.bin> --batch "$B" --repeat 20
  done
done'
```

## 5. Gate 1 Disassembly & Dynamic Symbol Audit

Run inside `$SNAPDRAGON_TOOLCHAIN_IMAGE`:

```bash
bash -c 'set -euo pipefail; source scripts/_common.sh
HOST_WS="${LOCAL_WORKSPACE_FOLDER:-$WS}"
docker run --rm --platform linux/amd64 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,source=$HOST_WS,target=$WS" -w "$WS" "$SNAPDRAGON_TOOLCHAIN_IMAGE" \
  bash -c "\$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-llvm-objdump -d --demangle build/benzene/pkg/lib/libbenzene_skel.so \
    | grep -A 80 \"<SymbolSubstring>\""'
```

Remove temporary board artifacts (`~/sel.txt`, `~/benzene_ref`, `<out_tmp.bin>`) when finished.
