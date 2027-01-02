# benzene

**benzene** runs feature & dense matching, 3D reconstruction & streaming SLAM, video segmentation, object detection & pose estimation, and vision-language models directly on the **Arduino VENTUNO Q**'s Hexagon NPU (**Qualcomm QCS8275, Hexagon v75 cDSP**) over FastRPC—without QAIRT or QNN.

- **Custom HVX / HMX / UDMA kernels**: Standalone C++23 DSP library (`libbenzene_skel.so`, `hexagon-clang` 21, LTO, no exceptions/RTTI/`libc++`) and `aarch64` host runner (`benzene`) covering INT8, W8A8, and FP16 convolutions and GEMMs, 8-bit/4-bit GEMV, flash & segment attention, and gated delta rule recurrence.
- **Compile-time static scheduling**: `schedule::Graph`, `Pipeline`, and `Dataflow` plan 8 MiB VTCM allocations, bounded packed DDR workspaces, progressive UDMA weight streams, and 1-driver (HMX) + 4-worker (HVX) execution at compile time.
- **Quantization & Python toolchain**: Host PyTorch pipelines (`benzene.models.*`) for static INT8, dynamic W8A8, 4-bit block formats (`q4_0`, `int4_g128`, `iq4_nl`), and FP16—with Hadamard rotation, SmoothQuant, and RTN / GPTQ / GPTAQ calibration, `.hexmodel` export, and board verification.
- **Profiling & x86_64 AOT translation**: Per-node QTimer, `pcycles`, and 8-counter hardware PMU profiling (`BENZENE_MEASUREMENT=ON`) documented in [docs/dsp-performance-notes.md](docs/dsp-performance-notes.md), plus bit-exact Hexagon v75 → x86_64 AOT binary translation (`dsp2x86`).

## Supported Models & VENTUNO Q Benchmarks

Measured on physical VENTUNO Q hardware (Hexagon v75 @ `1498 MHz`, 4× 128 B HVX, 1× HMX, 8 MiB VTCM, release build). Latencies are host-measured FastRPC wall times excluding model load.

| Model (Recipe) | Package (`benzene.models.*`) | Input | FastRPC Latency (VENTUNO Q) | Device Accuracy (vs. Reference) |
|---|---|---|---|---|
| **SuperPoint + LightGlue** (`dev+fp16`) | `superpoint_lightglue` | `480×640`, ≤1024 kpts | SuperPoint 7.4 ms; LightGlue 22–24 ms (adaptive 13–15 ms) | Same-pixel kpts; match P/R 98.9% / 99.1% vs. PyTorch |
| **XFeat + LighterGlue** (`dev+fp16`) | `xfeat_lightglue` | `480×640`, 1024 kpts | XFeat 3.3 ms; LighterGlue 7.5–8.5 ms (adaptive 5.6–6.6 ms) | Same-pixel kpts; match P/R 98.3% / 98.5% vs. PyTorch |
| **ALIKED-n16 + LightGlue** (`dev+fp16`) | `aliked_lightglue` | `480×640`, ≤1024 kpts | ALIKED 22.1 ms; LightGlue 12–18 ms (adaptive 7.5–12.3 ms) | Bit-exact features; match P/R 99.0% / 99.2% vs. PyTorch |
| **LoMa** (`dev+w8a8+fp16`) | `loma` | `1024×768` / `644×476` | 387 ms/img, matcher 145 ms (0.92 s/pair) | Bit-exact kpts; match P/R 98.4% / 97.9% vs. PyTorch |
| **RoMa v2** (`w8a8_dev`) | `romav2` | `640×640` pairs | 0.73 s/pair (DINOv3 134 ms/img, matcher+DPT 241 ms, refiners 177 ms) | Warp 0.47 px; pose AUC@5/10/20 48.7 / 64.4 / 78.1 *(fp32: 48.7 / 65.0 / 78.7)* |
| **VGGT-1B** (`w8a8_tfc`) | `vggt` | 8× `392×518` (8328 tok) | Transformer 3.94 s, heads 1.26 s | Depth 0.37%, pts 0.84%, rot 0.08°; AUC@30 0.916 *(fp32: 0.917)* |
| **AnySplat** (`w8a8_tfc`) | `anysplat` | 8× `448×448` (8232 tok) | Transformer 3.88 s, heads 1.43 s | Render 25.6 dB, depth 0.62%; held-out 14.4 dB *(fp32: 14.5 dB)* |
| **HorizonStream** (`w8a8_tfc`) | `horizonstream` | 52× `378×518` stream | First 10f 7.47 s; 0.94 s/frame, heads 0.11 s | Depth 0.34%, rot 0.23°; ATE 0.020 m *(fp32: 0.019 m)* |
| **ABot-Recon** (`w8a8_th`) | `abot_recon` | 52× `280×504` stream | 331 ms/frame, heads 60 ms | Depth 0.31%, rot 0.17°; ATE 0.026 m *(fp32: 0.025 m)* |
| **SAM 2.1 Hiera-S** (`fp16`) | `sam2` | `1024×1024` (30 videos) | Encoder 155 ms/frame; 200 ms/obj·frame | Mask IoU 0.999; J&F 0.895 / 0.848 *(fp32: 0.895 / 0.848)* |
| **RT-DETRv2-R50** (`static_int8+w8a8`) | `rtdetrv2` | `640×640` (`b=1..6`) | 14.2 ms/img (`b=1`), 13.0 ms (`b=2`), 12.5 ms (`b=6`) | COCO 500 imgs: AP 55.58, AP50 73.75 *(fp32: 55.94, 74.28)* |
| **RTMDet-m** (`static_int8`) | `rtmdet` | `640×640` (`b=1..8`) | 9.08 ms/img (`b=1`), 7.80 ms (`b=5`), 7.63 ms (`b=8`) | COCO-Person 500 imgs: AP 64.01, AP50 85.26 *(fp32: 64.37)* |
| **YOLO11-m-seg** (`static_int8+w8a8`) | `yolo11m_seg` | `640×640` (`b=1..8`) | 6.68 ms/img (`b=1`), 5.99 ms (`b=2`), 5.47 ms (`b=4`) | COCO 500 imgs: Box 52.52, Mask 43.89 *(fp32: 53.02, 44.01)* |
| **RTMPose-l** (`static_int8+w8a8`) | `rtmpose` | `384×288` (`b=1..16`, 133 kpts) | 4.53 ms/crop (`b=1`), 3.16 ms (`b=5`), 2.82 ms (`b=16`) | WholeBody 500 crops: AP 63.65, Body 72.66 *(fp32: 64.44)* |
| **Cosmos3-Edge** (`w8a8_sq05s_gptq`) | `cosmos3_edge` | 8 imgs / 1024-tok prefill | Vision 1.24 s (1 img 0.19 s); prefill 273 ms; decode 47.8 ms/tok (4-bit 25.8–32.8 ms) | Vision/prefill RMS 6.4% / 7.1%; decode vs. BF16 KL 0.0057, top-1 100% (4-bit KL 0.041) |

## Getting Started

1. **Open in VS Code Dev Container** (**Dev Containers: Reopen in Container**). First-time setup automatically pulls the Snapdragon toolchain image (`ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`), installs the ROCm PyTorch venv (`/opt/torch/venv-models` via `scripts/install-venv.sh`), and creates `config/board.env` from `config/board.env.example`.
2. **Configure board SSH & fetch inputs**: Set `BOARD_HOST` (SSH alias, `<name>.local`, or IP) in `config/board.env`, then download upstream checkpoints and datasets (~36 GB, SHA-256 verified) into `work/`:
   ```bash
   scripts/download-inputs.sh
   scripts/gpu-check.sh                                 # optional: verify host AMD/ROCm GPU passthrough
   ```
3. **Build & deploy**:
   ```bash
   benzene/build.sh                                     # -> build/benzene/pkg/{bin/benzene, lib/libbenzene_skel.so}

   export PYTHONPATH=$PWD/benzene/python
   PY=/opt/torch/venv-models/bin/python
   $PY -c "from benzene import board; board.push_build()"
   ```

## Evaluation & Verification

Each `benzene.models.<model>` package provides `calibrate`, `evaluate`, `export_hexmodel`, and `checks` entrypoints (plus `prepare_data` / `prepare_bundle` where applicable):

```bash
export PYTHONPATH=$PWD/benzene/python
PY=/opt/torch/venv-models/bin/python

# Feature & Dense Matching (--adaptive available on LightGlue / LighterGlue)
$PY -m benzene.models.superpoint_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2
$PY -m benzene.models.xfeat_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2
$PY -m benzene.models.aliked_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2
$PY -m benzene.models.loma.checks.end_to_end --pairs 0 1 2
$PY -m benzene.models.romav2.checks.end_to_end --all --light --save device_w8a8_dev

# 3D Reconstruction, SLAM & Video Segmentation
$PY -m benzene.models.vggt.checks.end_to_end w8a8_tfc --samples 0 1 2
$PY -m benzene.models.anysplat.checks.end_to_end w8a8_tfc --samples 0-23
$PY -m benzene.models.horizonstream.checks.end_to_end w8a8_tfc --samples 0-9
$PY -m benzene.models.abot_recon.checks.end_to_end w8a8_th --samples 0-9
$PY -m benzene.models.sam2.checks.end_to_end --samples 0-29

# Object Detection, Instance Segmentation, Whole-Body Pose & Vision-Language
$PY -m benzene.models.rtdetrv2.checks.end_to_end --limit 500 --batch 2
$PY -m benzene.models.rtmdet.checks.end_to_end --limit 500 --batch 5
$PY -m benzene.models.yolo11m_seg.checks.end_to_end --limit 500 --batch 4
$PY -m benzene.models.rtmpose.checks.end_to_end --limit 500 --batch 5
$PY -m benzene.models.cosmos3_edge.checks.generate device w8a8_sq05s_gptq --samples 0-7  # add --dec4 dev_w8a8_q4hs
```

For bit-exact native x86_64 execution without board hardware, `dsp2x86/build.sh` AOT-lifts `libbenzene_skel.so` into `build/dsp2x86/benzene_x86`.

## Profiling

Build with `BENZENE_MEASUREMENT=ON benzene/build.sh` to enable on-DSP graph profiling without altering heap placement:

```bash
./benzene --names <command> <args...>                                      # list schedule::Graph node paths
./benzene --measure selections.txt [--events events.txt] <command> <args...> # QTimer, pcycles & 8-event PMU sets
```

See [docs/dsp-template-library.md](docs/dsp-template-library.md) for the DSP template architecture and programming conventions, [docs/dsp-optimization-guide.md](docs/dsp-optimization-guide.md) for multi-engine roofline modeling, analytical lower-bound estimation, and the closed-loop optimization workflow, and [docs/dsp-performance-notes.md](docs/dsp-performance-notes.md) for L2 cache indexing, VTCM/DDR placement, UDMA contention, HVX spills, LTO alignment effects, and PMU diagnostics.

## License

MIT ([LICENSE](LICENSE)). Third-party model sources, checkpoints, and datasets fetched into `work/` remain under their respective upstream licenses.
