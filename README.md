# Arduino VENTUNO Q NPU development (benzene)

**benzene** runs computer vision, object detection, 2D whole-body pose estimation, 3D reconstruction, segmentation, and vision-language models directly on the Arduino VENTUNO Q's Hexagon NPU (Qualcomm QCS8275, Hexagon v75 cDSP) using custom HVX / HMX / UDMA kernels over FastRPC—without QAIRT or QNN. This repository contains benzene, its host-side Python quantization/evaluation/export toolchain, Hexagon v75 performance documentation, and the development container.

## Repository layout

```
.devcontainer/        Dev container (pulls the Snapdragon toolchain image and installs the models' venv)
config/               Board connection settings (board.env.example -> board.env)
scripts/              Toolchain/venv configuration, venv installation, external input download, and GPU check
docs/                 Hexagon v75 cDSP performance characterization and optimization guide (dsp-performance-notes.md)
benzene/              Custom HVX / HMX / UDMA runtime on the Hexagon NPU and the models it runs
  benzene.idl         FastRPC interface definition between host and DSP
  build.sh            Cross-build driver (runs CMake/Ninja inside the Snapdragon toolchain container)
  include/            Shared host/DSP protocol headers
  dsp/                C++23 DSP library: scalar, vector, runtime, schedule, tile, primitives, kernels, models, rpc
  host/               C++23 aarch64 Linux host runner (CLI, FastRPC session, model loading, timing/measurement)
  python/             Pinned venv package lists (requirements*.txt) and the benzene Python package
    benzene/          Weight-stream packers (kernels), model file I/O, board access, quantization, and per-model
                      pipelines (models/<model>: data prep, calibration, evaluation, export, bundles, device checks)
dsp2x86/              Bit-exact Hexagon v75 -> x86_64 AOT binary translator, HVX/HMX runtime, and host shim
  build.sh            End-to-end x86_64 build (builds dsp2x86, translates libbenzene_skel.so, builds benzene_x86)
  src/                LLVM-based Hexagon ELF lifter/translator (`dsp2x86`) and runtime (`libdsp2x86_rt.so`)
  host_compat/        FastRPC / DMA-BUF compatibility headers and shim for running `benzene` natively on x86_64
build/                Build outputs (not tracked)
work/                 Model data: source checkouts, weights, datasets, calibration, exports, eval outputs (not tracked)
```

## Getting started

1. Open this folder in VS Code and run **Dev Containers: Reopen in Container**.
2. On first creation, `.devcontainer/post-create.sh` runs automatically (takes a few minutes):
   - copies the host's `~/.ssh` into the container and creates `config/board.env` from `config/board.env.example` if missing
   - pulls the Snapdragon toolchain image (`ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`, Hexagon SDK + LLVM, ~1.7 GB) into the host's Docker
   - installs the models' venv (`scripts/install-venv.sh`, several GB) into the persistent Docker volume `ventunoq-torch` (`/opt/torch/venv-models`): Python 3.12.16 and the packages pinned in `benzene/python/requirements-rocm.txt` (PyTorch for ROCm) and `benzene/python/requirements.txt`
3. Configure `config/board.env` (defaults in `config/board.env.example`: `BOARD_HOST=ventuno-q.local`, `BOARD_USER=arduino`, `BOARD_SSH_PORT=22`, `BOARD_BENZENE_DIR=/home/arduino/benzene`).
   - `BOARD_HOST` can be a `Host` alias from `~/.ssh/config` (in which case `HostName`, `User`, and `IdentityFile` come from `~/.ssh/config`), a `<name>.local` mDNS name, or an IP address.
   - If not using an existing SSH key configuration, register your key with `ssh-copy-id arduino@<host>`.
4. Fetch the models' external inputs into `work/` (~36 GB) with `scripts/download-inputs.sh`: pinned upstream source checkouts, SHA-256-verified weights, pinned Hugging Face models and datasets (CV-Bench, RealWorldQA), and the TUM RGB-D, Mip-NeRF 360, and DAVIS 2017 datasets. Existing files are verified and kept.

### Container environment settings (`containerEnv` in `.devcontainer/devcontainer.json`)

| Variable | Default | Description |
|---|---|---|
| `TOOLCHAIN_AUTO_PULL` | `1` | Set to `0` to skip pulling the Snapdragon toolchain image in post-create (`benzene/build.sh` pulls it on first run) |
| `VENV_AUTO_INSTALL` | `1` | Set to `0` to skip installing the models' venv in post-create (`scripts/install-venv.sh` installs it later) |

## benzene architecture and build

benzene consists of a single Hexagon DSP shared library (`libbenzene_skel.so`, compiled with `hexagon-clang` 21, C++23, `-O2`, LTO, `-mhvx-ieee-fp`, without exceptions/RTTI/libc++) and an aarch64 Linux host runner (`benzene`), cross-compiled inside the Snapdragon toolchain image through the host's Docker daemon.

### DSP library layers (`benzene/dsp`)

Each layer builds strictly on the layers before it:

| Layer | Responsibility |
|---|---|
| `scalar` | Compile-time and scalar math, rounding, bilinear interpolation |
| `vector` | HVX 128 B vector instructions, math, quantization, compile-time lookup tables (int8 scale, GELU) |
| `runtime` | FastRPC session (clocks pinned at max corner, DCVS off), 4-worker + driver thread pool, UDMA ring, DSP heap, cache, optional graph/PMU measurement |
| `schedule` | Compile-time scheduling: tile pipelines (`pipeline.h`), row/tile dataflows of nodes linked by ring buffers (`schedule::Dataflow`: `dataflow.h`, `dataflow/`) and `schedule::Graph` (`graph.h`, `graph/`) managing placed VTCM/DDR tensors and bounded packed DDR workspaces; shared storage, parameter and option declarations (`storage.h`, `primitive.h`, `options.h`) |
| `tile` | HMX matrix-engine instructions, operand formats (int8 / fp16), accumulators, attention, layer norm |
| `primitives` | Single-unit pipeline computations and resource budgets (GEMM, GEMV, int8/fp16 conv, int8 depthwise & max pool, attention, gated delta rule, activations) |
| `kernels` | Schedules and entries built from the primitives (`gemm_w8a8`, `gemv`, `convolution_int8`, `convolution_w8a8`, `convolution_fp16`, `cnn_int8`, `gated_delta_rule`) |
| `operators` | Graph operators over placed tensors (int8/w8a8/fp16 feature maps, GELU table) |
| `models/modules` | Shared network building blocks (ViT blocks with K/V head striping, segment attention, DPT head, camera head, CSPNeXt backbone/PAFPN (`cspnext`), heatmap/NMS/sorting) |
| `models` | Model-specific execution graphs (every RPC compute entry is a `schedule::Graph`) |
| `rpc` | FastRPC entrypoints implementing `benzene/benzene.idl` |

Primitive headers are organized by operation. Related operations share a directory, such as
`primitives/attention/` for score calculation, softmax, and value aggregation. Each model or shared module
defines one `schedule::Graph` per source file. Reusable subgraphs and tensor layouts live in headers next
to their callers. For example, `models/loma/loma.cpp` runs the graphs in `detector.cpp` and `descriptor.cpp`,
which both use `refiner.h` and `context.h`.

### Building and deploying

```bash
benzene/build.sh                                       # -> build/benzene/pkg/{bin/benzene, lib/libbenzene_skel.so}
benzene/build.sh --clean                               # clean rebuild
BENZENE_MEASUREMENT=ON benzene/build.sh                # build with on-DSP graph timing & PMU instrumentation
```

`BENZENE_SRC` and `BENZENE_OUT` can override the source and output directories (useful for A/B binary comparisons).

Push the build to `$BOARD_BENZENE_DIR` on the board using the models' venv:

```bash
export PYTHONPATH=$PWD/benzene/python                  # from the repository root
PY=/opt/torch/venv-models/bin/python
$PY -c "from benzene import board; board.push_build()"
```

### Running on x86_64 with `dsp2x86`

`dsp2x86` AOT-translates `libbenzene_skel.so` (along with the Hexagon v75 `libc.so` math routines it links) into a native x86_64 shared library (`libbenzene_skel_x86.so`) and builds a bit-exact native host runner (`benzene_x86`):

```bash
dsp2x86/build.sh                                       # builds benzene if needed, then build/dsp2x86/*
dsp2x86/build.sh --clean                               # clean rebuild of build/dsp2x86
build/dsp2x86/benzene_x86 <model> <hexmodel> <bundle> <out_dir>
```

`build/dsp2x86/benzene_x86` resolves `libcdsprpc.so` (`-> libbenzene_skel_x86.so`) and `libdsp2x86_rt.so` via `$ORIGIN` RPATH and runs benzene's models bit-exact against the Hexagon v75 board without requiring board hardware.

## Supported models and Python workflow

benzene supports 14 models (15 distinct DSP pipelines including shared LightGlue matchers):

| Category | Package (`benzene.models.<name>`) | Upstream model | DSP / Python reuse |
|---|---|---|---|
| Keypoint matching | `superpoint_lightglue` | SuperPoint + LightGlue | Shared `benzene.models.lightglue` & `dsp/models/lightglue`, `int8_maps`, `cell_heatmap` |
| Keypoint matching | `xfeat_lightglue` | XFeat + LighterGlue | Shared `lightglue`, `int8_maps`, `cell_heatmap`, `score_sort` |
| Keypoint matching | `aliked_lightglue` | ALIKED-n16 + LightGlue | Shared `lightglue`, `int8_maps`, `score_sort` |
| Semi-dense matching | `loma` | davnords/LoMa (DaD + DINOv2 + LightGlue) | `vision_transformer`, `int8_maps`, `lightglue`, `loma.dinov2_quantization` |
| Dense matching | `romav2` | Parskatt/RoMaV2 (DINOv3 ViT-L/16 + matcher + DPT + VGG/CNN refiners) | `vision_transformer`, `dpt_head`, `fp16_maps`, `int8_maps`, `depthwise_int8`, `max_pool_int8`, `lightglue` eval pairs |
| 3D reconstruction | `vggt` | facebook/VGGT-1B | `vision_transformer`, `camera_head`, `dpt_head` |
| 3D Gaussian splatting | `anysplat` | lhjiang/anysplat | Builds on `benzene.models.vggt`, `dsp/models/vggt`, `dpt_head`, `fp16_maps` |
| Streaming 3D recon | `horizonstream` | NicolasCC/HorizonStream | VGGT weight layouts & DSP `vision_transformer`, `segment_attention`, `camera_head`, `dpt_head`, `gated_delta_rule` |
| Streaming 3D recon | `abot_recon` | acvlab/ABot-Recon | VGGT weight layouts & DSP `vision_transformer`, `segment_attention`, `fp16_maps` |
| Video segmentation | `sam2` | facebook/sam2.1-hiera-small | fp16 conv/GEMM/attention kernels; supports multi-frame mask/box/click prompts |
| Object detection | `rtdetrv2` | lyuwenyu/RT-DETR (RT-DETRv2-R50: PResNet-50-vd + HybridEncoder + 6-layer decoder) | `convolution_int8` (HMX `sat.ub`), `gemm_w8a8`, VTCM-resident uint8 memory, batched 1–6 images |
| Object detection | `rtmdet` | open-mmlab/mmdetection (`rtmdet_m_640-8xb32_coco-person`: CSPNeXt-m + CSPNeXtPAFPN + SepBNHead) | Shared `dsp/models/modules/cspnext` (HMX `sat.ub`, zero-spill `vrmpy` 5×5 DW, sorted `vlut32` SiLU), batched 1–8 images |
| Whole-body pose | `rtmpose` | open-mmlab/mmpose (`rtmpose-l_8xb32-270e_coco-wholebody-384x288`: CSPNeXt-l + RTMCCHead 133 kpts) | Shared `dsp/models/modules/cspnext`, VTCM-resident `RTMCCHead` (7×7 conv, W8A8 GAU + SimCC), batched 1–16 crops |
| Vision-language (VLM) | `cosmos3_edge` | nvidia/Cosmos3-Edge (reasoner: vision encoder + projector + 28-layer LLM) | `vision_transformer`, `gemm_w8a8`, `gemv` (int8 & 4-bit decode weights) |

### Host-side Python package (`benzene/python/benzene`)

- **Shared infrastructure**: weight-stream packers (`benzene.kernels`), `.hexmodel` / `.tab` model file writer (`benzene.model_file`), SSH/rsync/FastRPC board wrapper (`benzene.board`, reading `config/board.env`), and quantization utilities (`benzene.quantization`).
- **Per-model pipeline (`benzene.models.<model>`)**:
  - `prepare_data` (in `vggt`, `anysplat`, `horizonstream`, `abot_recon`, `sam2`, `cosmos3_edge`, and `lightglue` for the matchers) builds cached evaluation/calibration inputs from `work/datasets`.
  - `calibrate` and `evaluate` run quantization recipes and accuracy tables on the host GPU (`cosmos3_edge.capture_activations` captures stage references; `loma.dinov2_quantization` handles LoMa's DINOv2 recipes).
  - `export_hexmodel` packs quantized weights into `.hexmodel` + `.tab`.
  - `prepare_bundle` builds binary input bundles for the board.
  - `checks` pushes bundles/models to the board, runs `benzene`, and verifies numerical accuracy against PyTorch (`end_to_end`, plus `sam2.checks.prompt_frames` and `cosmos3_edge.checks.{vision,llm_prefill,llm_decode,generate}`).

Each model stores its working artifacts under `work/<model>`; shared raw datasets live under `work/datasets`.

```bash
export PYTHONPATH=$PWD/benzene/python
PY=/opt/torch/venv-models/bin/python
$PY -m benzene.models.vggt.evaluate table
$PY -m benzene.models.superpoint_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2
$PY -m benzene.models.xfeat_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2
```

## Measurements on the board

Measured on the Arduino VENTUNO Q's Hexagon v75 cDSP (`1498 MHz`, 4 HVX 128 B contexts, 1 HMX, 8 MiB VTCM) using the default release build (`BENZENE_MEASUREMENT=OFF`).

- **Timing**: host-measured FastRPC call wall times (excluding model file load).
  - **Keypoint matchers**: extractor time is the median over images leaving out the first image (warm-up); matcher time is the range over the 3 evaluation pairs (TUM RGB-D).
  - **LoMa**: means over the 3 pairs, leaving out the first image and pair (from `benzene loma` directly).
  - **RoMa v2**: means of the second run of each of the 3 pairs in a session (`--light --repeat 2`; the first run allocates workspaces). Accuracy is over all 180 evaluation pairs, pose AUC from the median pose error over 5 RANSAC seeds.
  - **VGGT-1B**: medians (time) and means (accuracy) over the 3 check samples (`--samples 0 1 2`).
  - **AnySplat**: medians (time) and means (accuracy) over 24 evaluation samples (`--samples 0-23`).
  - **HorizonStream / ABot-Recon**: medians (time) and means (accuracy) over the 10 evaluation streams (`--samples 0-9`).
  - **SAM 2.1**: per-call medians over the 30 DAVIS 2017 val videos (1999 frames); accuracy over all 30 videos.
  - **RT-DETRv2-R50**: steady-state per-image medians over 12 images (`--repeat 5`); accuracy over a 500-image evenly spaced COCO `val2017` subset (`--limit 500 --batch 2`).
  - **RTMDet-m / RTMPose-l**: steady-state per-image / per-crop medians over 15–16 samples (`--repeat 10`, zero-copy ION `rpcmem`); accuracy over 500 evenly spaced COCO `val2017` person images / COCO-WholeBody `val2017` crops (`--limit 500 --batch 5`).
  - **Cosmos3-Edge**: single check run for `vision`, `llm_prefill`, and `llm_decode`; medians over the 8 evaluation samples for `generate`.
- **Accuracy**: device outputs compared against the same quantized recipe in PyTorch, unless another reference (`fp32` or `BF16`) is noted.

| Model (recipe) | Input | Wall time (FastRPC) | Device vs PyTorch / reference |
|---|---|---|---|
| SuperPoint + LightGlue (`dev+fp16`) | 480×640, up to 1024 keypoints | SuperPoint 7.4 ms; LightGlue 22–24 ms, adaptive 13–15 ms | keypoints at same pixels, scores & descriptors equal to rounding; matches: precision 98.9%, recall 99.1% (adaptive 99.4%, 99.1%) |
| XFeat + LighterGlue (`dev+fp16`) | 480×640, 1024 keypoints | XFeat 3.3 ms; LighterGlue 7.5–8.5 ms, adaptive 5.6–6.6 ms | keypoints at same pixels, scores & descriptors equal to rounding; matches: precision 98.3%, recall 98.5% (adaptive 97.9%, 98.0%) |
| ALIKED + LightGlue (`dev+fp16`) | 480×640, up to 1024 keypoints | ALIKED 22.1 ms; LightGlue 12–18 ms, adaptive 7.5–12.3 ms | keypoints, scores & descriptors bit for bit; matches: precision 99.0%, recall 99.2% (adaptive 99.2%, 99.2%) |
| LoMa (`dev+w8a8+fp16`) | detector 1024×768, descriptor 644×476 | 387 ms per image, matcher 145 ms, 0.92 s per pair | keypoints and probabilities bit for bit; matches: precision 98.4%, recall 97.9% |
| RoMa v2 (`w8a8_dev`) | 640×640 pairs, one direction, no high-res pass | 0.73 s per pair: DINOv3 134 ms/img, matcher & DPT 241 ms, VGG 20 ms/img, refiners 177 ms | fine features & refiners bit for bit (from device's coarse warp); coarse warp 0.09 px at 1/4; vs fp32 (180 pairs): warp 0.47 px on confident pixels, 6.3% > 1 px; pose AUC@5/10/20 48.7/64.4/78.1 (fp32 48.7/65.0/78.7) |
| VGGT-1B (`w8a8_tfc`) | 8 frames 392×518 (8328 tokens) | transformer 3.94 s, heads 1.26 s (camera 0.04, depth 0.62, points 0.60) | vs fp32: depth 0.37%, points 0.84%, rotation 0.08°; pose AUC@30 0.916 (fp32 0.917) |
| AnySplat (`w8a8_tfc`) | 8 frames 448×448 (8232 tokens) | transformer 3.88 s, heads 1.43 s (camera 0.04, depth 0.60, Gaussians 0.79) | vs fp32: renders PSNR 25.6 dB, depth 0.62%, rotation 0.35°; vs held-out views PSNR 14.4 dB (fp32 14.5) |
| HorizonStream (`w8a8_tfc`) | 52-frame streams 378×518 (1320 tokens/frame) | first chunk (10 frames) 7.47 s; per later frame 0.94 s, heads 0.11 s (camera 0.04, depth 0.07) | vs fp32: depth 0.34%, metric scale 0.20%, trajectory rotation 0.23°, translation 0.42%; ATE 0.020 m (fp32 0.019) |
| ABot-Recon (`w8a8_th`) | 52-frame streams 280×504 (725 tokens/frame) | per frame 331 ms, heads 60 ms (camera 22, points 38) | vs fp32: depth 0.31%, trajectory rotation 0.17°, translation 0.43%; ATE 0.026 m (fp32 0.025) |
| SAM 2.1 Hiera-S (`fp16`) | 30 videos (1999 frames, 1–5 objects), 1024×1024 | image encoder 155 ms/frame; per object & frame 200 ms (memory attn 161, mask dec 15, memory enc 24) | vs fp32: masks IoU 0.999; J&F 0.895 from first-frame masks, 0.848 from boxes (fp32 0.895, 0.848) |
| RT-DETRv2-R50 (`static_int8+w8a8`) | 640×640 RGB uint8 (batch 1–6) | 14.2 ms/img (`b=1`, 70.4 FPS), 13.0 ms/img (`b=2`, 76.7 FPS), 12.5 ms/img (`b=6`, 80.0 FPS) | COCO `val2017` (500 imgs, `b=2`): AP 55.58, AP50 73.75, AP75 60.46 (fp32: 55.94, 74.28, 60.23) |
| RTMDet-m (`static_int8+vlut32`) | 640×640 RGB uint8 (batch 1–8) | 9.08 ms/img (`b=1`, 110.2 FPS), 7.80 ms/img (`b=5`, 128.1 FPS), 7.63 ms/img (`b=8`, 131.0 FPS) | COCO-Person `val2017` (500 imgs, `b=5`): AP 64.01, AP50 85.26, AP75 71.08 (fp32: AP 64.37); `b=5` vs `b=1` bit-exact |
| RTMPose-l (`static_int8+vlut32+w8a8`) | 384×288 RGB uint8 (batch 1–16) | 4.53 ms/crop (`b=1`, 220.8 FPS), 3.16 ms/crop (`b=5`, 316.7 FPS), 2.82 ms/crop (`b=16`, 354.7 FPS) | COCO-WholeBody `val2017` (500 crops, `b=5`): Whole 63.65, Body 72.66, Foot 71.65, Face 87.34, Hand 53.20 (fp32: Whole 64.44); `b=5` vs `b=1` bit-exact |
| Cosmos3-Edge vision (`w8a8_sq05s_gptq`) | 8 images, 9600 patches | 1.24 s | relative RMS error 6.5%; vs fp32 6.4% (PyTorch 6.8%) |
| Cosmos3-Edge LLM prefill | 1024 tokens | 273 ms | relative RMS error 6.4%; vs fp32 7.1% (PyTorch 6.9%) |
| Cosmos3-Edge LLM decode | 5 tokens after a 2490-token video prompt | 47.8 ms/token; 4-bit decode weights 32.8 ms/token | vs BF16: KL 0.0057, top-1 100% (PyTorch 0.012, 83%); 4-bit KL 0.041, top-1 67% |
| Cosmos3-Edge answers (`generate`) | 8 samples, 1 image each, 293–337 prompt tokens | vision 0.19 s, prefill 0.10 s, 43.8 ms/token (4-bit: 25.8 ms/token; prefill + 4-bit load wait 0.20 s) | 0 of 8 answers identical, 18% common prefix, first-token KL 0.087 (4-bit: 1 of 8, 30%, 0.085) |

### Check commands

Run with `PYTHONPATH=$PWD/benzene/python` and `PY=/opt/torch/venv-models/bin/python` (RT-DETRv2, RTMDet, and RTMPose expect COCO `val2017` in `work/datasets/coco`—plus `coco_wholebody_val_v1.0.json` for RTMPose—and checkpoints in `work/{rtdetrv2,rtmdet,rtmpose}/weights/`; Cosmos3-Edge checks expect its exported `.hexmodel`, `.tab`, and `embed_tokens.f16` in `~/cosmos3_edge` on the board):

```bash
$PY -m benzene.models.superpoint_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2      # and with --adaptive
$PY -m benzene.models.xfeat_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2           # and with --adaptive
$PY -m benzene.models.aliked_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2          # and with --adaptive
$PY -m benzene.models.loma.checks.end_to_end --pairs 0 1 2                               # accuracy (raw timings: ./benzene loma ...)
$PY -m benzene.models.romav2.checks.end_to_end --pairs 0 1 2 --repeat 2                  # stage checks (--light for inference timing)
$PY -m benzene.models.romav2.checks.end_to_end --all --light --save device_w8a8_dev      # accuracy over all 180 pairs
$PY -m benzene.models.vggt.checks.end_to_end w8a8_tfc --samples 0 1 2
$PY -m benzene.models.anysplat.checks.end_to_end w8a8_tfc --samples 0-23
$PY -m benzene.models.horizonstream.checks.end_to_end w8a8_tfc --samples 0-9
$PY -m benzene.models.abot_recon.checks.end_to_end w8a8_th --samples 0-9
$PY -m benzene.models.sam2.checks.end_to_end --samples 0-29
$PY -m benzene.models.rtdetrv2.checks.end_to_end --limit 500 --batch 2                   # COCO AP (--limit 12 --batch 6 --repeat 5 --no-coco for throughput)
$PY -m benzene.models.rtmdet.checks.end_to_end --limit 500 --batch 5                     # COCO-Person AP (batch 1..8)
$PY -m benzene.models.rtmpose.checks.end_to_end --limit 500 --batch 5                    # COCO-WholeBody AP (batch 1..16)
$PY -m benzene.models.cosmos3_edge.checks.vision w8a8_sq05s_gptq
$PY -m benzene.models.cosmos3_edge.checks.llm_prefill w8a8_sq05s_gptq --tokens 1024
$PY -m benzene.models.cosmos3_edge.checks.llm_decode w8a8_sq05s_gptq                     # and with --dec4 dev_w8a8_q4hs
$PY -m benzene.models.cosmos3_edge.checks.generate device w8a8_sq05s_gptq --samples 0-7  # and with --dec4 dev_w8a8_q4hs
```

## On-DSP profiling and performance notes

When built with `BENZENE_MEASUREMENT=ON`, the DSP library records per-node wall time (QTimer), active processor cycles (`pcycles`), and up to 8 hardware PMU counters per run for any `schedule::Graph` node path, keeping profiling buffers in `.bss` so DSP heap layout is not perturbed:

```bash
# List graph node paths executed by a command
./benzene --names <command> <arguments...>

# Measure selected graph node paths (one path per line in selections.txt; supports `call` and `[*]` wildcards)
./benzene --measure selections.txt <command> <arguments...>

# Also collect hardware PMU events (8 hex event IDs per line in events.txt; cycles across sets per run)
./benzene --measure selections.txt --events events.txt <command> <arguments...>
```

For an in-depth empirical reference on Hexagon v75 (QCS8275) L2 cache geometry, VTCM/DDR placement, UDMA contention, TLB/page-crossing replays, HVX register spills, `hexagon-clang` LTO behavior, FastRPC heap expansion, and a PMU event/diagnostic catalog, see [docs/dsp-performance-notes.md](docs/dsp-performance-notes.md).

## Host GPU (AMD / ROCm)

The development PC's AMD GPUs are exposed in the container through PyTorch for ROCm for host-side tasks (float references, calibration, quantization, and accuracy checks).

```bash
scripts/gpu-check.sh                                        # device access + matmul check on every GPU vs CPU
torch-env                                                   # activate the models' venv
python -c 'import torch; print(torch.cuda.device_count())'  # ROCm uses the torch.cuda API ("cuda:0", ...)
```

- The host requires the `amdgpu` kernel driver (verified: ROCm 7.2.2, 2× RX 9060 XT / `gfx1200`, 16 GiB each). PyTorch wheels bundle the ROCm user-space libraries, so ROCm does not need to be installed in the container.
- PyTorch is installed from the `rocm7.2` wheel index (`download.pytorch.org/whl/rocm7.2`, configured in `scripts/install-venv.sh`); keep it aligned with the host's ROCm version. The venv has no `pip`—update `benzene/python/requirements*.txt` and re-run `scripts/install-venv.sh`.
- GPU device nodes (`/dev/kfd`, `/dev/dri/renderD*`) come from the `/dev` bind mount and keep host GIDs (e.g. `render` = 110 on the host). The local feature `.devcontainer/host-gpu` adds `vscode` to those groups by GID on every container start.
- CUDA-only packages (such as CUDA builds of `flash-attn`) do not work; use ROCm builds or PyTorch's SDPA attention.

## Container notes

- `--network=host` plus the avahi socket mount lets the container resolve `*.local` hostnames. Remove the avahi mount line in `.devcontainer/devcontainer.json` if the host has no `avahi-daemon`.
- `--privileged` plus the `/dev` bind mount grants access to the host's GPUs.
- The host's `~/.ssh` is mounted read-only and copied to `~/.ssh` by `post-create.sh`.
- Docker uses the host's daemon (docker-outside-of-docker). Bind-mount sources in `docker run -v` / `--mount` are resolved on the host, so `benzene/build.sh` uses `LOCAL_WORKSPACE_FOLDER` (`remoteEnv`).

## License

MIT ([LICENSE](LICENSE)). Upstream model sources, weights, and datasets fetched into `work/` by `scripts/download-inputs.sh` are not part of this repository and remain under their respective licenses.
