cmake_minimum_required(VERSION 3.22.2)
project(benzene-dsp C CXX ASM)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_BINARY_DIR})

# (no source file directly in this directory: the SDK's cmake helpers treat top-level C++ files as a request to
# package libc++ with the skel)
if(NOT DEFINED BENZENE_MEASUREMENT)
    message(FATAL_ERROR "BENZENE_MEASUREMENT is ON or OFF")
endif()
set(RUNTIME_SOURCES
    runtime/session.cpp
    runtime/thread_pool.cpp)
if(BENZENE_MEASUREMENT)
    list(APPEND RUNTIME_SOURCES runtime/measurement.cpp)
endif()
set(SCALAR_SOURCES
    scalar/bilinear.cpp)
set(VECTOR_SOURCES
    vector/gelu_table.cpp
    vector/quantization.cpp)
set(MODEL_SOURCES
    models/abot_recon/camera_head.cpp
    models/abot_recon/decoder.cpp
    models/abot_recon/point_head.cpp
    models/aliked/aliked.cpp
    models/anysplat/anysplat.cpp
    models/cosmos3_edge/decode_step.cpp
    models/cosmos3_edge/kv_cache.cpp
    models/cosmos3_edge/prefill.cpp
    models/cosmos3_edge/vision_encoder.cpp
    models/horizonstream/aggregator.cpp
    models/horizonstream/camera_head.cpp
    models/horizonstream/dpt_head.cpp
    models/horizonstream/metric_scale.cpp
    models/lightglue/layer_norm_gelu.cpp
    models/lightglue/lightglue.cpp
    models/loma/descriptor.cpp
    models/loma/detector.cpp
    models/loma/loma.cpp
    models/modules/camera_head.cpp
    models/modules/cell_heatmap.cpp
    models/modules/dpt_head.cpp
    models/modules/dpt_head/prediction.cpp
    models/modules/dpt_head/prediction_w8a8.cpp
    models/modules/feature_slots.cpp
    models/modules/vision_transformer.cpp
    models/romav2/features.cpp
    models/romav2/fine.cpp
    models/romav2/match.cpp
    models/romav2/refine.cpp
    models/rtdetrv2/backbone_aifi.cpp
    models/rtdetrv2/backbone_early.cpp
    models/rtdetrv2/decoder.cpp
    models/rtdetrv2/encoder_pan.cpp
    models/rtdetrv2/rtdetrv2.cpp
    models/rtmdet/backbone.cpp
    models/rtmdet/neck_head.cpp
    models/rtmdet/rtmdet.cpp
    models/rtmpose/rtmpose.cpp
    models/sam2/image_encoder.cpp
    models/sam2/mask_decoder.cpp
    models/sam2/memory_attention.cpp
    models/sam2/memory_encoder.cpp
    models/superpoint/superpoint.cpp
    models/vggt/aggregator.cpp
    models/vggt/camera_head.cpp
    models/vggt/dpt_head.cpp
    models/xfeat/xfeat.cpp
    models/yolo11m_seg/backbone.cpp
    models/yolo11m_seg/neck_head.cpp
    models/yolo11m_seg/yolo11m_seg.cpp)
set(RPC_SOURCES
    rpc/abot_recon_calls.cpp
    rpc/anysplat_calls.cpp
    rpc/cosmos3_edge_calls.cpp
    rpc/extractor_calls.cpp
    rpc/horizonstream_calls.cpp
    rpc/lightglue_calls.cpp
    rpc/loma_calls.cpp
    rpc/measurement_calls.cpp
    rpc/romav2_calls.cpp
    rpc/rtdetrv2_calls.cpp
    rpc/rtmdet_calls.cpp
    rpc/rtmpose_calls.cpp
    rpc/sam2_calls.cpp
    rpc/session_calls.cpp
    rpc/vggt_calls.cpp
    rpc/yolo11m_seg_calls.cpp)

set(SKEL benzene_skel)
add_library(${SKEL} SHARED ${RUNTIME_SOURCES} ${SCALAR_SOURCES} ${VECTOR_SOURCES} ${MODEL_SOURCES} ${RPC_SOURCES}
            ${CMAKE_CURRENT_BINARY_DIR}/benzene_skel.c)
target_compile_definitions(${SKEL} PRIVATE NDEBUG=1 BENZENE_MEASUREMENT=$<BOOL:${BENZENE_MEASUREMENT}>)
# the kernels use the IEEE sf / hf HVX instructions (v75 executes them; without the flag the backend cannot select them)
target_compile_options(${SKEL} PRIVATE -mhvx-ieee-fp)
# C++ without the parts that need the C++ runtime library, which the DSP process does not load: no exceptions, RTTI,
# guarded statics or exit-time destructors (static objects that own memory release it explicitly at session close);
# no operator new either - heap memory comes from malloc / memalign (dsp/runtime/heap.h)
target_compile_options(${SKEL} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++23 -fvisibility=hidden -fvisibility-inlines-hidden -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-c++-static-destructors>)
# without LTO: LightGlue's LayerNorm + GELU loops keep the schedule their own file determines (inlined by LTO, their
# HVX interlocks and packets moved with the code around them)
set_source_files_properties(models/lightglue/layer_norm_gelu.cpp PROPERTIES COMPILE_OPTIONS -fno-lto)
build_idl(${CMAKE_CURRENT_SOURCE_DIR}/../benzene.idl ${SKEL})
install(TARGETS ${SKEL})
