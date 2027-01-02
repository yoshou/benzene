#pragma once

namespace benzene::host {

int run_superpoint_lightglue(int argc, char ** argv);
int run_xfeat_lightglue(int argc, char ** argv);
int run_aliked_lightglue(int argc, char ** argv);
int run_loma(int argc, char ** argv);
int run_romav2(int argc, char ** argv);
int run_rtdetrv2(int argc, char ** argv);
int run_rtmdet(int argc, char ** argv);
int run_rtmpose(int argc, char ** argv);
int run_yolo11m_seg(int argc, char ** argv);
int run_vggt(int argc, char ** argv);
int run_anysplat(int argc, char ** argv);
int run_horizonstream(int argc, char ** argv);
int run_abot_recon(int argc, char ** argv);
int run_sam2(int argc, char ** argv);
int run_cosmos3_edge_llm_prefill(int argc, char ** argv);
int run_cosmos3_edge_llm_decode(int argc, char ** argv);
int run_cosmos3_edge_vision(int argc, char ** argv);
int run_cosmos3_edge_generate(int argc, char ** argv);

}
