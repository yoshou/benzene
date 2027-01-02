#include <cstdio>
#include <cstring>
#include <vector>

#include "host/commands.h"
#include "host/fastrpc.h"
#include "host/measurement.h"

namespace {

using namespace benzene::host;

struct Command {
    const char * name;
    int (*run)(int argc, char ** argv);
};

const Command kCommands[] = {
    {"superpoint_lightglue", run_superpoint_lightglue},
    {"xfeat_lightglue", run_xfeat_lightglue},
    {"aliked_lightglue", run_aliked_lightglue},
    {"loma", run_loma},
    {"romav2", run_romav2},
    {"rtdetrv2", run_rtdetrv2},
    {"rtmdet", run_rtmdet},
    {"rtmpose", run_rtmpose},
    {"yolo11m_seg", run_yolo11m_seg},
    {"vggt", run_vggt},
    {"anysplat", run_anysplat},
    {"horizonstream", run_horizonstream},
    {"abot_recon", run_abot_recon},
    {"sam2", run_sam2},
    {"cosmos3_edge_llm_prefill", run_cosmos3_edge_llm_prefill},
    {"cosmos3_edge_llm_decode", run_cosmos3_edge_llm_decode},
    {"cosmos3_edge_vision", run_cosmos3_edge_vision},
    {"cosmos3_edge_generate", run_cosmos3_edge_generate},
};

const Command * find_command(const char * name) {
    for (const Command & command : kCommands) {
        if (strcmp(name, command.name) == 0) return &command;
    }
    return nullptr;
}

bool print_info() {
    uint32_t architecture;
    uint32_t vtcm_bytes;
    uint32_t hvx_units;
    uint32_t hmx_units;
    uint32_t pcycle_khz;
    if (!rpc_succeeded(benzene_info(session(), &architecture, &vtcm_bytes, &hvx_units, &hmx_units, &pcycle_khz),
                       "info")) {
        return false;
    }
    printf("arch v%u  vtcm %u KiB  hvx(128B) %u  hmx %u  pclk %.0f MHz\n", architecture, vtcm_bytes >> 10, hvx_units,
           hmx_units, pcycle_khz / 1000.0);
    return true;
}

int measurement_options(int argc, char ** argv, MeasurementOptions * options) {
    int at = 1;
    while (at < argc && argv[at][0] == '-') {
        if (strcmp(argv[at], "--names") == 0) {
            options->names = true;
            at++;
        } else if (strcmp(argv[at], "--measure") == 0 && at + 1 < argc) {
            options->selections = argv[at + 1];
            at += 2;
        } else if (strcmp(argv[at], "--events") == 0 && at + 1 < argc) {
            options->events = argv[at + 1];
            at += 2;
        } else {
            return -1;
        }
    }
    return at;
}

}

int main(int argc, char ** argv) {
    MeasurementOptions options;
    const int first = measurement_options(argc, argv, &options);
    const Command * command = first > 0 && first < argc ? find_command(argv[first]) : nullptr;
    if (command == nullptr) {
        fprintf(stderr,
                "usage: %s [--measure <selections file> [--events <events file>]] [--names] <command> <arguments>, "
                "the commands:",
                argv[0]);
        for (const Command & known : kCommands) fprintf(stderr, " %s", known.name);
        fprintf(stderr, "\n");
        return 1;
    }
    std::vector<char *> arguments{argv[0]};
    arguments.insert(arguments.end(), argv + first, argv + argc);
    const int count = static_cast<int>(arguments.size());
    arguments.push_back(nullptr);

    install_signal_guard();
    if (!open_session()) return 1;
    MeasurementRequest request;
    int status = print_info() && start_measurement(options, &request) ? command->run(count, arguments.data()) : 1;
    const bool measured = finish_measurement(request);
    close_session();
    fflush(stdout);
    if (status != 0) fprintf(stderr, "%s failed\n", command->name);
    if (!measured) {
        fprintf(stderr, "measurement failed\n");
        status = 1;
    }
    return status;
}
