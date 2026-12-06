#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace benzene::host {

struct MeasurementOptions {
    const char * selections = nullptr;
    const char * events = nullptr;
    bool names = false;
};

struct MeasurementRequest {
    bool armed = false;
    bool names = false;
    std::vector<std::string> selections;
    std::vector<uint32_t> events;
};

bool start_measurement(const MeasurementOptions & options, MeasurementRequest * request);

bool finish_measurement(const MeasurementRequest & request);

}
