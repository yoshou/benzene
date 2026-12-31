#pragma once

#include <cstdint>
#include <vector>

#include "host/files.h"

namespace benzene::host {

struct TensorRecord {
    char name[48];
    uint64_t offset;
    uint64_t bytes;
    uint32_t kind;
    uint32_t part_count;
    uint32_t parts[24];
    uint32_t dimensions;
    uint32_t shape[4];
    uint32_t aux;
};
static_assert(sizeof(TensorRecord) == 192);

class ModelTable {
  public:
    bool load(const char * path);

    const TensorRecord * find(const char * name) const;
    const TensorRecord * find(const char * prefix, int index) const;
    void tensor_range(uint64_t * begin, uint64_t * end) const;

  private:
    std::vector<TensorRecord> records_;
};

bool load_table_of_model(const char * model, ModelTable * table);

MallocBuffer<float> read_f32_tensor(const char * model, const TensorRecord & record);

const TensorRecord * find_layer(const ModelTable & table, const char * name, int parts);

struct WeightRange {
    const char * model = nullptr;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint8_t * buffer = nullptr;
};

bool add_range(const char * model, uint64_t offset, uint64_t bytes, int maximum, std::vector<WeightRange> * ranges);

bool append_blob_reference(const ModelTable & table, const char * name, int parts, std::vector<WeightRange> * ranges,
                           int32_t * reference);

bool allocate_range(WeightRange * range);
bool read_range(const WeightRange & range);

constexpr int kMaximumLayers = 64;

int plan_layer_groups(const ModelTable & table, const char * prefix, int part_count, int per_group, int first_slot,
                      uint64_t end, const char * model, int32_t * references, std::vector<WeightRange> * ranges);

int layer_references(const ModelTable & table, const char * prefix, int slot, uint64_t base, int part_count,
                     int32_t * references);

bool load_ranges(WeightRange * ranges, int count, int first_slot);

void print_model_load(uint64_t bytes, int buffers, double microseconds);

}
