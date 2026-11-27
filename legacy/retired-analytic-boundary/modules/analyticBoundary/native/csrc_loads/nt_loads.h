#pragma once
#include "torch/types.h"
namespace sph_native::frontend::wall_loads {
Tensor cuda_loads(const Tensors&, int dimension, int threads, int work_per_tile, bool tiled);
OptionalTensors cuda_products(const Tensors&, const std::optional<Tensor>&,
    const OptionalTensors&, int64_t mask, int mode, int dimension,
    int threads, int work_per_tile, bool tiled);
}
