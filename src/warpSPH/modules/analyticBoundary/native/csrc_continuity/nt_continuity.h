#pragma once
#include "torch/types.h"
namespace sph_native::frontend::wall_continuity {
OptionalTensors cuda_products(const Tensors&,const std::optional<Tensor>&,const OptionalTensors&,int64_t,int,int,int);
}
