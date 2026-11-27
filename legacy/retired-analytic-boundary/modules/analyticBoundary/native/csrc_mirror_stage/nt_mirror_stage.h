#pragma once
#include "torch/types.h"
namespace sph_native::frontend::mirror_stage {
OptionalTensors cuda_products(const Tensors&,const OptionalTensors&,const OptionalTensors&,const std::vector<int64_t>&,int,bool,int,int);
}
