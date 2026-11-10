#pragma once
#include "execution/dispatch.h"
#include "torch/validation.h"
#include <algorithm>
namespace sph_native::frontend {
// Accumulate in working precision, combine true input aliases, then round each
// unique input cotangent once. One pointwise native launch avoids a cast kernel
// per tensor. Alias labels come from Tensor identity, never shared storage.
template<int Slots>struct GradientCastRow {
 const double* input[Slots]={};float* output[Slots]={};int64_t lengths[Slots]={};int next[Slots]={};
 SPH_HD void operator()(int64_t at)const{for(int k=0;k<Slots;++k)if(output[k]&&at<lengths[k]){
  double value=input[k][at];for(int j=next[k];j>=0;j=next[j])value+=input[j][at];output[k][at]=float(value);
 }}
};
template<int Slots,class Launch>OptionalTensors cast_gradients(const Tensors& work,const Tensors& flat,const std::vector<int64_t>& aliases,const Launch& launch){
 STD_TORCH_CHECK(aliases.empty()||aliases.size()==Slots,"Invalid gradient alias layout");
 GradientCastRow<Slots> row{};OptionalTensors result;int root[Slots];int64_t n=0;
 for(int k=0;k<Slots;++k){root[k]=k;row.next[k]=-1;result.push_back(std::nullopt);if(!work[k].defined())continue;
  row.input[k]=work[k].const_data_ptr<double>();row.lengths[k]=work[k].numel();
  if(!aliases.empty())for(int j=0;j<k;++j)if(work[j].defined()&&aliases[j]==aliases[k]){
   STD_TORCH_CHECK(flat[k].sizes()==flat[j].sizes(),"Gradient aliases have different shapes");root[k]=root[j];break;}
 }
 for(int k=0;k<Slots;++k)if(work[k].defined()){
  if(root[k]!=k){int tail=root[k];while(row.next[tail]>=0)tail=row.next[tail];row.next[tail]=k;continue;}
  Tensor output=stable::new_empty(flat[k],flat[k].sizes());result[k]=output;row.output[k]=output.mutable_data_ptr<float>();n=std::max(n,row.lengths[k]);
 }
 launch(n,row);return result;
}
}
