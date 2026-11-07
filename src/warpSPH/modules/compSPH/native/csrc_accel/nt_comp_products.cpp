#include "nt_comp_products.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::comp {
Tensors prepare(const OptionalTensors&,const OptionalTensors&,const std::vector<double>&,const std::vector<int64_t>&,int64_t,int64_t,int64_t,int64_t,int64_t,bool,bool,bool,bool,Buffers&);
void products_gpu(const Tensors&,const ForceBuffers&,int,int,int);
OptionalTensors products(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,bool heating,bool retain,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(fields.size()==ForceFields&&bars.size()==4&&directions.size()==ForceSlots&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<ForceSlots),"invalid CompSPH force product layout");
 OptionalTensors base(fields.begin(),fields.begin()+FIELDS);ForceBuffers b{};auto t=prepare(geometry,base,params,flags,kernel,support,direction,0,0,heating,retain,false,false,b.primal);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1),pairs=retain?t[NEIGHBORS].numel():1;
 b.product=int(product);b.mask=mask;b.deterministic=deterministic;
 for(int k=0;k<2;++k){STD_TORCH_CHECK(fields[FIELDS+k].has_value(),"CompSPH force energies are required");vector(*fields[FIELDS+k],x,x.scalar_type(),k==0?n:nr,"CompSPH energies");b.energies.push_back(*fields[FIELDS+k]);}
 for(int k=0;k<4;++k){b.bars.push_back(bars[k]?*bars[k]:Tensor{});if(bars[k]){tensor(*bars[k],x,x.scalar_type(),"CompSPH force cotangent");const int rank=k==3?1:2;STD_TORCH_CHECK(bars[k]->dim()==rank&&bars[k]->size(0)==((k==1||k==2)?pairs:n)&&(rank==1||bars[k]->size(1)==D),"invalid CompSPH force cotangent shape");}}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());flat.insert(flat.end(),b.energies.begin(),b.energies.end());OptionalTensors result;
 for(int k=0;k<ForceSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"CompSPH force products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"CompSPH force direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid CompSPH force direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.primal.outputs={stable::new_zeros(x,{n,D}),product==0?stable::new_empty(x,{pairs,D}):stable::new_zeros(x,{pairs,D}),product==0?stable::new_empty(x,{pairs,D}):stable::new_zeros(x,{pairs,D}),stable::new_zeros(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 products_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(ForceRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.primal.outputs[0],b.primal.outputs[1],b.primal.outputs[2],b.primal.outputs[3]};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("comp_force_products(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, bool heating, bool retain, Tensor?[] bars, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("comp_force_products",TORCH_BOX(&products));}
}
