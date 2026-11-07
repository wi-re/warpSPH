#include "nt_raw_heating_products.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::comp {
Tensors prepare(const OptionalTensors&,const OptionalTensors&,const std::vector<double>&,const std::vector<int64_t>&,int64_t,int64_t,int64_t,int64_t,int64_t,bool,bool,bool,bool,Buffers&);
void raw_heating_gpu(const Tensors&,const RawHeatingBuffers&,int,int,int);
OptionalTensors raw_heating_products(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t lanes,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(fields.size()==RawHeatingFields&&bars.size()==1&&directions.size()==RawHeatingSlots&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<RawHeatingSlots),"invalid CompSPH raw heating product layout");
 OptionalTensors base(fields.begin(),fields.begin()+FIELDS);RawHeatingBuffers b{};auto t=prepare(geometry,base,params,flags,kernel,support,direction,2,0,true,false,false,false,b.primal);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 STD_TORCH_CHECK(lanes==1||lanes==2||lanes==4||lanes==8||lanes==16||lanes==32,"invalid CompSPH reference lane count");b.lanes=int(lanes);
 b.product=int(product);b.mask=mask;b.deterministic=deterministic;
 for(int k=0;k<2;++k){STD_TORCH_CHECK(fields[FIELDS+k].has_value(),"CompSPH raw heating energies are required");vector(*fields[FIELDS+k],x,x.scalar_type(),k==0?n:nr,"CompSPH energies");b.energies.push_back(*fields[FIELDS+k]);}
 b.bars.push_back(bars[0]?*bars[0]:Tensor{});if(bars[0])vector(*bars[0],x,x.scalar_type(),n,"CompSPH raw heating cotangent");
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());flat.insert(flat.end(),b.energies.begin(),b.energies.end());OptionalTensors result;
 for(int k=0;k<RawHeatingSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"CompSPH raw heating products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"CompSPH raw heating direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid CompSPH raw heating direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.primal.outputs={stable::new_zeros(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 raw_heating_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(RawHeatingRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.primal.outputs[0]};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("comp_raw_heating_products(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, int lanes, Tensor?[] bars, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("comp_raw_heating_products",TORCH_BOX(&raw_heating_products));}
}
