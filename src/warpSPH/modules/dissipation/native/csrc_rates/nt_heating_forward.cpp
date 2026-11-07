#include "nt_heating_products.h"
#include "execution/cpu.h"
namespace sph_native::frontend::dissipation {
Tensors prepare(const OptionalTensors&,const OptionalTensors&,const std::vector<double>&,const std::vector<int64_t>&,int64_t,int64_t,int64_t,Buffers&,const Tensors&,double,int64_t);
void heating_gpu(const Tensors&,const ConductionBuffers&,int,int,int);
OptionalTensors heating(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& parameters,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,const Tensors& grid,double width,int64_t radius,double normalization,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 ConductionBuffers b{};auto t=prepare(geometry,fields,parameters,flags,kernel,support,direction,b.primal,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0);
 STD_TORCH_CHECK(b.primal.fields[QENERGY].defined()&&b.primal.fields[RENERGY].defined(),"heating energies are required");
 STD_TORCH_CHECK(b.primal.p.mode==1&&product>=0&&product<=2&&directions.size()==ConductionSlots&&mask>=0&&mask<(int64_t(1)<<ConductionSlots),"invalid heating product layout/mode");
 b.grid=grid;b.width=width;b.radius=int(radius);b.normalization=normalization;b.mask=mask;b.product=int(product);b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};if(bar){tensor(*bar,x,x.scalar_type(),"heating cotangent");const int rank=1;STD_TORCH_CHECK(bar->dim()==rank&&bar->size(0)==n&&(rank==1||bar->size(1)==x.size(1)),"invalid heating cotangent shape");}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<ConductionSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"heating product requires floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"heating direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid heating direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.primal.output=stable::new_zeros(x,{n});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 heating_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else{execute(HeatingRows{b},t,support,direction,6,CpuLauncher{},kernel);}
 if(product!=1)return {b.primal.output};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("heating_products(Tensor?[] geometry, Tensor?[] fields, float[] parameters, int[] flags, int kernel, int support, int direction, Tensor[] grid, float width, int radius, float normalization, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("heating_products",TORCH_BOX(&heating));}
}
