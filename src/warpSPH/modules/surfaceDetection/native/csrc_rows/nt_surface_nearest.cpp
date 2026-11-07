#include "nt_surface_nearest.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::surface {
void nearest_gpu(const Tensors&,const NearestBuffers&,int,int,int);
OptionalTensors nearest(const OptionalTensors& geometry,const Tensors& fields,int64_t kernel,int64_t support,int64_t direction,int64_t row_start,const Tensors& grid,double width,int64_t radius,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==4&&directions.size()==NearestSlots&&bars.size()==2&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<NearestSlots),"invalid nearest surface product layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 NearestBuffers b{};b.fields=fields;b.grid=grid;b.width=width;b.radius=int(radius);b.product=int(product);b.row_start=row_start;b.mask=mask;b.deterministic=deterministic;
 for(int k=0;k<4;++k){tensor(fields[k],x,x.scalar_type(),"nearest surface field");STD_TORCH_CHECK(fields[k].dim()==(k<2?1:2)&&fields[k].size(0)==(k%2==0?n:nr)&&(k<2||fields[k].size(1)==D),"invalid nearest surface field shape");}
 for(int k=0;k<2;++k){b.bars.push_back(bars[k]?*bars[k]:Tensor{});if(bars[k]){tensor(*bars[k],x,x.scalar_type(),"nearest cotangent");STD_TORCH_CHECK(bars[k]->dim()==(k==0?1:2)&&bars[k]->size(0)==n&&(k==0||bars[k]->size(1)==D),"invalid nearest cotangent shape");}}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),fields.begin(),fields.end());OptionalTensors result;
 for(int k=0;k<NearestSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"nearest products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"nearest direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid nearest direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 b.outputs={Tensor{},Tensor{}};if(product!=1)b.outputs={stable::new_zeros(x,{n}),stable::new_zeros(x,{n,D})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 nearest_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(NearestRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.outputs[0],b.outputs[1]};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("surface_nearest_products(Tensor?[] geometry, Tensor[] fields, int kernel, int support, int direction, int row_start, Tensor[] grid, float width, int radius, Tensor?[] bars, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("surface_nearest_products",TORCH_BOX(&nearest));}
}
