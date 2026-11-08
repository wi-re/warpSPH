#include "nt_wall_gradient.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::wall_gradient {
void wall_gradient_gpu(const Tensors&,const Buffers&,int,int,int);
OptionalTensors wall_gradient(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t support,int64_t direction,double normalization,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==Fields&&directions.size()==Slots&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<Slots),"invalid wall gradient layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 Buffers b{};for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});b.grid=grid;b.normalization=normalization;b.row_start=row_start;b.width=width;b.radius=int(radius);b.product=int(product);b.mask=mask;b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};
 tensor(b.fields[0],x,x.scalar_type(),"rest volumes");STD_TORCH_CHECK(b.fields[0].dim()==1&&b.fields[0].size(0)>=nr,"invalid global rest-volume shape");
 if(bar){tensor(*bar,x,x.scalar_type(),"wall gradient cotangent");STD_TORCH_CHECK(bar->sizes().vec()==std::vector<int64_t>({n,D}),"invalid wall gradient cotangent shape");}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.fields.begin(),b.fields.end());OptionalTensors result;
 for(int k=0;k<Slots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"wall gradient products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"wall gradient direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid wall gradient direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.out=stable::new_zeros(x,{n,D});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 wall_gradient_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);
 return product==1?result:OptionalTensors{b.out};
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("iisph_wall_gradient_products(Tensor?[] geometry, Tensor?[] fields, int kernel, int support, int direction,  float normalization, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("iisph_wall_gradient_products",TORCH_BOX(&wall_gradient));}
}
