#include "nt_surface_cover.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::surface {
void cover_gpu(const Tensors&,const CoverBuffers&,int,int,int);
OptionalTensors cover(const OptionalTensors& geometry,int64_t kernel,int64_t support,int64_t direction,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&directions.size()==OUTPUT&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<OUTPUT),"invalid surface cover product layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);
 CoverBuffers b{};b.grid=grid;b.width=width;b.radius=int(radius);b.product=int(product);b.row_start=row_start;b.mask=mask;b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};
 if(bar){tensor(*bar,x,x.scalar_type(),"cover cotangent");STD_TORCH_CHECK(bar->sizes()==x.sizes(),"invalid cover cotangent shape");}
 OptionalTensors result;for(int k=0;k<OUTPUT;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(t[k].defined()&&t[k].scalar_type()==x.scalar_type(),"cover products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"cover direction");STD_TORCH_CHECK(directions[k]->sizes()==t[k].sizes(),"invalid cover direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(t[k],t[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.out=stable::new_zeros(x,{n,D});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 cover_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(CoverRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.out};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("surface_cover_products(Tensor?[] geometry, int kernel, int support, int direction, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("surface_cover_products",TORCH_BOX(&cover));}
}
