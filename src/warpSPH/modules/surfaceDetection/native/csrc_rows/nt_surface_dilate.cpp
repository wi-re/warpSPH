#include "nt_surface_dilate.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::surface {
void dilate_gpu(const Tensors&,const DilateBuffers&,int,int,int);
OptionalTensors dilate(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t support,int64_t direction,double normalization,bool use_volume,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==4&&directions.size()==DilateSlots&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<DilateSlots),"invalid surface dilation layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 DilateBuffers b{};for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});b.grid=grid;b.normalization=normalization;b.use_volume=use_volume;b.row_start=row_start;b.width=width;b.radius=int(radius);b.product=int(product);b.mask=mask;b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};
 for(int k=0;k<4;++k)if(b.fields[k].defined()){tensor(b.fields[k],x,x.scalar_type(),"surface dilation field");STD_TORCH_CHECK(b.fields[k].dim()==(k==1?2:1)&&b.fields[k].size(0)==(k<2?n:nr)&&(k!=1||b.fields[k].size(1)==D),"invalid surface dilation field shape");}
 STD_TORCH_CHECK(b.fields[2].defined()&&(!b.fields[0].defined()||b.fields[1].defined()),"incomplete surface dilation fields");
 if(bar)vector(*bar,x,x.scalar_type(),n,"surface dilation cotangent");
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.fields.begin(),b.fields.end());OptionalTensors result;
 for(int k=0;k<DilateSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"surface dilation products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"surface dilation direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid surface dilation direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.out=stable::new_zeros(x,{n});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 dilate_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(DilateRows{b},t,support,direction,6,CpuLauncher{},kernel);
 return product==1?result:OptionalTensors{b.out};
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("surface_dilate_products(Tensor?[] geometry, Tensor?[] fields, int kernel, int support, int direction, float normalization, bool use_volume, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("surface_dilate_products",TORCH_BOX(&dilate));}
}
