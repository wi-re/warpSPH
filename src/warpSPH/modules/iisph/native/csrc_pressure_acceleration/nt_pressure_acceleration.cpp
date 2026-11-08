#include "nt_pressure_acceleration.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::pressure_acceleration {
void pressure_acceleration_gpu(const Tensors&,const Buffers&,int,int,int);
OptionalTensors pressure_acceleration(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t support,int64_t direction,double normalization,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==Fields&&directions.size()==Slots&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<Slots),"invalid pressure acceleration layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 Buffers b{};for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});b.grid=grid;b.normalization=normalization;b.row_start=row_start;b.width=width;b.radius=int(radius);b.product=int(product);b.mask=mask;b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};
 STD_TORCH_CHECK(n<=INT64_MAX-row_start,"projection global row range overflows");
 for(int k=0;k<Fields;++k){tensor(b.fields[k],x,x.scalar_type(),"pressure acceleration field");const bool vec=k==2||k==3;const auto length=k==0?nr:(k==1||k==5?std::max(nr,row_start+n):row_start+n);STD_TORCH_CHECK(b.fields[k].dim()==(vec?2:1)&&b.fields[k].size(0)>=length&&(!vec||b.fields[k].size(1)==D),"invalid global pressure acceleration field shape");}
 if(bar){tensor(*bar,x,x.scalar_type(),"pressure acceleration cotangent");STD_TORCH_CHECK(bar->dim()==2&&bar->size(0)==n&&bar->size(1)==D,"invalid pressure acceleration cotangent shape");}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.fields.begin(),b.fields.end());OptionalTensors result;
 for(int k=0;k<Slots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"pressure acceleration products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"pressure acceleration direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid pressure acceleration direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.out=stable::new_zeros(x,{n,D});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 pressure_acceleration_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);
 return product==1?result:OptionalTensors{b.out};
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("iisph_pressure_acceleration_products(Tensor?[] geometry, Tensor?[] fields, int kernel, int support, int direction,  float normalization, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("iisph_pressure_acceleration_products",TORCH_BOX(&pressure_acceleration));}
}
