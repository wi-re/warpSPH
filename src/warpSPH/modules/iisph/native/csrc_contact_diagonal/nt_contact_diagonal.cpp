#include "nt_contact_diagonal.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::contact_diagonal {
void contact_diagonal_gpu(const Tensors&,const Buffers&,int,int,int);
OptionalTensors contact_diagonal(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t support,int64_t direction,double normalization,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==Fields&&directions.size()==Slots&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<Slots),"invalid contact pressure diagonal layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 Buffers b{};for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});b.grid=grid;b.normalization=normalization;b.row_start=row_start;b.width=width;b.radius=int(radius);b.product=int(product);b.mask=mask;b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};
 STD_TORCH_CHECK(n<=INT64_MAX-row_start,"projection global row range overflows");
 for(int k=0;k<Fields;++k){tensor(b.fields[k],x,x.scalar_type(),"contact diagonal field");const bool vec=k==1||k==2||k==3;const auto length=k==2?row_start+n:std::max(nr,row_start+n);STD_TORCH_CHECK(b.fields[k].dim()==(vec?2:1)&&b.fields[k].size(0)>=length&&(!vec||b.fields[k].size(1)==D),"invalid global contact diagonal field shape");}
 if(bar)vector(*bar,x,x.scalar_type(),n,"contact pressure diagonal cotangent");
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.fields.begin(),b.fields.end());OptionalTensors result;
 for(int k=0;k<Slots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"contact pressure diagonal products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"contact pressure diagonal direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid contact pressure diagonal direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.out=stable::new_zeros(x,{n});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 contact_diagonal_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);
 return product==1?result:OptionalTensors{b.out};
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("iisph_contact_diagonal_products(Tensor?[] geometry, Tensor?[] fields, int kernel, int support, int direction,  float normalization, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("iisph_contact_diagonal_products",TORCH_BOX(&contact_diagonal));}
}
