#include "nt_raw.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::raw_shift {
void raw_gpu(const Tensors&,const Buffers&,int,int,int);
OptionalTensors raw(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t support,int64_t direction,double R,int64_t exponent,double W0,double normalization,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==Fields&&directions.size()==Slots&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<Slots),"invalid raw shift layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 Buffers b{};for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});b.grid=grid;b.R=R;b.exponent=int(exponent);b.W0=W0;b.normalization=normalization;b.row_start=row_start;b.width=width;b.radius=int(radius);b.product=int(product);b.mask=mask;b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};
 vector(t[MASS],x,x.scalar_type(),nr,"reference masses");vector(b.fields[0],x,x.scalar_type(),n,"query density");vector(b.fields[1],x,x.scalar_type(),nr,"reference density");
 for(int k=2;k<Fields;++k)if(b.fields[k].defined()){tensor(b.fields[k],x,x.scalar_type(),"raw shift correction");STD_TORCH_CHECK(b.fields[k].dim()==(k==2?1:k==5?3:2)&&b.fields[k].size(0)==n&&(k==2||b.fields[k].size(1)==D)&&(k!=5||b.fields[k].size(2)==D),"invalid raw shift correction shape");}
 STD_TORCH_CHECK(!b.fields[2].defined()||(b.fields[3].defined()&&b.fields[4].defined()&&b.fields[5].defined()),"incomplete raw shift CRK fields");
 if(bar){tensor(*bar,x,x.scalar_type(),"raw shift cotangent");STD_TORCH_CHECK(bar->sizes().vec()==std::vector<int64_t>({n,D}),"invalid raw shift cotangent shape");}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.fields.begin(),b.fields.end());OptionalTensors result;
 for(int k=0;k<Slots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"raw shift products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"raw shift direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid raw shift direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.out=stable::new_zeros(x,{n,D});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 raw_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);
 return product==1?result:OptionalTensors{b.out};
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("shifting_raw_products(Tensor?[] geometry, Tensor?[] fields, int kernel, int support, int direction, float R, int exponent, float W0, float normalization, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("shifting_raw_products",TORCH_BOX(&raw));}
}
