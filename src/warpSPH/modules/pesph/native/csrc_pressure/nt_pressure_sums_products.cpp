#include "nt_pressure_sums_products.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::pesph_sums {
void gpu(const Tensors&,const Buffers&,int,int,int);
OptionalTensors products(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t direction,const Tensors& grid,double width,int64_t radius,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==Fields&&valid_kernel(kernel)&&bars.size()==5&&directions.size()==Slots&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<Slots),"invalid PESPH sums product layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0);Buffers b{};b.grid=grid;b.width=width;b.radius=int(radius);b.normalization=normalization;b.product=int(product);b.mask=mask;b.deterministic=deterministic;
 for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});vector(b.fields[4],x,x.scalar_type(),nr,"PESPH reference weights");vector(t[MASS],x,x.scalar_type(),nr,"PESPH reference masses");
 for(int k=0;k<5;++k){b.bars.push_back(bars[k]?*bars[k]:Tensor{});if(bars[k])vector(*bars[k],x,x.scalar_type(),n,"PESPH sums cotangent");if(product!=1)b.outputs.push_back(stable::new_zeros(x,{n}));}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.fields.begin(),b.fields.end());OptionalTensors result;
 for(int k=0;k<Slots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"PESPH sums products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"PESPH sums direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid PESPH sums direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(x.is_cuda()){
#ifdef WITH_CUDA
 gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1){result.clear();for(const auto& v:b.outputs)result.push_back(v);}return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("pesph_sums_products(Tensor?[] geometry, Tensor?[] fields, float normalization, int kernel, int support, int direction, Tensor[] grid, float width, int radius, Tensor?[] bars, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("pesph_sums_products",TORCH_BOX(&products));}
}
