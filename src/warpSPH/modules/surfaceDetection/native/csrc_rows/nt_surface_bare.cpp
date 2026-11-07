#include "nt_surface_bare.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::surface {
void bare_gpu(const Tensors&,const BareBuffers&,int,int,int);
OptionalTensors bare(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t support,int64_t direction,double normalization,double threshold,bool same_positions,int64_t row_start,const Tensors& grid,double width,int64_t radius,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==5&&directions.size()==BareSlots&&bars.size()==2&&valid_kernel(kernel)&&row_start>=0&&product>=0&&product<=2&&mask>=0&&mask<(int64_t(1)<<BareSlots),"invalid bare surface product layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 BareBuffers b{};for(const auto& field:fields)b.fields.push_back(field?*field:Tensor{});b.grid=grid;b.normalization=normalization;b.threshold=threshold;b.width=width;b.radius=int(radius);b.product=int(product);b.row_start=row_start;b.same_positions=same_positions;b.mask=mask;b.deterministic=deterministic;
 for(int k=0;k<5;++k)if(b.fields[k].defined()){tensor(b.fields[k],x,x.scalar_type(),"bare correction");const int rank=k==0?1:k<3?2:3;STD_TORCH_CHECK(b.fields[k].dim()==rank&&b.fields[k].size(0)==n,"invalid bare correction shape");for(int d=1;d<rank;++d)STD_TORCH_CHECK(b.fields[k].size(d)==D,"invalid bare correction axes");}
 STD_TORCH_CHECK(!b.fields[0].defined()||(b.fields[1].defined()&&b.fields[2].defined()&&b.fields[3].defined()),"incomplete bare CRK correction");
 for(int k=0;k<2;++k){b.bars.push_back(bars[k]?*bars[k]:Tensor{});if(bars[k]){tensor(*bars[k],x,x.scalar_type(),"bare cotangent");STD_TORCH_CHECK(bars[k]->dim()==(k==0?2:1)&&bars[k]->size(0)==n&&(k!=0||bars[k]->size(1)==D),"invalid bare cotangent shape");}}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.fields.begin(),b.fields.end());OptionalTensors result;
 for(int k=0;k<BareSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"bare products require floating inputs");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"bare direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid bare direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 b.outputs={Tensor{},Tensor{}};if(product!=1)b.outputs={stable::new_zeros(x,{n,D}),stable::new_zeros(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 bare_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(BareRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.outputs[0],b.outputs[1]};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("surface_bare_products(Tensor?[] geometry, Tensor?[] fields, int kernel, int support, int direction, float normalization, float threshold, bool same_positions, int row_start, Tensor[] grid, float width, int radius, Tensor?[] bars, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("surface_bare_products",TORCH_BOX(&bare));}
}
