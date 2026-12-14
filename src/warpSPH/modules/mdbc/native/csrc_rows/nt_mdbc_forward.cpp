#include "nt_mdbc_products.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::mdbc {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors prepare(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t direction,Buffers& b){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&valid_kernel(kernel),"invalid boundary row layout/kernel");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,std::vector<int64_t> axes,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"boundary field");STD_TORCH_CHECK(v[k].dim()==int64_t(axes.size()+1)&&v[k].size(0)==count,"invalid boundary field at ",k);for(size_t d=0;d<axes.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==axes[d],"invalid boundary field axes");};
 field(A,n,{},true);field(B,n,{D},true);field(GA,n,{D},true);field(GB,n,{D,D},true);field(L,n,{D,D},true);STD_TORCH_CHECK(!v[A].defined()||(v[B].defined()&&v[GA].defined()&&v[GB].defined()),"incomplete CRK correction");
 field(SPACING,1,{});field(QVEL,n,{D});field(RVEL,nr,{D});field(OFFSET,nr,{D});
 b={v,{},normalization};return t;
}
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t direction){
 Buffers b{};auto t=prepare(geometry,fields,normalization,kernel,support,direction,b);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);
 b.outputs={stable::new_empty(x,{n,D}),stable::new_empty(x,{n,D},ScalarType::Int)};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return b.outputs;
}
void product_gpu(const Tensors&,const ProductBuffers&,int,int,int);
OptionalTensors product(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t direction,const Tensor& counts,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,bool jvp,bool deterministic){
 ProductBuffers b{};auto t=prepare(geometry,fields,normalization,kernel,support,direction,b.primal);
 const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);
 STD_TORCH_CHECK(directions.size()==ProductSlots&&mask>=0&&mask<(int64_t(1)<<ProductSlots),"invalid MDBC product layout");
 b.mask=mask;b.jvp=jvp;b.deterministic=deterministic;b.counts=counts;b.bar=bar?*bar:Tensor{};
 if(!b.primal.fields[VOLUME].defined()&&b.primal.fields[RRHO].defined()&&t[MASS].defined()){vector(b.primal.fields[RRHO],x,x.scalar_type(),t[RX].size(0),"MDBC replay densities");vector(t[MASS],x,x.scalar_type(),t[RX].size(0),"MDBC replay masses");}
 tensor(counts,x,ScalarType::Int,"MDBC contact counts");STD_TORCH_CHECK(counts.sizes()==std::vector<int64_t>({n,D}),"invalid MDBC count shape");
 if(bar){tensor(*bar,x,x.scalar_type(),"MDBC cotangent");STD_TORCH_CHECK(bar->sizes()==counts.sizes(),"invalid MDBC cotangent shape");}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<ProductSlots;++k){b.tangents.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"MDBC product requires a floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"MDBC direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid MDBC direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());
  result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(jvp)b.primal.outputs={stable::new_zeros(x,{n,D})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 product_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(ProductRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(jvp)return {b.primal.outputs[0]};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("mdbc_rows(Tensor?[] geometry, Tensor?[] fields, float normalization, int kernel, int support, int direction) -> Tensor[]");m.impl("mdbc_rows",TORCH_BOX(&forward));m.def("mdbc_product(Tensor?[] geometry, Tensor?[] fields, float normalization, int kernel, int support, int direction, Tensor counts, Tensor? bar, Tensor?[] directions, int mask, bool jvp, bool deterministic) -> Tensor?[]");m.impl("mdbc_product",TORCH_BOX(&product));}
}
