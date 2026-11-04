#include "nt_liu.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::liu {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t direction,const Tensors& grid,double width,int64_t radius){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&valid_kernel(kernel),"invalid boundary row layout/kernel");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,std::vector<int64_t> axes,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"boundary field");STD_TORCH_CHECK(v[k].dim()==int64_t(axes.size()+1)&&v[k].size(0)==count,"invalid boundary field at ",k);for(size_t d=0;d<axes.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==axes[d],"invalid boundary field axes");};
 field(A,n,{},true);field(B,n,{D},true);field(GA,n,{D},true);field(GB,n,{D,D},true);field(L,n,{D,D},true);STD_TORCH_CHECK(!v[A].defined()||(v[B].defined()&&v[GA].defined()&&v[GB].defined()),"incomplete CRK correction");
 field(RRHO,nr,{});field(VOLUME,nr,{},true);field(VALUE,nr,{});
 Tensors outputs={stable::new_empty(x,{n}),stable::new_empty(x,{n,D+1}),stable::new_empty(x,{n,D+1,D+1}),stable::new_empty(x,{n},ScalarType::Int)};Buffers b{v,outputs,normalization,grid,width,int(radius)};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("liu_rows(Tensor?[] geometry, Tensor?[] fields, float normalization, int kernel, int support, int direction, Tensor[] grid, float width, int radius) -> Tensor[]");m.impl("liu_rows",TORCH_BOX(&forward));}
}
