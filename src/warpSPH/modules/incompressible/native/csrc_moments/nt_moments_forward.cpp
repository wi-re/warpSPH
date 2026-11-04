#include "nt_moments.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::incompressible {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t direction,int64_t mode){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&valid_kernel(kernel)&&(mode==0||mode==1),"invalid incompressible moments layout/kernel");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);
 Tensors v;for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,std::vector<int64_t> axes,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"incompressible moment field");STD_TORCH_CHECK(v[k].dim()==int64_t(axes.size()+1)&&v[k].size(0)==count,"invalid incompressible field at ",k);for(size_t d=0;d<axes.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==axes[d],"invalid incompressible field axes");};
 field(A,n,{},true);field(B,n,{D},true);if(mode==0){field(MASS,n,{});field(QAREA,n,{});field(RAREA,nr,{});field(GA,n,{D},true);field(GB,n,{D,D},true);field(L,n,{D,D},true);}else{field(RRHO,nr,{});field(VOLUME,nr,{},true);}
 STD_TORCH_CHECK(!v[A].defined()||(v[B].defined()&&(mode==1||(v[GA].defined()&&v[GB].defined()))),"incomplete CRK correction");
 Tensor out=mode==0?stable::new_empty(x,{n}):stable::new_empty(x,{n,D});Buffers b{v,out,normalization,int(mode)};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("incompressible_moments(Tensor?[] geometry, Tensor?[] fields, float normalization, int kernel, int support, int direction, int mode) -> Tensor");m.impl("incompressible_moments",TORCH_BOX(&forward));}
}
