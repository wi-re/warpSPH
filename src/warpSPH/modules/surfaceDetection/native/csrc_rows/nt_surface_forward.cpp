#include "nt_surface.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::surface {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,double threshold,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&valid_kernel(kernel)&&mode>=0&&mode<=5&&row_start>=0,"invalid surface input layout/kernel/mode");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,bool vector=false,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"surface field");STD_TORCH_CHECK(v[k].dim()==(vector?2:1)&&v[k].size(0)==count&&(!vector||v[k].size(1)==D),"invalid surface field at ",k);};
 field(A,n,false,true);field(B,n,true,true);STD_TORCH_CHECK(!v[A].defined()||v[B].defined(),"incomplete CRK correction");
 if(mode==1)field(AXIS,n,true);if(mode==2)field(MASK,nr);if(mode==4)field(QNORMAL,n,true);if(mode==5){field(MASK,n);field(QNORMAL,n,true);field(RMASK,nr);field(RNORMAL,nr,true);}
 Tensors outputs{stable::new_empty(x,{n}),stable::new_empty(x,{n,D})};Buffers b{v,outputs,normalization,threshold,int(mode),row_start};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);return outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("surface_rows(Tensor?[] geometry, Tensor?[] fields, float normalization, float threshold, int kernel, int support, int direction, int mode, int row_start) -> Tensor[]");m.impl("surface_rows",TORCH_BOX(&forward));}
}
