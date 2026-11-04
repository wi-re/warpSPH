#include "nt_pesph.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::pesph {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&valid_kernel(kernel)&&(mode==0||mode==1)&&row_start>=0,"invalid PESPH input layout/kernel/mode");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,bool vector=false){tensor(v[k],x,x.scalar_type(),"PESPH field");STD_TORCH_CHECK(v[k].dim()==(vector?2:1)&&v[k].size(0)==count&&(!vector||v[k].size(1)==D),"invalid PESPH field at ",k);};field(RWEIGHT,nr);
 if(mode==1){field(MASS,n);field(QVEL,n,true);field(RVEL,nr,true);for(auto k:{QWEIGHT,QFACTOR,QGRADH})field(k,n);for(auto k:{RFACTOR,RGRADH})field(k,nr);}
 Tensors outputs;if(mode==0)for(int k=0;k<5;++k)outputs.push_back(stable::new_empty(x,{n}));else outputs={stable::new_empty(x,{n,D}),stable::new_empty(x,{n})};Buffers b{v,outputs,normalization,int(mode),row_start};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("pesph_rows(Tensor?[] geometry, Tensor?[] fields, float normalization, int kernel, int support, int direction, int mode, int row_start) -> Tensor[]");m.impl("pesph_rows",TORCH_BOX(&forward));}
}
