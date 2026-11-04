#include "nt_ac.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::ac {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,double nu,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t pressure,bool acoustic,int64_t row_start){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&valid_kernel(kernel)&&(mode==0||mode==1)&&row_start>=0&&pressure>=0&&pressure<=5,"invalid ACSPH row layout/kernel/mode");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,bool vec=false,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"ACSPH field");STD_TORCH_CHECK(v[k].dim()==(vec?2:1)&&v[k].size(0)==count&&(!vec||v[k].size(1)==D),"invalid ACSPH field at ",k);};field(QRHO,n);field(RRHO,nr);field(QP,mode==0?n:nr);field(RP,nr);field(VOLUME,nr,false,true);
 if(mode==1){STD_TORCH_CHECK(nr>=row_start+n,"fused ACSPH requires global self-population fields");field(VELOCITY,nr,true);field(VISCOSITY_VELOCITY,nr,true);if(acoustic)field(FLUID_DIV,nr);tensor(v[MASK],x,ScalarType::Int,"ACSPH masks");STD_TORCH_CHECK(v[MASK].dim()==1&&(v[MASK].numel()==1||v[MASK].numel()==nr),"invalid ACSPH masks");}
 Tensors outputs{stable::new_empty(x,{n})};if(mode==0)outputs.push_back(stable::new_empty(x,{n}));else for(int k=0;k<3;++k)outputs.push_back(stable::new_empty(x,{n,D}));Buffers b{v,outputs,normalization,nu,int(mode),int(pressure),acoustic,row_start};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("ac_rows(Tensor?[] geometry, Tensor?[] fields, float normalization, float nu, int kernel, int support, int direction, int mode, int pressure, bool acoustic, int row_start) -> Tensor[]");m.impl("ac_rows",TORCH_BOX(&forward));}
}
