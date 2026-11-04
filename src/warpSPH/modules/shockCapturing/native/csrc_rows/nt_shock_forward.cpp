#include "nt_shock.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::shock {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&params.size()==3,"invalid shock input layout");STD_TORCH_CHECK(valid_kernel(kernel)&&mode>=0&&mode<=4,"invalid shock kernel/mode");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);
 Tensors v;for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,std::vector<int64_t> shape,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"shock field");STD_TORCH_CHECK(v[k].dim()==int64_t(shape.size()+1)&&v[k].size(0)==count,"invalid shock field shape at ",k);for(size_t d=0;d<shape.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==shape[d],"invalid shock field axes");};
 if(mode==0){field(RRHO,nr,{});field(VOLUME,nr,{},true);field(A,n,{},true);field(B,n,{D},true);field(GA,n,{D},true);field(GB,n,{D,D},true);field(L,n,{D,D},true);STD_TORCH_CHECK(!v[A].defined()||(v[B].defined()&&v[GA].defined()&&v[GB].defined()),"incomplete CRK correction");}
 else if(mode==4)field(RATIO,nr,{});
 else{field(QVEL,n,{D});field(RVEL,nr,{D});field(QCS,n,{},mode==1);field(RCS,nr,{},mode==1);
  if(mode==3){for(auto k:{QRHO,QALPHA,QP,QENT})field(k,n,{});for(auto k:{RRHO,RALPHA,RP,RENT})field(k,nr,{});}}
 STD_TORCH_CHECK(row_start>=0,"invalid shock global row prefix");
 Tensor out=mode==0?stable::new_empty(x,{n,D,D}):stable::new_empty(x,{n});Buffers b{v,out,params[0],params[1],params[2],int(mode),row_start};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("shock_rows(Tensor?[] geometry, Tensor?[] fields, float[] params, int kernel, int support, int direction, int mode, int row_start) -> Tensor");m.impl("shock_rows",TORCH_BOX(&forward));}
}
