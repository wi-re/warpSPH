#include "nt_rates.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::dissipation {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&params.size()==10&&flags.size()==13,"invalid dissipation input layout");STD_TORCH_CHECK(valid_kernel(kernel)&&flags[6]>=0&&flags[6]<=2,"invalid dissipation mode/kernel");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);
 Tensors v;for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,std::vector<int64_t> shape,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"dissipation field");STD_TORCH_CHECK(v[k].dim()==int64_t(shape.size()+1)&&v[k].size(0)==count,"invalid dissipation field shape at ",k,"; expected rows ",count);for(size_t d=0;d<shape.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==shape[d],"invalid dissipation field axes at ",k);};
 field(QRHO,n,{});field(RRHO,nr,{});for(auto k:{A,QCS,QALPHA,QP,QBALS,QENERGY})field(k,n,{},true);for(auto k:{VOLUME,RCS,RALPHA,RP,RBALS,RENERGY})field(k,nr,{},true);
 field(B,n,{D},true);field(GA,n,{D},true);field(GB,n,{D,D},true);field(L,n,{D,D},true);field(QVEL,n,{D});field(RVEL,nr,{D});field(QJAC,n,{D,D},true);field(RJAC,nr,{D,D},true);field(QSTATE,n,{2,D},true);field(RSTATE,nr,{2,D},true);
 STD_TORCH_CHECK(!v[A].defined()||(v[B].defined()&&v[GA].defined()&&v[GB].defined()),"incomplete CRK correction");
 if(flags[6]==2){field(QENERGY,n,{});field(RENERGY,nr,{});}else{
  if(flags[7]){field(QJAC,n,{D,D});field(RJAC,nr,{D,D});}
  if(flags[7]==3||flags[9]){field(QBALS,n,{});field(RBALS,nr,{});}
  if(flags[10]){field(QSTATE,n,{2,D});field(RSTATE,nr,{2,D});}
 }
 RateParameters p{{params[0],params[1],params[2],params[3],params[4],int(flags[0]),int(flags[11]),int(flags[1]),int(flags[2]),bool(flags[3]),bool(flags[4]),bool(flags[5])},params[5],params[6],params[7],params[8],params[9],int(flags[6]),int(flags[7]),int(flags[8]),bool(flags[9]),bool(flags[10])};
 Tensor out=p.mode==0?stable::new_empty(x,{n,D}):stable::new_empty(x,{n});Buffers b{v,out,p};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("dissipation_rates(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction) -> Tensor");m.impl("dissipation_rates",TORCH_BOX(&forward));}
}
