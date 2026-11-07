#include "nt_comp.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::comp {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors prepare(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start,bool heating,bool retain,bool add,bool reduce,Buffers& b){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&params.size()==8&&flags.size()==7,"invalid CompSPH input layout");
 STD_TORCH_CHECK(valid_kernel(kernel)&&mode>=0&&mode<=2,"invalid CompSPH mode/kernel");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);
 Tensors v;for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 vector(t[MASS],x,x.scalar_type(),nr,"reference masses");
 auto field=[&](int k,int64_t count,std::vector<int64_t> shape,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"CompSPH field");STD_TORCH_CHECK(v[k].dim()==int64_t(shape.size()+1)&&v[k].size(0)==count,"invalid CompSPH field shape");for(size_t d=0;d<shape.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==shape[d],"invalid CompSPH field axes");};
 for(auto k:{QM,QRHO})field(k,n,{});field(RRHO,nr,{});
 for(auto k:{A,QOMEGA,QCS,QALPHA,QP})field(k,n,{},true);for(auto k:{VOLUME,ROMEGA,RCS,RALPHA,RP})field(k,nr,{},true);
 field(B,n,{D},true);field(GA,n,{D},true);field(GB,n,{D,D},true);field(L,n,{D,D},true);field(QVEL,n,{D});field(RVEL,nr,{D});
 STD_TORCH_CHECK(!v[A].defined()||(v[B].defined()&&v[GA].defined()&&v[GB].defined()),"incomplete CRK correction");
 if(mode==1){STD_TORCH_CHECK(row_start>=0&&row_start<=nr&&n<=nr-row_start,"invalid CompSPH row range");field(HALF,nr,{D});field(FINAL_HALF,nr,{D});field(DT,1,{});STD_TORCH_CHECK(v[QP].defined()&&v[RP].defined(),"compatible work requires pressures");if(!reduce)field(WORK,t[NEIGHBORS].numel(),{D});}
 Parameters p{{params[0],params[1],params[2],params[3],params[4],int(flags[0]),0,int(flags[1]),int(flags[2]),bool(flags[3]),bool(flags[4]),bool(flags[5])},params[5],params[6],params[7],int(mode),row_start,heating,retain,add,reduce};
 b={v,{},p};return t;
}
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start,bool heating,bool retain,bool add,bool reduce){
 Buffers b{};auto t=prepare(geometry,fields,params,flags,kernel,support,direction,mode,row_start,heating,retain,add,reduce,b);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);
 const auto pairs=retain&&mode==0?t[NEIGHBORS].numel():1;
 Tensors out{stable::new_empty(x,{n,D}),stable::new_empty(x,{pairs,D}),stable::new_empty(x,{pairs,D}),stable::new_empty(x,{n})};b.outputs=out;
 if(x.is_cuda()){
#ifdef WITH_CUDA
  forward_gpu(t,b,kernel,support,direction);
#else
  STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);
 return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("comp_force(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, int mode, int row_start, bool heating, bool retain, bool add, bool reduce) -> Tensor[]");m.impl("comp_force",TORCH_BOX(&forward));}
}
