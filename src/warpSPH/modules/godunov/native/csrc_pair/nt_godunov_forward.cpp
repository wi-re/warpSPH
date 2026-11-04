#include "nt_godunov.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::godunov {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t row_start){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&params.size()==7&&flags.size()==9&&valid_kernel(kernel)&&row_start>=0,"invalid Godunov input layout/kernel");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 Parameters p{params[0],params[1],params[2],params[3],params[4],params[5],params[6],int(flags[0]),int(flags[1]),int(flags[2]),int(flags[3]),int(flags[4]),bool(flags[5]),bool(flags[6]),bool(flags[7]),bool(flags[8])};
 STD_TORCH_CHECK(p.mode>=0&&p.mode<=2&&p.state_limiter>=0&&p.state_limiter<=3&&p.solver>=0&&p.solver<=5,"invalid Godunov modes");
 auto field=[&](int k,int64_t count,std::vector<int64_t> axes){tensor(v[k],x,x.scalar_type(),"Godunov field");STD_TORCH_CHECK(v[k].dim()==int64_t(axes.size()+1)&&v[k].size(0)==count,"invalid Godunov field at ",k);for(size_t d=0;d<axes.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==axes[d],"invalid Godunov field axes");};
 if(p.mode==0||p.mode==2){field(QH,n,{});field(RH,nr,{});}if(p.mode!=0){field(QRHO,n,{});field(RRHO,nr,{});field(QVEL,n,{D});field(RVEL,nr,{D});field(QP,n,{});field(RP,nr,{});if(p.order>=2){field(QJ,n,{D,D});field(RJ,nr,{D,D});if(p.mode==2||p.reconstruct){field(QG,n,{2,D});field(RG,nr,{2,D});}}if(p.centred&&p.half_dt>0)field(QACC,n,{D});if(p.mode==2){field(QGRHO,n,{D});field(RGRHO,nr,{D});}}
 Tensors outputs{stable::new_empty(x,{n,D}),stable::new_empty(x,{n})};Buffers b{v,outputs,p,row_start};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("godunov_rows(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, int row_start) -> Tensor[]");m.impl("godunov_rows",TORCH_BOX(&forward));}
}
