#include "nt_sum.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::sum {
Tensor apply(const OptionalTensors& geometry,const OptionalTensors& correction,const Tensor& values,const Tensors& transpose,double scale,int64_t kernel,int64_t support,int64_t direction,bool reverse){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&correction.size()==2&&valid_kernel(kernel),"Invalid neighbor sum layout/kernel");
 Tensors input;for(const auto&t:geometry)input.push_back(t?*t:Tensor{});const auto t=prepare_pair_geometry(input,support,direction);const auto& x=t[QX];
 tensor(values,x,values.scalar_type(),"neighbor sum field");
 const auto type=values.scalar_type();STD_TORCH_CHECK(type==ScalarType::Half||type==ScalarType::Float||type==ScalarType::Double||type==ScalarType::Char||type==ScalarType::Short||type==ScalarType::Int||type==ScalarType::Long||type==ScalarType::Byte||type==ScalarType::Bool,"Unsupported neighbor sum dtype");
 STD_TORCH_CHECK(values.dim()>=1&&values.size(0)==t[reverse?QX:RX].size(0),"Neighbor sum field population mismatch");
 Tensor A=correction[0]?*correction[0]:Tensor{},B=correction[1]?*correction[1]:Tensor{};
 if(A.defined()){vector(A,x,x.scalar_type(),x.size(0),"query CRK A");tensor(B,x,x.scalar_type(),"query CRK B");STD_TORCH_CHECK(B.sizes()==x.sizes(),"Invalid query CRK B");}
 if(reverse){STD_TORCH_CHECK(transpose.size()==3,"Neighbor sum reverse requires CSC");
  vector(transpose[0],x,ScalarType::Long,t[RX].size(0),"CSC offsets");vector(transpose[1],x,ScalarType::Int,t[RX].size(0),"CSC counts");vector(transpose[2],x,ScalarType::Long,t[NEIGHBORS].numel(),"CSC queries");}
 auto shape=values.sizes().vec();shape[0]=t[reverse?RX:QX].size(0);
 Buffers b{A,B,values,stable::new_zeros(x,{t[NEIGHBORS].numel()},ScalarType::Bool),stable::new_empty(values,shape),transpose,scale,reverse};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 run_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Build frontend GPU support for CUDA neighbor sums");
#endif
 }else{execute(Masks{b},t,support,direction,6,CpuLauncher{},kernel);field_dispatch(t,b,CpuLauncher{});}
 return b.output;
}
Tensors zero_vjp(const OptionalTensors& geometry,const OptionalTensors& correction,const Tensors& transpose,double scale,int64_t kernel,int64_t support,int64_t direction){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&correction.size()==2&&transpose.size()==3&&valid_kernel(kernel),"Invalid neighbor sum zero replay layout");
 Tensors input;for(const auto&t:geometry)input.push_back(t?*t:Tensor{});const auto t=prepare_pair_geometry(input,support,direction);const auto& x=t[QX];
 const auto n=x.size(0),m=t[RX].size(0),D=x.size(1);
 Tensor A=correction[0]?*correction[0]:Tensor{},B=correction[1]?*correction[1]:Tensor{};
 if(A.defined()){vector(A,x,x.scalar_type(),n,"query CRK A");tensor(B,x,x.scalar_type(),"query CRK B");STD_TORCH_CHECK(B.sizes()==x.sizes(),"Invalid query CRK B");}
 vector(transpose[0],x,ScalarType::Long,m,"CSC offsets");vector(transpose[1],x,ScalarType::Int,m,"CSC counts");vector(transpose[2],x,ScalarType::Long,t[NEIGHBORS].numel(),"CSC queries");
 Tensors bars;for(const auto& shape:std::vector<std::vector<int64_t>>{{n,D},{m,D},{n},{m},{n,D},{n},{n,D}})bars.push_back(stable::new_zeros(x,shape));
 for(bool reference:{false,true}){ZeroBuffers b{A,B,transpose,bars,scale,reference};
  if(x.is_cuda()){
#ifdef WITH_CUDA
   zero_gpu(t,b,kernel,support,direction);
#else
   STD_TORCH_CHECK(false,"Build frontend GPU support for CUDA neighbor sums");
#endif
  }else execute(Zeros{b},t,support,direction,6,CpuLauncher{},kernel);}
 return bars;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("neighbor_sum(Tensor?[] geometry, Tensor?[] correction, Tensor values, Tensor[] transpose, float scale, int kernel, int support, int direction, bool reverse) -> Tensor");m.impl("neighbor_sum",TORCH_BOX(&apply));m.def("neighbor_sum_zero_vjp(Tensor?[] geometry, Tensor?[] correction, Tensor[] transpose, float scale, int kernel, int support, int direction) -> Tensor[]");m.impl("neighbor_sum_zero_vjp",TORCH_BOX(&zero_vjp));}
}
