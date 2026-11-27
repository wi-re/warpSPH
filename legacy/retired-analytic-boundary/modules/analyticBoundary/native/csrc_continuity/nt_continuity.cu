#include "nt_continuity.h"
#include "execution/gpu.cuh"
#include <type_traits>
namespace sph_native::frontend::wall_continuity {
using sph_native::stable::accelerator::DeviceGuard;
// Ordinary rounded input-dtype arithmetic preserves the established local tree.
template<class T> __device__ T add(T a,T b){if constexpr(std::is_same_v<T,float>)return __fadd_rn(a,b);else return __dadd_rn(a,b);}
template<class T> __device__ T mul(T a,T b){if constexpr(std::is_same_v<T,float>)return __fmul_rn(a,b);else return __dmul_rn(a,b);}
template<class T> __device__ T div(T a,T b){if constexpr(std::is_same_v<T,float>)return __fdiv_rn(a,b);else return __ddiv_rn(a,b);}
template<class T,bool AD> struct Number {
 T v,d;
 __device__ Number(T value=T(0),T direction=T(0)):v(value),d(direction){}
 __device__ Number operator+(Number b)const{if constexpr(AD)return {add(v,b.v),add(d,b.d)};else return {add(v,b.v)};}
 __device__ Number operator-(Number b)const{if constexpr(AD)return {add(v,-b.v),add(d,-b.d)};else return {add(v,-b.v)};}
 __device__ Number operator*(Number b)const{if constexpr(AD)return {mul(v,b.v),add(mul(d,b.v),mul(v,b.d))};else return {mul(v,b.v)};}
 __device__ Number operator/(Number b)const{const T q=div(v,b.v);if constexpr(AD)return {q,div(add(d,-mul(q,b.d)),b.v)};else return {q};}
};
template<class S,int D> __device__ S component_sum(const S (&v)[D]){
 if constexpr(D==2)return v[0]+v[1];else return (v[0]+v[2])+v[1];
}
template<class T,bool AD> __device__ Number<T,AD> root(Number<T,AD> x){
 T value;if constexpr(std::is_same_v<T,float>)value=__fsqrt_rn(x.v);else value=__dsqrt_rn(x.v);
 if constexpr(AD)return {value,value==T(0)?T(0):div(x.d,add(value,value))};else return {value};
}
template<class T> struct Inputs {
 const T* p[4]{};int64_t outer[4]{},row[4]{};const bool* pinned=nullptr;int64_t pin_stride=0,N=0,B=0;
};
template<class T> __device__ T read(const Inputs<T>& a,int k,int64_t b,int64_t i,int j=0){
 if(!a.p[k])return T(0);
 return a.p[k][(k<2?b*a.outer[k]:0)+i*a.row[k]+j];
}
template<class T,bool AD> __device__ Number<T,AD> field(const Inputs<T>& a,const Inputs<T>& t,int k,int64_t b,int64_t i,int j=0){
 if constexpr(AD)return {read(a,k,b,i,j),read(t,k,b,i,j)};else return {read(a,k,b,i,j)};
}
template<class T,bool AD,int D> struct Evaluation {
 using S=Number<T,AD>;S relative[D],G[D],normal[D],magnitude,denominator,projection,twice,value;
};
template<class T,bool AD,int D> __device__ Evaluation<T,AD,D> evaluate(const Inputs<T>& a,const Inputs<T>& t,int64_t b,int64_t i){
 using S=Number<T,AD>;Evaluation<T,AD,D> e;const bool pinned=a.pinned[b*a.pin_stride];S squares[D],projected[D];
 for(int j=0;j<D;++j){e.G[j]=field<T,AD>(a,t,0,b,i,j);e.relative[j]=field<T,AD>(a,t,3,b,i,j)-(pinned?S(T(0)):field<T,AD>(a,t,1,b,i,j));}
 if constexpr(std::is_same_v<T,double>){
  for(int j=0;j<D;++j)squares[j]=e.G[j]*e.G[j];
  e.magnitude=root(component_sum<S,D>(squares));e.denominator=e.magnitude.v<T(1e-300)?S(T(1e-300)):e.magnitude;
  for(int j=0;j<D;++j)e.normal[j]=e.G[j]/e.denominator;
 }else for(int j=0;j<D;++j)e.normal[j]=e.G[j];
 for(int j=0;j<D;++j)projected[j]=e.relative[j]*e.normal[j];
 e.projection=component_sum<S,D>(projected);const auto rho=field<T,AD>(a,t,2,b,i);e.twice=rho+rho;
 e.value=e.twice*e.projection;if constexpr(std::is_same_v<T,double>)e.value=e.value*e.magnitude;
 return e;
}
template<class T,bool AD,int D> __global__ void forward_kernel(Inputs<T> a,Inputs<T> t,T* output){
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<a.N;i+=int64_t(blockDim.x)*gridDim.x){
  Number<T,AD> total(T(0));for(int64_t b=0;b<a.B;++b)total=total+evaluate<T,AD,D>(a,t,b,i).value;
  if constexpr(AD)output[i]=total.d;else output[i]=total.v;
 }
}
template<class T> struct Gradients {T* p[4]{};};
template<class T,int D> __global__ void reverse_kernel(Inputs<T> a,const T* bar,Gradients<T> output){
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<a.N;i+=int64_t(blockDim.x)*gridDim.x){
  T rho_grad(0),velocity_grad[D]={};Inputs<T> no_direction{};
  for(int64_t b=0;b<a.B;++b){
   auto e=evaluate<T,false,D>(a,no_direction,b,i);T gradient[D],relative_grad[D],bprojection,brho;
   if constexpr(std::is_same_v<T,double>){
    const T bscaled=mul(bar[i],e.magnitude.v);bprojection=mul(bscaled,e.twice.v);
    const T bt=mul(bscaled,e.projection.v);brho=add(bt,bt);
    T denominator_terms[D];
    for(int j=0;j<D;++j){
     const T bn=mul(bprojection,e.relative[j].v);gradient[j]=div(bn,e.denominator.v);
     denominator_terms[j]=div(mul(-bn,div(e.G[j].v,e.denominator.v)),e.denominator.v);
     relative_grad[j]=mul(bprojection,e.normal[j].v);
    }
    T bmagnitude=mul(bar[i],mul(e.twice.v,e.projection.v));
    if(e.magnitude.v>=T(1e-300))bmagnitude=add(bmagnitude,component_sum<T,D>(denominator_terms));
    if(e.magnitude.v!=T(0))for(int j=0;j<D;++j)gradient[j]=add(gradient[j],mul(bmagnitude,div(e.G[j].v,e.magnitude.v)));
   }else{
    bprojection=mul(bar[i],e.twice.v);const T bt=mul(bar[i],e.projection.v);brho=add(bt,bt);
    for(int j=0;j<D;++j){gradient[j]=mul(bprojection,e.relative[j].v);relative_grad[j]=mul(bprojection,e.G[j].v);}
   }
   rho_grad=add(rho_grad,brho);const bool pinned=a.pinned[b*a.pin_stride];
   for(int j=0;j<D;++j){velocity_grad[j]=add(velocity_grad[j],relative_grad[j]);
    if(output.p[0])output.p[0][(b*a.N+i)*D+j]=gradient[j];
    if(output.p[1])output.p[1][(b*a.N+i)*D+j]=pinned?T(0):-relative_grad[j];
   }
  }
  if(output.p[2])output.p[2][i]=rho_grad;
  if(output.p[3])for(int j=0;j<D;++j)output.p[3][i*D+j]=velocity_grad[j];
 }
}
template<class T> Inputs<T> views(const Tensors& values){
 Inputs<T> a;
 for(int k=0;k<4;++k)if(values[k].defined()){a.p[k]=values[k].const_data_ptr<T>();a.row[k]=values[k].stride(k<2?1:0);if(k<2)a.outer[k]=values[k].stride(0);}
 if(values[4].defined()){a.pinned=values[4].const_data_ptr<bool>();a.pin_stride=values[4].stride(0);}return a;
}
template<class T,int D> OptionalTensors run(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int mode,int threads){
 auto a=views<T>(v);a.N=v[2].size(0);a.B=v[0].size(0);const auto stream=current_stream(v[2]);const auto blocks=std::min<int64_t>(65535,(a.N+threads-1)/threads);
 if(mode==1){
  OptionalTensors result(5);Gradients<T> g;
  for(int k=0;k<4;++k)if(mask&(1<<k)){result[k]=stable::new_empty(v[k],v[k].sizes());g.p[k]=result[k]->mutable_data_ptr<T>();}
  if(a.N&&mask)reverse_kernel<T,D><<<blocks,threads,0,stream>>>(a,bar->const_data_ptr<T>(),g);return result;
 }
 auto out=stable::new_empty(v[2],v[2].sizes());
 if(a.N){Tensors ds;for(const auto& t:directions)ds.push_back(t?*t:Tensor{});auto t=views<T>(ds);
  if(mode==0)forward_kernel<T,false,D><<<blocks,threads,0,stream>>>(a,t,out.mutable_data_ptr<T>());else forward_kernel<T,true,D><<<blocks,threads,0,stream>>>(a,t,out.mutable_data_ptr<T>());
 }
 return {out};
}
OptionalTensors cuda_products(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int mode,int D,int threads){
 const DeviceGuard guard(v[2].get_device_index());OptionalTensors result;
 if(v[2].scalar_type()==ScalarType::Float)result=D==2?run<float,2>(v,bar,directions,mask,mode,threads):run<float,3>(v,bar,directions,mask,mode,threads);
 else result=D==2?run<double,2>(v,bar,directions,mask,mode,threads):run<double,3>(v,bar,directions,mask,mode,threads);
 const auto error=cudaGetLastError();if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));return result;
}
}
