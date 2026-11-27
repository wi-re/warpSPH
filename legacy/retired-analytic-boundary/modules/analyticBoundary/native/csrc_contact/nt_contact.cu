#include "nt_contact.h"
#include "execution/gpu.cuh"
#include <type_traits>
#include <cassert>
namespace sph_native::frontend::contact_impulse {
using sph_native::stable::accelerator::DeviceGuard;
// Preserve the existing component-wise contact-point/rigid-velocity tree at
// velocity and threshold switches. These are ordinary rounded input-dtype ops,
// not wider/paired arithmetic; the full frontend compiler policy is unchanged.
template<class T> __device__ T add(T a,T b){if constexpr(std::is_same_v<T,float>)return __fadd_rn(a,b);else return __dadd_rn(a,b);}
template<class T> __device__ T mul(T a,T b){if constexpr(std::is_same_v<T,float>)return __fmul_rn(a,b);else return __dmul_rn(a,b);}
template<class T> __device__ T div(T a,T b){if constexpr(std::is_same_v<T,float>)return __fdiv_rn(a,b);else return __ddiv_rn(a,b);}
template<class T,bool AD> struct Number {
 T v,d;
 __device__ Number(T value=T(0),T direction=T(0)):v(value),d(direction){}
 __device__ Number operator+(Number b)const{if constexpr(AD)return {add(v,b.v),add(d,b.d)};else return {add(v,b.v)};}
 __device__ Number operator-(Number b)const{if constexpr(AD)return {add(v,-b.v),add(d,-b.d)};else return {add(v,-b.v)};}
 __device__ Number operator-()const{if constexpr(AD)return {-v,-d};else return {-v};}
 __device__ Number operator*(Number b)const{if constexpr(AD)return {mul(v,b.v),add(mul(d,b.v),mul(v,b.d))};else return {mul(v,b.v)};}
 __device__ Number operator/(Number b)const{const T q=div(v,b.v);if constexpr(AD)return {q,div(add(d,-mul(q,b.d)),b.v)};else return {q};}
};
// Match the existing CUDA small-vector reduction tree: (0+2)+1 in 3D.
// This matters at the approach switch and for small projected cotangents.
template<class S,int D> __device__ S component_sum(const S (&v)[D]){
 if constexpr(D==2)return v[0]+v[1];else return (v[0]+v[2])+v[1];
}
template<class T> struct Inputs {
 const T* p[8]{};int64_t stride[12]{};
 const bool *near=nullptr,*covered=nullptr,*pinned=nullptr;
 const int64_t* index=nullptr;int64_t particles=0,bodies=0;
};
template<class T> __device__ T read(const Inputs<T>& a,int k,int64_t n,int64_t b,int j=0){
 if(!a.p[k])return T(0);if(k==7)return a.p[k][0];return a.p[k][(k>=4?b:n)*a.stride[k]+j];
}
template<class T,bool AD> __device__ Number<T,AD> field(const Inputs<T>& a,const Inputs<T>& d,int k,int64_t n,int64_t b,int j=0){
 if constexpr(AD)return {read(a,k,n,b,j),read(d,k,n,b,j)};else return {read(a,k,n,b,j)};
}
template<class S,int D> struct Evaluation {S y[D]{},normal[D]{},relative[D]{},r[D]{},omega[D==2?1:3]{},distance,spacing,vn,f,q;bool moving=false;};
template<class T,bool AD,int D> __device__ bool evaluate(const Inputs<T>& a,const Inputs<T>& d,int64_t i,Evaluation<Number<T,AD>,D>& e){
 using S=Number<T,AD>;e.distance=field<T,AD>(a,d,2,i,0);e.spacing=field<T,AD>(a,d,7,i,0);
 if(!a.near[i*a.stride[8]]||!a.covered[i*a.stride[9]]||!(e.distance.v<mul(T(.25),e.spacing.v)))return false;
 const int64_t b=a.index[i*a.stride[10]];
 // IDs come from the distance owner: negative is missing; positive IDs must
 // identify a body. No host value read is introduced for this discrete input.
 if(b>=a.bodies){assert(false&&"Invalid selected contact body");return false;}
 e.moving=b>=0&&!a.pinned[b*a.stride[11]];
 S uw[D]{};
 #pragma unroll
 for(int j=0;j<D;++j)e.normal[j]=field<T,AD>(a,d,3,i,0,j);
 if(e.moving){
  #pragma unroll
  for(int j=0;j<D;++j)e.r[j]=(field<T,AD>(a,d,0,i,0,j)-e.distance*e.normal[j])-field<T,AD>(a,d,4,i,b,j);
  for(int j=0;j<(D==2?1:3);++j)e.omega[j]=field<T,AD>(a,d,6,i,b,j);
  if constexpr(D==2){uw[0]=field<T,AD>(a,d,5,i,b,0)+e.omega[0]*(-e.r[1]);uw[1]=field<T,AD>(a,d,5,i,b,1)+e.omega[0]*e.r[0];}
  else for(int j=0;j<3;++j){const int k=(j+1)%3,h=(j+2)%3;uw[j]=field<T,AD>(a,d,5,i,b,j)+(e.omega[k]*e.r[h]-e.omega[h]*e.r[k]);}
 }
 S projected[D];
 #pragma unroll
 for(int j=0;j<D;++j){e.relative[j]=field<T,AD>(a,d,1,i,0,j)-uw[j];projected[j]=e.relative[j]*e.normal[j];}
 e.vn=component_sum<S,D>(projected);
 if(!(e.vn.v<T(0)))return false;
 e.q=S(T(.5))+e.distance/e.spacing;
 const S clipped=e.q.v<T(.25)?S(T(.25)):(e.q.v>T(1)?S(T(1)):e.q);
 e.f=S(T(3))-S(T(4))*clipped;
 #pragma unroll
 for(int j=0;j<D;++j)e.y[j]=((-e.f)*e.vn)*e.normal[j];
 return true;
}
template<class T,int D> __device__ void pullback(const Inputs<T>& a,int64_t i,const T* bar,T (&g)[8][D]){
 Inputs<T> no_direction{};Evaluation<Number<T,false>,D> e;
 if(!evaluate<T,false,D>(a,no_direction,i,e))return;
 T projected_bar[D];for(int j=0;j<D;++j)projected_bar[j]=mul(bar[i*D+j],e.normal[j].v);
 const T bs=component_sum<T,D>(projected_bar);
 const T bvn=mul(-e.f.v,bs),bf=mul(-e.vn.v,bs),scale=mul(-e.f.v,e.vn.v);
 for(int j=0;j<D;++j){g[1][j]=mul(bvn,e.normal[j].v);g[3][j]=add(mul(scale,bar[i*D+j]),mul(bvn,e.relative[j].v));}
 const T bq=e.q.v>=T(.25)&&e.q.v<=T(1)?mul(T(-4),bf):T(0);
 g[2][0]=div(bq,e.spacing.v);g[7][0]=div(mul(-bq,div(e.distance.v,e.spacing.v)),e.spacing.v);
 if(e.moving){
  T buw[D],br[D];for(int j=0;j<D;++j){buw[j]=-g[1][j];g[5][j]=buw[j];}
  if constexpr(D==2){g[6][0]=add(mul(-e.r[1].v,buw[0]),mul(e.r[0].v,buw[1]));br[0]=mul(e.omega[0].v,buw[1]);br[1]=mul(-e.omega[0].v,buw[0]);}
  else for(int j=0;j<3;++j){const int k=(j+1)%3,h=(j+2)%3;g[6][j]=add(mul(e.r[k].v,buw[h]),-mul(e.r[h].v,buw[k]));br[j]=add(mul(buw[k],e.omega[h].v),-mul(buw[h],e.omega[k].v));}
  T contact_distance[D];
  for(int j=0;j<D;++j){g[0][j]=br[j];g[4][j]=-br[j];contact_distance[j]=mul(br[j],e.normal[j].v);g[3][j]=add(g[3][j],-mul(e.distance.v,br[j]));}
  g[2][0]=add(g[2][0],-component_sum<T,D>(contact_distance));
 }
}
template<class T,bool AD,int D> __global__ void forward_kernel(Inputs<T> a,Inputs<T> d,T* out){
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<a.particles;i+=int64_t(blockDim.x)*gridDim.x){
  Evaluation<Number<T,AD>,D> e;evaluate<T,AD,D>(a,d,i,e);
  for(int j=0;j<D;++j){if constexpr(AD)out[i*D+j]=e.y[j].d;else out[i*D+j]=e.y[j].v;}
 }
}
template<class T> struct Gradients {T* p[8]{};};
template<class T,int D> __global__ void reverse_rows(Inputs<T> a,const T* bar,Gradients<T> out,T* shared){
 constexpr int W=D==2?1:3,K=2*D+W+1;
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<a.particles;i+=int64_t(blockDim.x)*gridDim.x){
  T g[8][D]={};pullback<T,D>(a,i,bar,g);
  for(int k=0;k<4;++k)if(out.p[k]){const int width=k==2?1:D;for(int j=0;j<width;++j)out.p[k][i*width+j]=g[k][j];}
  if(shared){for(int j=0;j<D;++j){shared[i*K+j]=g[4][j];shared[i*K+D+j]=g[5][j];}for(int j=0;j<W;++j)shared[i*K+2*D+j]=g[6][j];shared[i*K+K-1]=g[7][0];}
 }
}
template<class T,int K> __device__ void block_sum(T (&sum)[K]){
 __shared__ T warps[K][8];const int lane=threadIdx.x%32,warp=threadIdx.x/32;
 #pragma unroll
 for(int j=0;j<K;++j){T q=sum[j];for(int offset=16;offset;offset/=2)q+=__shfl_down_sync(0xffffffff,q,offset);if(lane==0)warps[j][warp]=q;}
 __syncthreads();if(warp==0)for(int j=0;j<K;++j){T q=lane<int(blockDim.x/32)?warps[j][lane]:T(0);for(int offset=16;offset;offset/=2)q+=__shfl_down_sync(0xffffffff,q,offset);sum[j]=q;}
}
template<class T,int D> __device__ void store_group(Gradients<T> out,const T* sum,int64_t group,int64_t B,bool body){
 constexpr int W=D==2?1:3,K=2*D+W+1;
 if(body&&group<B){for(int j=0;j<D;++j){if(out.p[4])out.p[4][group*D+j]=sum[j];if(out.p[5])out.p[5][group*D+j]=sum[D+j];}if(out.p[6])for(int j=0;j<W;++j)out.p[6][group*W+j]=sum[2*D+j];}
 else if(out.p[7])out.p[7][0]=sum[K-1];
}
template<class T,int D> __global__ void reduce_rows(Inputs<T> a,const T* rows,T* partial,Gradients<T> out,int64_t tiles,int work,bool body){
 constexpr int W=D==2?1:3,K=2*D+W+1;const int64_t group=blockIdx.x/tiles,tile=blockIdx.x%tiles;
 T sum[K]={};const int64_t stop=(tile+1)*work<a.particles?(tile+1)*work:a.particles;
 for(int64_t i=tile*work+threadIdx.x;i<stop;i+=blockDim.x){
  if(body&&group<a.bodies){if(a.index[i*a.stride[10]]==group)for(int j=0;j<K-1;++j)sum[j]+=rows[i*K+j];}
  else sum[K-1]+=rows[i*K+K-1];
 }
 block_sum(sum);if(threadIdx.x==0){if(tiles==1)store_group<T,D>(out,sum,group,a.bodies,body);else for(int j=0;j<K;++j)partial[(group*tiles+tile)*K+j]=sum[j];}
}
template<class T,int D> __global__ void finish_groups(const T* partial,Gradients<T> out,int64_t B,int64_t tiles,bool body){
 constexpr int W=D==2?1:3,K=2*D+W+1;const int64_t group=blockIdx.x;T sum[K]={};
 for(int64_t tile=threadIdx.x;tile<tiles;tile+=blockDim.x)for(int j=0;j<K;++j)sum[j]+=partial[(group*tiles+tile)*K+j];
 block_sum(sum);if(threadIdx.x==0)store_group<T,D>(out,sum,group,B,body);
}
template<class T> Inputs<T> views(const Tensors& v){
 Inputs<T> a;for(int k=0;k<12;++k)if(v[k].defined()){if(k<8)a.p[k]=v[k].const_data_ptr<T>();a.stride[k]=k==7?0:v[k].stride(0);}
 if(v[8].defined())a.near=v[8].const_data_ptr<bool>();if(v[9].defined())a.covered=v[9].const_data_ptr<bool>();if(v[10].defined())a.index=v[10].const_data_ptr<int64_t>();if(v[11].defined())a.pinned=v[11].const_data_ptr<bool>();return a;
}
template<class T,int D> OptionalTensors run(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int mode,int threads){
 constexpr int W=D==2?1:3,K=2*D+W+1;auto a=views<T>(v);a.particles=v[0].size(0);a.bodies=v[4].size(0);
 const auto stream=current_stream(v[0]);const auto blocks=std::min<int64_t>(65535,(a.particles+threads-1)/threads);
 if(mode==1){
  OptionalTensors result(12);Gradients<T> g;for(int k=0;k<8;++k)if(mask&(1<<k)){result[k]=stable::new_empty(v[k],v[k].sizes());g.p[k]=result[k]->mutable_data_ptr<T>();}
  const bool body=mask&112;const int64_t groups=(body?a.bodies:0)+(g.p[7]?1:0);
  const auto rows=groups?stable::new_empty(v[0],std::vector<int64_t>{a.particles,K}):Tensor{};
  if(a.particles&&mask)reverse_rows<T,D><<<blocks,threads,0,stream>>>(a,bar->const_data_ptr<T>(),g,groups?rows.mutable_data_ptr<T>():nullptr);
  if(groups){const int work=threads*8;const int64_t tiles=std::max<int64_t>(1,a.particles/work+(a.particles%work!=0));STD_TORCH_CHECK(groups*tiles<=2147483647LL,"Contact reduction grid too large");
   const auto sums=tiles>1?stable::new_empty(v[0],std::vector<int64_t>{groups,tiles,K}):Tensor{};
   reduce_rows<T,D><<<groups*tiles,threads,0,stream>>>(a,rows.const_data_ptr<T>(),tiles>1?sums.mutable_data_ptr<T>():nullptr,g,tiles,work,body);
   if(tiles>1)finish_groups<T,D><<<groups,threads,0,stream>>>(sums.const_data_ptr<T>(),g,a.bodies,tiles,body);
  }
  return result;
 }
 auto out=stable::new_empty(v[0],v[0].sizes());if(a.particles){
  Tensors ds;for(const auto& d:directions)ds.push_back(d?*d:Tensor{});auto d=views<T>(ds);
  if(mode==0)forward_kernel<T,false,D><<<blocks,threads,0,stream>>>(a,d,out.mutable_data_ptr<T>());else forward_kernel<T,true,D><<<blocks,threads,0,stream>>>(a,d,out.mutable_data_ptr<T>());
 }
 return {out};
}
OptionalTensors cuda_products(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int mode,int D,int threads){
 const DeviceGuard guard(v[0].get_device_index());OptionalTensors out;
 if(v[0].scalar_type()==ScalarType::Float)out=D==2?run<float,2>(v,bar,directions,mask,mode,threads):run<float,3>(v,bar,directions,mask,mode,threads);
 else out=D==2?run<double,2>(v,bar,directions,mask,mode,threads):run<double,3>(v,bar,directions,mask,mode,threads);
 const auto error=cudaGetLastError();if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));return out;
}
}
