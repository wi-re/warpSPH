#include "nt_mirror_stage.h"
#include "execution/gpu.cuh"
#include <type_traits>
namespace sph_native::frontend::mirror_stage {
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
// Pointer/stride descriptors are launch arguments, not a device tensor pack.
// 64 bodies keep primal+tangent arguments below the portable 4 KiB limit.
// Larger scenes launch multiple chunks; this is not a body-count limit.
constexpr int BodyChunk=64;
template<class T> struct Inputs {
 const T* p[6]{};int64_t row[6]{},outer[2]{};
 const int32_t *kinds=nullptr,*policy=nullptr;int64_t kind_row=0,policy_row=0,N=0,B=0;
};
template<class T> struct Bodies {
 const T* normal[BodyChunk]{};const bool* covered[BodyChunk]{};
 int64_t normal_row[BodyChunk]{},cover_row[BodyChunk]{},begin=0,count=0;
};
template<class T> struct Directions {const T* normal[BodyChunk]{};int64_t row[BodyChunk]{};};
static_assert(sizeof(Inputs<double>)*2+sizeof(Bodies<double>)+sizeof(Directions<double>)+128<=4096,"Mirror launch arguments exceed portable capacity");
template<class T> __device__ T read(const Inputs<T>& a,int k,int64_t b,int64_t i,int j=0){
 if(!a.p[k])return T(0);if(k>=4)return a.p[k][0];
 const int64_t offset=(k==1?b*a.outer[0]:(k==2?b*a.outer[1]:0))+i*a.row[k]+j;
 return a.p[k][offset];
}
template<class T,bool AD> __device__ Number<T,AD> field(const Inputs<T>& a,const Inputs<T>& t,int k,int64_t b,int64_t i,int j=0){
 if constexpr(AD)return {read(a,k,b,i,j),read(t,k,b,i,j)};else return {read(a,k,b,i,j)};
}
template<class T,bool AD,int D> struct Evaluation {
 using S=Number<T,AD>;S relative[D],normal[D],projected[D],value[D],speed,effective,lap,factor;bool free=false,pinned=false,active=false;
};
template<class T,bool AD,int D> __device__ Evaluation<T,AD,D> evaluate(const Inputs<T>& a,const Inputs<T>& t,const Bodies<T>& bodies,const Directions<T>& dirs,int slot,int64_t i,bool approach){
 using S=Number<T,AD>;Evaluation<T,AD,D> e;const int64_t b=bodies.begin+slot;const int policy=a.policy[b*a.policy_row];e.free=policy&1;e.pinned=policy&2;S dot[D];
 for(int j=0;j<D;++j){
  e.relative[j]=field<T,AD>(a,t,0,b,i,j)-(e.pinned?S(T(0)):field<T,AD>(a,t,1,b,i,j));
  if(e.free){const T n=bodies.normal[slot][i*bodies.normal_row[slot]+j];
   if constexpr(AD)e.normal[j]=S(n,dirs.normal[slot]?dirs.normal[slot][i*dirs.row[slot]+j]:T(0));else e.normal[j]=S(n);
   dot[j]=e.relative[j]*e.normal[j];
  }
 }
 if(e.free){e.speed=component_sum<S,D>(dot);e.active=!approach||e.speed.v<=T(0);e.effective=e.active?e.speed:S(T(0));}
 e.lap=field<T,AD>(a,t,5,b,i)*field<T,AD>(a,t,2,b,i);
 e.factor=(field<T,AD>(a,t,4,b,i)*e.lap)/field<T,AD>(a,t,3,b,i);
 for(int j=0;j<D;++j){e.projected[j]=e.free?e.effective*e.normal[j]:e.relative[j];e.value[j]=e.factor*e.projected[j];}
 return e;
}
__device__ bool block_any(bool value){
 __shared__ bool warp_values[8];const int lane=threadIdx.x%32,warp=threadIdx.x/32;
 const bool active=__any_sync(0xffffffff,value);if(lane==0)warp_values[warp]=active;
 __syncthreads();if(warp==0){const bool result=__any_sync(0xffffffff,lane<int(blockDim.x/32)?warp_values[lane]:false);if(lane==0)warp_values[0]=result;}
 __syncthreads();return warp_values[0];
}
template<class T,bool AD,int D> __global__ void forward_kernel(Inputs<T> a,Inputs<T> t,Bodies<T> bodies,Directions<T> dirs,T* total,T* parts,bool* flags,bool approach,bool one_chunk){
 bool invalid=false;
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<a.N;i+=int64_t(blockDim.x)*gridDim.x){
  const bool fluid=a.kinds[i*a.kind_row]==0;T sum[D]={};
  for(int slot=0;slot<bodies.count;++slot){const int64_t b=bodies.begin+slot;auto e=evaluate<T,AD,D>(a,t,bodies,dirs,slot,i,approach);
   for(int j=0;j<D;++j){T y;if constexpr(AD)y=e.value[j].d;else y=e.value[j].v;sum[j]=add(sum[j],y);parts[(b*a.N+i)*D+j]=fluid?y:T(0);}
   if constexpr(!AD){bool needs;if constexpr(std::is_same_v<T,float>)needs=read(a,2,b,i)!=T(0);else needs=e.lap.v!=T(0);invalid|=e.free&&needs&&!bodies.covered[slot][i*bodies.cover_row[slot]];}
  }
  if(one_chunk)for(int j=0;j<D;++j)total[i*D+j]=fluid?sum[j]:T(0);
 }
 if constexpr(!AD){const bool bad=block_any(invalid);if(threadIdx.x==0)flags[blockIdx.x]=bad;}
}
template<class T,int D> __global__ void finish_forward(const T* parts,T* total,int64_t N,int64_t B,bool merge,const bool* flags,int64_t flag_count,bool* failure){
 if(merge)for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<N;i+=int64_t(blockDim.x)*gridDim.x){
  T sum[D]={};for(int64_t b=0;b<B;++b)for(int j=0;j<D;++j)sum[j]=add(sum[j],parts[(b*N+i)*D+j]);for(int j=0;j<D;++j)total[i*D+j]=sum[j];
 }
 if(failure&&blockIdx.x==0){bool bad=false;for(int64_t k=threadIdx.x;k<flag_count;k+=blockDim.x)bad|=flags[k];const bool invalid=block_any(bad);if(threadIdx.x==0)failure[0]=invalid;}
}
template<class T> struct Gradients {T* p[6]{};};
template<class T> struct NormalGradients {T* p[BodyChunk]{};};
template<class T,int D> __global__ void reverse_kernel(Inputs<T> a,Bodies<T> bodies,const T* total_bar,const T* parts_bar,Gradients<T> out,NormalGradients<T> normals,T* rows,bool approach){
 constexpr int K=D+3;Inputs<T> no_direction{};Directions<T> no_normals{};
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<a.N;i+=int64_t(blockDim.x)*gridDim.x){
  const bool fluid=a.kinds[i*a.kind_row]==0;
  for(int slot=0;slot<bodies.count;++slot){const int64_t b=bodies.begin+slot,offset=(b*a.N+i)*D;T gv[D]={},gn[D]={},gL(0),grho(0),gc(0),gs(0);
   if(fluid){auto e=evaluate<T,false,D>(a,no_direction,bodies,no_normals,slot,i,approach);T bar[D],gp[D],factor_terms[D];
    for(int j=0;j<D;++j){bar[j]=add(total_bar?total_bar[i*D+j]:T(0),parts_bar?parts_bar[offset+j]:T(0));gp[j]=mul(e.factor.v,bar[j]);factor_terms[j]=mul(bar[j],e.projected[j].v);}
    const T bf=component_sum<T,D>(factor_terms),rho=read(a,3,b,i),coef=read(a,4,b,i),scale=read(a,5,b,i),lap=read(a,2,b,i),bp=div(bf,rho),bl=mul(bp,coef);
    gL=mul(bl,scale);gc=mul(bp,e.lap.v);gs=mul(bl,lap);grho=div(mul(-bf,e.factor.v),rho);
    if(e.free){T speed_terms[D];for(int j=0;j<D;++j)speed_terms[j]=mul(gp[j],e.normal[j].v);const T bs=e.active?component_sum<T,D>(speed_terms):T(0);
     for(int j=0;j<D;++j){gv[j]=mul(bs,e.normal[j].v);gn[j]=add(mul(e.effective.v,gp[j]),mul(bs,e.relative[j].v));}
    }else for(int j=0;j<D;++j)gv[j]=gp[j];
   }
   if(out.p[2])out.p[2][b*a.N+i]=gL;
   for(int j=0;j<D;++j){if(out.p[1])out.p[1][offset+j]=(a.policy[b*a.policy_row]&2)?T(0):-gv[j];if(normals.p[slot])normals.p[slot][i*D+j]=gn[j];if(rows)rows[(b*a.N+i)*K+j]=gv[j];}
   if(rows){rows[(b*a.N+i)*K+D]=grho;rows[(b*a.N+i)*K+D+1]=gc;rows[(b*a.N+i)*K+D+2]=gs;}
  }
 }
}
template<class T> __device__ void sum_two(T (&sum)[2]){
 __shared__ T warps[2][8];const int lane=threadIdx.x%32,warp=threadIdx.x/32;
 for(int j=0;j<2;++j){T q=sum[j];for(int d=16;d;d/=2)q+=__shfl_down_sync(0xffffffff,q,d);if(lane==0)warps[j][warp]=q;}
 __syncthreads();if(warp==0)for(int j=0;j<2;++j){T q=lane<int(blockDim.x/32)?warps[j][lane]:T(0);for(int d=16;d;d/=2)q+=__shfl_down_sync(0xffffffff,q,d);sum[j]=q;}
}
template<class T,int D> __global__ void reduce_reverse(const T* rows,Gradients<T> out,int64_t N,int64_t B,T* partial,int64_t tiles,int work,bool scalars){
 constexpr int K=D+3;T sum[2]={};const int64_t stop=(int64_t(blockIdx.x)+1)*work<N?(int64_t(blockIdx.x)+1)*work:N;
 for(int64_t i=int64_t(blockIdx.x)*work+threadIdx.x;i<stop;i+=blockDim.x){T gv[D]={},rho(0);
  // Reverse accumulation follows the body-addition tape from last to first.
  for(int64_t b=B;b-->0;){const T* r=rows+(b*N+i)*K;for(int j=0;j<D;++j)gv[j]=add(gv[j],r[j]);rho=add(rho,r[D]);if(scalars){sum[0]=add(sum[0],r[D+1]);sum[1]=add(sum[1],r[D+2]);}}
  if(out.p[0])for(int j=0;j<D;++j)out.p[0][i*D+j]=gv[j];if(out.p[3])out.p[3][i]=rho;
 }
 if(scalars){sum_two(sum);if(threadIdx.x==0){if(tiles==1){if(out.p[4])out.p[4][0]=sum[0];if(out.p[5])out.p[5][0]=sum[1];}else{partial[blockIdx.x*2]=sum[0];partial[blockIdx.x*2+1]=sum[1];}}}
}
template<class T> __global__ void finish_scalars(const T* partial,Gradients<T> out,int64_t tiles){
 T sum[2]={};for(int64_t i=threadIdx.x;i<tiles;i+=blockDim.x)for(int j=0;j<2;++j)sum[j]=add(sum[j],partial[i*2+j]);sum_two(sum);
 if(threadIdx.x==0){if(out.p[4])out.p[4][0]=sum[0];if(out.p[5])out.p[5][0]=sum[1];}
}
template<class T> Inputs<T> views(const Tensors& v){
 Inputs<T> a;for(int k=0;k<6;++k)if(v[k].defined()){a.p[k]=v[k].const_data_ptr<T>();if(k<4)a.row[k]=v[k].stride(k==1||k==2?1:0);}
 if(v[1].defined())a.outer[0]=v[1].stride(0);if(v[2].defined())a.outer[1]=v[2].stride(0);
 if(v[6].defined()){a.kinds=v[6].const_data_ptr<int32_t>();a.kind_row=v[6].stride(0);}if(v[7].defined()){a.policy=v[7].const_data_ptr<int32_t>();a.policy_row=v[7].stride(0);}return a;
}
template<class T> Bodies<T> body_views(const Tensors& v,int64_t begin,int64_t B){
 Bodies<T> out;out.begin=begin;out.count=std::min<int64_t>(BodyChunk,B-begin);
 for(int slot=0;slot<out.count;++slot){const int64_t b=begin+slot;out.normal[slot]=v[8+b].const_data_ptr<T>();out.normal_row[slot]=v[8+b].stride(0);out.covered[slot]=v[8+B+b].const_data_ptr<bool>();out.cover_row[slot]=v[8+B+b].stride(0);}return out;
}
template<class T,int D> OptionalTensors run(const Tensors& v,const OptionalTensors& bars,const OptionalTensors& directions,const std::vector<int64_t>& indices,int mode,bool approach,int threads){
 auto a=views<T>(v);a.N=v[0].size(0);a.B=v[1].size(0);const auto stream=current_stream(v[0]);const int64_t blocks=std::min<int64_t>(65535,(a.N+threads-1)/threads),chunks=(a.B+BodyChunk-1)/BodyChunk;
 if(mode==1){
  OptionalTensors result(v.size());Gradients<T> g;
  for(auto k:indices)result[k]=stable::new_empty(v[k],v[k].sizes());for(int k=0;k<6;++k)if(result[k])g.p[k]=result[k]->mutable_data_ptr<T>();
  const bool shared=g.p[0]||g.p[3]||g.p[4]||g.p[5],scalars=g.p[4]||g.p[5];
  const auto rows=shared?stable::new_empty(v[0],std::vector<int64_t>{a.B,a.N,D+3}):Tensor{};
  if(a.N)for(int64_t begin=0;begin<a.B;begin+=BodyChunk){auto b=body_views<T>(v,begin,a.B);NormalGradients<T> ng;
   for(int slot=0;slot<b.count;++slot)if(result[8+begin+slot])ng.p[slot]=result[8+begin+slot]->mutable_data_ptr<T>();
   reverse_kernel<T,D><<<blocks,threads,0,stream>>>(a,b,bars[0]?bars[0]->const_data_ptr<T>():nullptr,bars[1]?bars[1]->const_data_ptr<T>():nullptr,g,ng,shared?rows.mutable_data_ptr<T>():nullptr,approach);
  }
  if(shared){const int work=threads*8;const int64_t tiles=std::max<int64_t>(1,(a.N+work-1)/work);STD_TORCH_CHECK(tiles<=2147483647LL,"Mirror reduction grid too large");
   const auto partial=scalars&&tiles>1?stable::new_empty(v[0],std::vector<int64_t>{tiles,2}):Tensor{};
   reduce_reverse<T,D><<<tiles,threads,0,stream>>>(rows.const_data_ptr<T>(),g,a.N,a.B,partial.defined()?partial.mutable_data_ptr<T>():nullptr,tiles,work,scalars);
   if(scalars&&tiles>1)finish_scalars<T><<<1,threads,0,stream>>>(partial.const_data_ptr<T>(),g,tiles);
  }
  return result;
 }
 auto total=stable::new_empty(v[0],v[0].sizes()),parts=stable::new_empty(v[1],v[1].sizes());
 const auto flags=mode==0?stable::new_empty(v[6],std::vector<int64_t>{chunks,blocks},ScalarType::Bool):Tensor{};
 const auto failure=mode==0?stable::new_empty(v[6],std::vector<int64_t>{},ScalarType::Bool):Tensor{};
 Tensors ds;for(const auto& t:directions)ds.push_back(t?*t:Tensor{});auto t=views<T>(ds);
 if(a.N)for(int64_t begin=0;begin<a.B;begin+=BodyChunk){auto b=body_views<T>(v,begin,a.B);Directions<T> dn;
  for(int slot=0;slot<b.count;++slot)if(ds[8+begin+slot].defined()){dn.normal[slot]=ds[8+begin+slot].const_data_ptr<T>();dn.row[slot]=ds[8+begin+slot].stride(0);}
  if(mode==0)forward_kernel<T,false,D><<<blocks,threads,0,stream>>>(a,t,b,dn,total.mutable_data_ptr<T>(),parts.mutable_data_ptr<T>(),flags.mutable_data_ptr<bool>()+(begin/BodyChunk)*blocks,approach,chunks==1);
  else forward_kernel<T,true,D><<<blocks,threads,0,stream>>>(a,t,b,dn,total.mutable_data_ptr<T>(),parts.mutable_data_ptr<T>(),nullptr,approach,chunks==1);
 }
 if(mode==0||chunks!=1)finish_forward<T,D><<<chunks==1?1:std::max<int64_t>(1,blocks),threads,0,stream>>>(parts.const_data_ptr<T>(),total.mutable_data_ptr<T>(),a.N,a.B,chunks!=1,mode==0?flags.const_data_ptr<bool>():nullptr,chunks*blocks,mode==0?failure.mutable_data_ptr<bool>():nullptr);
 return {total,parts,mode==0?std::optional<Tensor>(failure):std::nullopt};
}
OptionalTensors cuda_products(const Tensors& v,const OptionalTensors& bars,const OptionalTensors& directions,const std::vector<int64_t>& indices,int mode,bool approach,int D,int threads){
 const DeviceGuard guard(v[0].get_device_index());OptionalTensors out;
 if(v[0].scalar_type()==ScalarType::Float)out=D==2?run<float,2>(v,bars,directions,indices,mode,approach,threads):run<float,3>(v,bars,directions,indices,mode,approach,threads);
 else out=D==2?run<double,2>(v,bars,directions,indices,mode,approach,threads):run<double,3>(v,bars,directions,indices,mode,approach,threads);
 const auto error=cudaGetLastError();if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));return out;
}
}
