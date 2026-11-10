#pragma once
#include <algorithm>
#include <cmath>
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "math/small.h"
namespace sph_native::frontend::ac_reference {
enum Field{QRHO,RRHO,QMAS,VELOCITY,PRESSURE,LAMBDA,EDGE,NORMAL,PRIOR_LAMBDA,PRIOR_EDGE,BODY,WALL_NORMAL,WALL_AVERAGE,FLUID_DIV,VELOCITY_LAP,PRESSURE_GRAD,PRESSURE_LAP,FROZEN,CELL_POS,RAW,FIELDS};
struct Parameters{double normalization,dx,dt,multiplicity,origin_x,origin_y,remap_multiplicity,gradient_epsilon;int64_t nx,ny,row_start;bool cells,freeze;int mode;bool stable,normalized,projection_clamp,cohesion_angles,cohesion_term,regularization_term,adjusted_limiter,compensated_normal;};
struct Buffers{Tensors fields,outputs;Parameters p;};
template<class T>using V=SmallVector<T,2>;template<class T>using M=SmallMatrix<T,2>;
// Warp's 2D dot expression contracts the first product on CUDA. A loop
// accumulator instead contracts the second, which changes near-cancelled
// color gradients and can flip the inherited cohesion angle cutoff.
template<class T>SPH_HD T reference_dot(V<T> a,V<T> b){
#if defined(__CUDA_ARCH__)
 if constexpr(sizeof(T)==sizeof(float))return ::fmaf(a[0],b[0],a[1]*b[1]);
 else return ::fma(a[0],b[0],a[1]*b[1]);
#else
 const volatile T first=a[0]*b[0],second=a[1]*b[1];return first+second;
#endif
}
template<class T>SPH_HD T reference_length(V<T> v){return scalar_sqrt(reference_dot(v,v));}
template<class T>SPH_HD V<T> unit(V<T> v){const T n=reference_length(v);return n>T(0)?v/n:V<T>{};}
template<class T>SPH_HD V<T> angle_direction(V<T> v){
 if(!std::isfinite(v[0])||!std::isfinite(v[1]))return {};
 const T scale=std::max(std::abs(v[0]),std::abs(v[1]));
 return scale>T(0)?unit(v/scale):V<T>{};
}
template<class T>SPH_HD V<T> source_direction(V<T> v){return v*(T(1)/reference_length(v));}
template<class T>SPH_HD T determinant(const M<T>& m){return m(0,0)*m(1,1)-m(0,1)*m(1,0);}
template<class T>SPH_HD M<T> inverse(const M<T>& m){const T d=determinant(m);if(d==T(0))return {};const T inv=T(1)/d;return M<T>{{m(1,1)*inv,-m(0,1)*inv,-m(1,0)*inv,m(0,0)*inv}};}
template<class T>SPH_HD void subtract_outer(M<T>& m,const V<T>& a,const V<T>& b){for(int d=0;d<2;++d)for(int e=0;e<2;++e)m(d,e)-=a[d]*b[e];}
template<class T>SPH_HD T minimum_eigenvalue(const M<T>& m){const T diagonal=m(0,0)-m(1,1),value=diagonal*diagonal+T(4)*m(0,1)*m(1,0);return (m(0,0)+m(1,1)-std::sqrt(value>T(0)?value:T(0)))/T(2);}
template<class T,int Mode>struct Operator{
 RowArgs<T,2> a;const T* f[FIELDS];T* out[10];Parameters p;
 struct Query{int64_t index,global;V<T> x;T R,mass,rho;int kind;};
 struct Accumulator{T scalar[12]{};V<T> vector[12]{};M<T> moment{};V<T> normal_error{};int64_t total=0,fluid=0;bool surface=false,vicinity=false;template<class R>SPH_HD void reduce(const R&)const{}};
 SPH_HD bool allowed(int64_t i)const{if constexpr(Mode==1||Mode>=3)return a.qkind[i]==0;return true;}
 SPH_HD Query prepare(int64_t i)const{return {i,i+p.row_start,load_vector<T,2>(a.qx,i),a.qh[i],f[QMAS][i],f[QRHO][i],a.qkind[i]};}
 SPH_HD T W(T radius,T h)const{
  if(a.kernel==0){
   const T q=radius/h;if(q>T(1))return T(0);
   const T t=std::clamp(T(1)-q,T(0),T(1)),C=T(7)/T(3.141592653589793);
   // Qualified Warp polynomial/division order, not the shared reciprocal cache.
   return (((t*t)*t)*t*(T(1)+T(4)*q)*C/(h*h))*T(p.normalization);
  }
  T w,g;kernel_pair_value<T,2>(radius,h,a.kernel,w,g);return w*T(p.normalization);
 }
 SPH_HD V<T> gradient(const V<T>& dx,T radius,T h)const{
  if(a.kernel==0){
   const T q=radius/h;if(q>T(1))return {};
   const T t=std::clamp(T(1)-q,T(0),T(1)),C=T(7)/T(3.141592653589793);
   const T derivative=(-T(20)*q)*((t*t)*t),normalization=C/((h*h)*h);
   const T epsilon=T(p.gradient_epsilon);
   return ((dx/std::max(radius,epsilon))*(derivative*normalization))*T(p.normalization);
  }
  T w,g;kernel_pair_value<T,2>(radius,h,a.kernel,w,g);return dx*(g*T(p.normalization)*warp_compat::gradient_scale(radius));
 }
 SPH_HD bool source_pair(V<T> x,V<T> old,T R,T ox,T oy,int64_t nx,int64_t ny,int width)const{
  const int64_t ix=int64_t(std::floor((x[0]-ox)/R)),iy=int64_t(std::floor((x[1]-oy)/R)),jx=int64_t(std::floor((old[0]-ox)/R)),jy=int64_t(std::floor((old[1]-oy)/R));const int64_t dx=(jx-ix)&(nx-1),dy=(jy-iy)&(ny-1);return (dx<=width||dx>=nx-width)&&(dy<=width||dy>=ny-width);
 }
 SPH_HD T displacement(int64_t i,int64_t j,V<T>& dx)const{
  if(!p.stable){warp_compat::displacement(a,i,j,dx.values);return reference_length(dx);}
  // Match the qualified ACSPH policy, including its half-box convention.
  for(int d=0;d<2;++d){dx[d]=a.qx[i*2+d]-a.rx[j*2+d];if(a.periodic[d]){
   const T span=a.hi[d]-a.lo[d],half=span/T(2);
   if(dx[d]>=half||dx[d]<-half)dx[d]-=scalar_floor((dx[d]+half)/span)*span;
  }}return reference_length(dx);
 }
 SPH_HD Accumulator identity(const Query& q)const{Accumulator s{};
  if constexpr(Mode==2){s.scalar[0]=T(1.05)*q.R;s.scalar[1]=f[EDGE][q.global];}
  if constexpr(Mode==3){const T R=q.R/T(2);s.scalar[0]=R;s.vicinity=f[EDGE][q.global]==T(1);if(f[EDGE][q.global]==T(0)){s.scalar[5]=W(T(0),q.R)*q.mass/q.rho;s.scalar[6]=f[LAMBDA][q.global]*s.scalar[5];}s.scalar[7]=W(T(p.dx),R);}
  return s;
 }
 SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,Accumulator& s)const{
  const auto i=q.index,qi=q.global;if(qi==j||a.rkind[j]==2)return;V<T> dx{};const T distance=displacement(i,j,dx),d2=reference_dot(dx,dx);const auto xj=load_vector<T,2>(a.rx,j);const T rhoj=f[RRHO][j],volume=a.mass[j]/rhoj;const int kind=a.rkind[j];
  if constexpr(Mode==7){if(p.cells&&!source_pair(q.x,load_vector<T,2>(f[CELL_POS],j),q.R,T(-.05),T(-.05),1024,512,1))return;}
  if constexpr(Mode==3){if(p.cells&&!source_pair(q.x,load_vector<T,2>(f[CELL_POS],j),q.R/T(2),T(-.05),T(-.05),1024,512,2))return;}
  else if constexpr(Mode<=2||Mode==8){if(p.cells&&!source_pair(q.x,load_vector<T,2>(f[CELL_POS],j),q.R,T(p.origin_x),T(p.origin_y),p.nx,p.ny,1))return;}
  if constexpr(Mode==0){if(d2>=q.R*q.R)return;const auto g=gradient(dx,distance,q.R)*volume;const auto vi=load_vector<T,2>(f[VELOCITY],qi),vj=load_vector<T,2>(f[VELOCITY],j);
   if(kind==0){const T weight=W(distance,q.R)*volume;s.scalar[0]+=weight;s.scalar[1]+=(f[PRESSURE][j]+rhoj*reference_dot(load_vector<T,2>(f[BODY],qi),dx))*weight;s.vector[0]+=vj*weight;s.vector[1]+=xj*weight;const T l=T(2)*(f[PRIOR_LAMBDA][j]-T(.5));s.scalar[2]+=(l>T(0)?l:T(0))*weight;s.surface=s.surface||f[PRIOR_EDGE][j]==T(1);s.scalar[3]+=reference_dot(vj-vi,g);s.vector[3]+=g*(reference_dot(vi-vj,dx)/(d2+T(.01)*(q.R/T(2))*(q.R/T(2))));}
   if(kind==1)s.vector[2]=s.vector[2]-g/volume;
  }else if constexpr(Mode==1||Mode==4||Mode==8){if(d2>=q.R*q.R)return;const auto g=gradient(dx,distance,q.R)*volume;subtract_outer(s.moment,dx,g);if constexpr(Mode==8){
    if(p.compensated_normal){
     // Neumaier summation of the same FP32 pair gradients. The correction is
     // also FP32; no normal threshold or matrix/pressure arithmetic changes.
     for(int d=0;d<2;++d){const T value=-g[d],old=s.vector[0][d],next=old+value;
      s.normal_error[d]+=std::abs(old)>=std::abs(value)?(old-next)+value:(value-next)+old;s.vector[0][d]=next;}
    }else s.vector[0]=s.vector[0]-g;
   }else s.vector[0]=s.vector[0]-g;
   if constexpr(Mode==1||Mode==8){s.vector[1]+=(f[PRESSURE][j]-f[PRESSURE][qi])*g;if(distance>T(.01)*(q.R/T(2)))s.scalar[0]+=T(2)*(f[PRESSURE][qi]-f[PRESSURE][j])*reference_dot(dx,g)/d2;}
  }else if constexpr(Mode==2){if(d2>=q.R*q.R)return;const auto g=gradient(dx,distance,q.R)*volume,vi=load_vector<T,2>(f[VELOCITY],qi);auto vj=load_vector<T,2>(f[VELOCITY],j),physical=vj;
   if(kind==1){const auto n=load_vector<T,2>(f[WALL_NORMAL],j),t=V<T>{{n[1],-n[0]}},average=load_vector<T,2>(f[WALL_AVERAGE],j);physical=n*reference_dot(vj,n)+t*reference_dot(vi,t);vj=n*(T(2)*reference_dot(load_vector<T,2>(f[VELOCITY],j),n)-reference_dot(average,n))+t*reference_dot(average,t);if(distance<s.scalar[0])s.scalar[0]=distance;}
   const auto vab=vi-physical;s.scalar[2]+=reference_dot(vj-vi,g);s.vector[0]=s.vector[0]-(f[PRESSURE][qi]+f[PRESSURE][j])*g/q.rho;
   if(distance>T(.01)*(q.R/T(2))){s.vector[1]+=T(8)*reference_dot(vab,dx)*g/d2;auto grad=(load_vector<T,2>(f[PRESSURE_GRAD],qi)+load_vector<T,2>(f[PRESSURE_GRAD],j))*T(.5);if(kind==1)grad=load_vector<T,2>(f[PRESSURE_GRAD],qi);s.scalar[3]+=T(2)*((f[PRESSURE][qi]-f[PRESSURE][j])-reference_dot(grad,dx))*reference_dot(dx,g)/d2;}
   const T den=d2+T(1e-6)*(q.R/T(2))*(q.R/T(2));s.vector[3]+=reference_dot(vab,dx)*g/den;s.vector[4]+=reference_dot(load_vector<T,2>(f[VELOCITY_LAP],qi)-load_vector<T,2>(f[VELOCITY_LAP],j),dx)*g/den;
   if(kind==0){s.vector[2]+=(f[FLUID_DIV][qi]+f[FLUID_DIV][j])*g;if(f[EDGE][j]==T(1)&&s.scalar[1]!=T(1))s.scalar[1]=T(2);}
   const T pressure=std::abs(f[PRESSURE][qi]+f[PRESSURE][j]);if(pressure>T(1e-5))s.scalar[4]+=std::abs(f[PRESSURE_LAP][j]-f[PRESSURE_LAP][qi])/pressure;
  }else if constexpr(Mode==3){
   const T R=q.R/T(2),sr=R/T(2),v=volume*T(p.multiplicity),lambda=f[LAMBDA][qi],dx0=T(p.dx);const auto vi=load_vector<T,2>(f[VELOCITY],qi),vj=load_vector<T,2>(f[VELOCITY],j);
   if(distance<q.R){if(f[EDGE][j]==T(0)){const T w=W(distance,q.R)*v;s.scalar[6]+=f[LAMBDA][j]*w;s.scalar[5]+=w;}s.vector[2]+=(f[LAMBDA][j]-lambda)*gradient(dx,distance,q.R)*v;if(f[EDGE][j]==T(1)){const T cosine=reference_dot(load_vector<T,2>(f[NORMAL],qi),load_vector<T,2>(f[NORMAL],j));T angle=T(0);if(p.cohesion_angles){const auto na=angle_direction(load_vector<T,2>(f[NORMAL],qi)),nb=angle_direction(load_vector<T,2>(f[NORMAL],j));angle=T(3.141592653589793);if(reference_dot(na,na)>T(0)&&reference_dot(nb,nb)>T(0))angle=std::acos(std::clamp(reference_dot(na,nb),T(-1),T(1)));}else if(cosine>=T(-1)&&cosine<=T(1))angle=std::acos(cosine);if(angle>s.scalar[2])s.scalar[2]=angle;}}
   if(distance<R){++s.total;const T weight=W(distance,R)*v,w=W(distance,R);const auto grad=gradient(dx,distance,R)*v;s.vector[0]+=(T(1)+T(.2)*std::pow(w/s.scalar[7],T(4)))*grad;s.vector[1]+=(f[LAMBDA][j]-lambda)*grad;auto remap_grad=grad;if(p.remap_multiplicity!=p.multiplicity)remap_grad=gradient(dx,distance,R)*(volume*T(p.remap_multiplicity));s.vector[3]+=(f[PRESSURE][j]-f[PRESSURE][qi])*remap_grad;for(int d=0;d<2;++d)s.vector[4][d]+=(vj[d]-vi[d])*remap_grad[d];subtract_outer(s.moment,dx,grad);s.scalar[3]+=f[PRESSURE][j]*weight;s.scalar[4]+=weight;
    if(kind==0){++s.fluid;if(distance>T(0)){const T u=std::abs(reference_dot(vi-vj,dx/distance));if(u>s.scalar[1])s.scalar[1]=u;}if(f[EDGE][j]==T(1)){s.vicinity=true;if(distance<s.scalar[0])s.scalar[0]=distance;}}
    if(kind==1&&distance<T(.9)*dx0&&distance>T(0)){s.vector[5]+=T(p.multiplicity)*a.mass[j]*(distance-T(.9)*dx0)*dx/distance;s.scalar[8]+=T(p.multiplicity)*a.mass[j];}}
  }else if constexpr(Mode==5||Mode==7){if(f[LAMBDA][qi]>T(.75)||f[LAMBDA][qi]<T(.2))return;
   const T scan=q.R/T(4);const bool inside=Mode==7?d2<scan*scan:distance<scan;
   if(inside&&distance>T(.0005)*q.R){auto normal=unit(load_vector<T,2>(f[NORMAL],qi)),direction=-dx/distance;
    if constexpr(Mode==7){normal=p.normalized?angle_direction(load_vector<T,2>(f[NORMAL],qi)):source_direction(load_vector<T,2>(f[NORMAL],qi));direction=p.normalized?angle_direction(-dx):source_direction(-dx);}
    const T cosine=reference_dot(normal,direction);if(p.normalized?std::acos(std::clamp(cosine,T(-1),T(1)))<T(.7853981633974483):(std::abs(cosine)<T(1)&&std::acos(cosine)<T(.7853981633974483)))s.surface=true;
   }}
  else if constexpr(Mode==6){if(distance<q.R&&kind==0&&f[RAW][j]==T(1))s.surface=true;}
 }
 SPH_HD void finish(const Query& q,const Accumulator& s)const{
  const auto i=q.index,qi=q.global;
  if constexpr(Mode==0){out[0][i]=f[PRESSURE][qi];store_vector(out[1],i,V<T>{});store_vector(out[2],i,V<T>{});out[3][i]=q.kind==0?s.scalar[3]:T(0);store_vector(out[4],i,s.vector[3]);
   if(q.kind==1){auto normal=s.vector[2];if(reference_length(normal)>T(1e-6)){normal=unit(normal);if(s.scalar[0]>T(0)&&reference_dot(normal,s.vector[1]/s.scalar[0]-q.x)<T(0))normal=-normal;store_vector(out[1],i,normal);}T pressure=T(0);if(s.scalar[0]>T(0)){pressure=s.scalar[1]/s.scalar[0];if(s.surface&&pressure<T(0))pressure*=s.scalar[2]/s.scalar[0];store_vector(out[2],i,s.vector[0]/s.scalar[0]);}out[0][i]=pressure;}
  }else if constexpr(Mode==1||Mode==4||Mode==8){T lambda=q.kind==0?T(0):T(1);auto normal=s.vector[0],grad=s.vector[1];if constexpr(Mode==8){normal+=s.normal_error;store_vector(out[4],i,normal);store_vector(out[5],i,V<T>{{s.moment(0,0),s.moment(0,1)}});store_vector(out[6],i,V<T>{{s.moment(1,0),s.moment(1,1)}});store_vector(out[7],i,grad);}if(q.kind==0&&std::abs(determinant(s.moment))>T(1e-6)){lambda=minimum_eigenvalue(s.moment);const auto inv=inverse(s.moment);normal=inv*normal;grad=inv*grad;}out[0][i]=lambda;store_vector(out[1],i,reference_length(normal)>T(1e-6)?unit(normal):V<T>{});if constexpr(Mode==1||Mode==8){store_vector(out[2],i,grad);out[3][i]=s.scalar[0];}
  }else if constexpr(Mode==2){out[0][i]=s.scalar[2];for(int k=0;k<5;++k)store_vector(out[k+1],i,s.vector[k]);out[6][i]=s.scalar[0];out[7][i]=s.scalar[3];out[8][i]=p.freeze?f[FROZEN][qi]:s.scalar[4]*T(.1)*(q.R/T(2))*(q.R/T(2));out[9][i]=s.scalar[1];
  }else if constexpr(Mode==3){
   store_vector(out[0],i,V<T>{});store_vector(out[1],i,V<T>{});out[2][i]=f[PRESSURE][qi];store_vector(out[3],i,load_vector<T,2>(f[VELOCITY],qi));out[4][i]=T(0);store_vector(out[5],i,s.vector[3]);store_vector(out[6],i,s.vector[4]);out[7][i]=T(1);if(q.kind!=0)return;if(s.total==0){out[2][i]=T(0);return;}
   const auto collision=-s.vector[5]/(q.mass+s.scalar[8]);if(s.fluid==0){store_vector(out[0],i,collision);return;}out[4][i]=T(1);const T R=q.R/T(2),sr=R/T(2),lambda=f[LAMBDA][qi],dx=T(p.dx),ratio=R/dx,beta0=ratio*ratio*ratio;T beta=beta0,surface_distance=s.scalar[0];const bool edge=f[EDGE][qi]==T(1);auto outward=V<T>{};if(s.vicinity&&std::abs(determinant(s.moment))>T(1e-8))outward=-unit(inverse(s.moment)*s.vector[1]);T average=T(1);if(s.scalar[5]>T(1e-6))average=s.scalar[6]/s.scalar[5];out[7][i]=average;
   if(surface_distance<R)beta=T(1)+surface_distance*(beta0-T(1))/R;if(edge){beta=T(1);surface_distance=T(0);}auto raw=T(.5)*ratio*unit(s.vector[0]);if(reference_length((p.adjusted_limiter?beta:beta0)*R*s.vector[0])<T(.5)*ratio)raw=beta*R*s.vector[0];raw=raw*(-T(.2)*s.scalar[1]*T(p.dt));if(lambda<T(.4))raw=V<T>{};
   auto cohesion=T(5)*sr*unit(s.vector[2])*(T(1)-(average<T(1)?average:T(1)));if(!s.vicinity||lambda<T(.3)||s.scalar[2]>T(.3*3.141592653589793))cohesion=V<T>{};T magnitude=reference_length(cohesion);cohesion=magnitude>T(1e-10)?(magnitude<T(.01)*sr?magnitude:T(.01)*sr)*unit(cohesion):V<T>{};
   if(s.vicinity&&reference_dot(unit(outward),unit(raw))>=T(0)){const T sigma=surface_distance<dx?(p.projection_clamp?std::clamp(T(1)-surface_distance/dx,T(0),T(1)):T(1)):T(0);raw=raw-sigma*reference_dot(raw,outward)*outward;}if(!p.cohesion_term)cohesion=V<T>{};if(!p.regularization_term)raw=V<T>{};auto shift=raw*lambda*lambda+cohesion;magnitude=reference_length(shift);shift=magnitude>T(1e-10)?(magnitude<T(.05)*sr?magnitude:T(.05)*sr)*unit(shift):V<T>{};shift+=collision;store_vector(out[0],i,shift);store_vector(out[1],i,shift);
   T pressure=f[PRESSURE][qi]+reference_dot(shift,s.vector[3]);auto velocity=load_vector<T,2>(f[VELOCITY],qi);for(int d=0;d<2;++d)velocity[d]+=shift[d]*s.vector[4][d];store_vector(out[3],i,velocity);if(s.scalar[4]>T(.1)&&!s.vicinity){const T mean=s.scalar[3]/s.scalar[4];if(std::abs(f[PRESSURE][qi])>T(200)*std::abs(mean))pressure=mean;}if(edge&&lambda<T(.1))pressure=T(0);out[2][i]=pressure;
  }else if constexpr(Mode==5||Mode==7)out[0][i]=q.kind!=0||f[LAMBDA][qi]>T(.75)?T(0):(f[LAMBDA][qi]<T(.2)?T(1):(s.surface?T(0):T(1)));
  else if constexpr(Mode==6)out[0][i]=q.kind!=0||f[RAW][qi]==T(1)?f[RAW][qi]:(s.surface?T(2):f[RAW][qi]);
 }
};
struct Loader{SPH_HD bool allowed(int64_t)const{return true;}SPH_HD int64_t load(int64_t j)const{return j;}};
struct Rows{const Buffers& b;template<class T,int Mode,class Launch>void typed(int64_t n,RowArgs<T,2> a,const Launch& launch)const{Operator<T,Mode> op{};op.a=a;op.p=b.p;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);for(size_t k=0;k<b.outputs.size();++k)op.out[k]=b.outputs[k].mutable_data_ptr<T>();neighborhood::launch_serial_csr(n,op,Loader{},a,launch);}template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{if constexpr(D==2)switch(b.p.mode){case 0:typed<T,0>(n,a,launch);break;case 1:typed<T,1>(n,a,launch);break;case 2:typed<T,2>(n,a,launch);break;case 3:typed<T,3>(n,a,launch);break;case 4:typed<T,4>(n,a,launch);break;case 5:typed<T,5>(n,a,launch);break;case 6:typed<T,6>(n,a,launch);break;case 7:typed<T,7>(n,a,launch);break;case 8:typed<T,8>(n,a,launch);break;}}};
}
