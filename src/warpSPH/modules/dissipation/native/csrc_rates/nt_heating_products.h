#pragma once
#include "nt_conduction_products.h"
namespace sph_native::frontend::dissipation {
template<class S>SPH_HD S heating_pair(S volume,S signal,S speeds,S laplacian){return -S(.5)*volume*signal*speeds*laplacian;}
template<class T,int D,class Source,int Product>struct HeatingRow{
 RowArgs<T,D> a;const T* f[FIELDS];Source source;RateParameters p;T normalization;int64_t rows,mask;bool deterministic;
 const T *bar,*directions[ConductionSlots];T *gradients[ConductionSlots],*out;
 SPH_HD void add(int k,int64_t at,T value)const{if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}
 SPH_HD void pair(int64_t i,int64_t j,T (&products)[D])const{
  constexpr bool Reverse=Product==1;
  using Trace=pair_ad::Trace<T,1536>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pair_ad::Number<T,Reverse,1536>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at)->S{return f[k]?leaf(f[k][at],OUTPUT+k,at):S(0);};
  T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],squared(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];squared+=dx[d]*dx[d];}
  using std::sqrt;const S radius=sqrt(squared),hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  auto kernel=[&](const S (&delta)[D],S h,S& w,S (&g)[D]){
   T d[D];for(int c=0;c<D;++c){if constexpr(Product==0)d[c]=delta[c];else d[c]=delta[c].v;}
   T r,hv;if constexpr(Product==0){r=radius;hv=h;}else{r=radius.v;hv=h.v;}
   T value[D]={},weight=0,wx[D]={},wh=0;density_gradient_value<T,D>(d,r,hv,a.kernel,value);
   if(f[A])warp_compat::value_derivatives<T,D>(d,r,hv,a.kernel,weight,wx,wh);
   if constexpr(Product==0){w=weight;for(int c=0;c<D;++c)g[c]=value[c];}
   else{T gx[D*D]={},gh[D]={};density_gradient_partials<T,D>(d,r,hv,a.kernel,gx,gh);
    S inputs[D+1];for(int c=0;c<D;++c)inputs[c]=delta[c];inputs[D]=h;
    T partial[D+1];for(int c=0;c<D;++c)partial[c]=wx[c];partial[D]=wh;w=f[A]?pair_ad::primitive(weight,inputs,partial):S(0);
    for(int c=0;c<D;++c){for(int e=0;e<D;++e)partial[e]=gx[c*D+e];partial[D]=gh[c];g[c]=pair_ad::primitive(value[c],inputs,partial);}
   }
  };
  S w(0),g[D];if(a.support==14||a.support==15){S left[D],right[D],reverse[D],wi(0),wj(0);kernel(dx,hi,wi,left);
   if(a.support==15){for(int c=0;c<D;++c)reverse[c]=-dx[c];kernel(reverse,hj,wj,right);for(int c=0;c<D;++c)g[c]=(left[c]-right[c])/S(2);}
   else{kernel(dx,hj,wj,right);for(int c=0;c<D;++c)g[c]=(left[c]+right[c])/S(2);}w=(wi+wj)/S(2);
  }else kernel(dx,pairwise_support(hi,hj,a.support),w,g);
  w*=S(normalization);for(int c=0;c<D;++c)g[c]*=S(normalization);
  if(f[A]){const S coefficient=field(A,i),Aw=coefficient*w;S polynomial(1),Bv[D],gradA[D],gradB[D*D];
   for(int c=0;c<D;++c){Bv[c]=field(B,i*D+c);polynomial+=Bv[c]*dx[c];gradA[c]=field(GA,i*D+c);}
   for(int c=0;c<D*D;++c)gradB[c]=field(GB,i*D*D+c);
   for(int c=0;c<D;++c){S product(0);for(int e=0;e<D;++e)product+=gradB[c*D+e]*dx[e];g[c]=Aw*Bv[c]+(coefficient*polynomial)*g[c]+(polynomial*w)*gradA[c]+Aw*product;}
  }
  if(f[L]){S corrected[D];for(int c=0;c<D;++c){corrected[c]=S(0);for(int e=0;e<D;++e)corrected[c]+=field(L,i*D*D+c*D+e)*g[e];}for(int c=0;c<D;++c)g[c]=corrected[c];}
  // Warp evaluates access_optional's fallback before selecting supplied volume.
  const S fallback=leaf(a.mass[j],MASS,j)/field(RRHO,j),volume=f[VOLUME]?field(VOLUME,j):fallback;
  S vi[D],vj[D],velocity[D],ji[D*D],jj[D*D];
  for(int c=0;c<D;++c){vi[c]=field(QVEL,i*D+c);vj[c]=field(RVEL,j*D+c);velocity[c]=vi[c]-vj[c];}
  S bi(0),bj(0);{
   if(p.velocity_policy==3||p.balsara_pair){bi=field(QBALS,i);bj=field(RBALS,j);}
   if(p.velocity_policy){for(int c=0;c<D*D;++c){ji[c]=field(QJAC,i*D*D+c);jj[c]=field(RJAC,j*D*D+c);}pair_velocity<S,D>(vi,vj,ji,jj,dx,hi,hj,bi,bj,p,velocity);}
  }
  S ux(0);for(int c=0;c<D;++c)ux+=velocity[c]*dx[c];
  Pair<S> pair{radius,ux,hi,hj,field(QRHO,i),field(RRHO,j),f[QCS]?field(QCS,i):S(p.pi.cs),f[RCS]?field(RCS,j):S(p.pi.cs),
   f[QALPHA]?field(QALPHA,i):S(1),f[RALPHA]?field(RALPHA,j):S(1),f[QP]?field(QP,i):S(0),f[RP]?field(RP,j):S(0),
   S(kernel_scale<T,D>(a.kernel)),S(p.pi.correct_xi?packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel):T(1)),D,f[QP]!=nullptr};
  S rli(-1),rlj(-1),pli(-1),plj(-1);
  if(p.reconstruct){S gi[2*D],gj[2*D];for(int c=0;c<2*D;++c){gi[c]=field(QSTATE,i*2*D+c);gj[c]=field(RSTATE,j*2*D+c);}
   const S t=taper(dx,hi,hj,S(p.eta_crit),S(p.eta_fold));pair_scalar<S,D>(pair.rhoi,pair.rhoj,gi,gj,dx,t,p.limiter,rli,rlj);pair_scalar<S,D>(pair.Pi,pair.Pj,gi+D,gj+D,dx,t,p.limiter,pli,plj);
  }
  S signal=pi(pair,p.pi,false,false,rli,rlj,pli,plj);if(p.balsara_pair)signal=signal*S(.5)*(bi+bj);
  const S denominator=radius+S(1e-14)*hi;S raw_speed(0),laplacian(0);
  for(int c=0;c<D;++c){raw_speed+=(vj[c]-vi[c])*dx[c];laplacian+=g[c]*(dx[c]/denominator);}raw_speed=raw_speed/denominator;
  // Warp evaluates the raw_speed square before the reconstructed policy overwrites
  // it. Its zero-adjoint reverse replay is part of the reference contract.
  S product=raw_speed*raw_speed;if(p.velocity_policy)product=(-ux)/denominator*raw_speed;
  if constexpr(Product==1){const S unused=S(1)/denominator;(void)unused;}
  const S value=heating_pair(volume,signal,product,laplacian);for(int c=0;c<D;++c)products[c]=T(0);
  if constexpr(Product==0)products[0]=value;
  else if constexpr(Product==1){value.seed(bar?bar[i]:T(0));trace->reverse();
   for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}
  }else products[0]=value.d;

 }
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;T total[D]={},local[D]={};int64_t group=-1;
  conduction_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){for(int c=0;c<D;++c){total[c]+=local[c];local[c]=0;}group=current;}const auto j=edge.reference;
   if(reference_allowed(a.rkind[j],a.direction)){T values[D];pair(i,j,values);for(int c=0;c<D;++c)local[c]+=values[c];}
  });
  if constexpr(Product!=1)out[i]=total[0]+local[0];

 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct HeatingRows{
 const ConductionBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  HeatingRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.p=b.primal.p;row.normalization=T(b.normalization);row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.primal.output.mutable_data_ptr<T>():nullptr;
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);if constexpr(Product!=0)for(int k=0;k<ConductionSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
