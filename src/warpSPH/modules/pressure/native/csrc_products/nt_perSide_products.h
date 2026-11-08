#pragma once
#include "native/csrc/grid.h"
#include "kernels/regularization.h"
#include "execution/atomic.h"
#include "util/directionality.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_force_gradient.h"
#include <type_traits>
namespace sph_native::frontend::per_side_products {
constexpr int Fields=8,Slots=OUTPUT+Fields;
struct Buffers{Tensors fields,grid,bars,directions,gradients,outputs;double normalization,width;int radius,product;int64_t mask,row_start;bool deterministic;};
template<class T>struct FactorTrace:pesph_sums::QuotientTrace<T,32>{
 SPH_HD void reverse(){for(int n=this->count-1;n>=0;--n){const auto x=this->nodes[n];if(this->quotient[n]){if(x.a>=0)this->nodes[x.a].bar+=x.bar/x.da;if(x.b>=0)this->nodes[x.b].bar-=x.bar*x.db/x.da;}else{if(x.a>=0)this->nodes[x.a].bar+=warp_compat::rounded_scalar_term(x.da*x.bar);if(x.b>=0)this->nodes[x.b].bar+=warp_compat::rounded_scalar_term(x.db*x.bar);}}}
};
template<class Source,class Visit>SPH_HD void groups(const Source& src,int64_t i,Visit visit){src.each(i,0,1,[&](neighborhood::Neighbor e){visit(e,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void groups(const grid::Sources<T,D>& src,int64_t i,Visit visit){src.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product>struct Row{
 RowArgs<T,D> a;Source source;const T *f[Fields],*bars[2],*directions[Slots];T *gradients[Slots],*out[2];T normalization;int64_t rows,mask,row_start;bool deterministic;
 SPH_HD void add(int k,int64_t at,T z)const{if(mask&(int64_t(1)<<k)){if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}}
 SPH_HD T tangent(int k,int64_t at)const{return directions[k]?directions[k][at]:T(0);}
 SPH_HD T factor(int64_t at,bool reference)const{const int rho=reference?1:0,p=reference?5:4,o=reference?7:6;return f[p][at]/((f[o]?f[o][at]:T(1))*f[rho][at]*f[rho][at]);}
 SPH_HD bool factor_active(bool reference)const{return directions[OUTPUT+(reference?1:0)]||directions[OUTPUT+(reference?5:4)]||(f[reference?7:6]&&directions[OUTPUT+(reference?7:6)]);}
 SPH_HD T factor_tangent(int64_t at,bool reference)const{
  using S=pesph_sums::Scalar<T,false,32>;const int rho=reference?1:0,p=reference?5:4,o=reference?7:6;
  auto leaf=[&](int k){return S::leaf(f[k][at],tangent(OUTPUT+k,at),nullptr,OUTPUT+k,at,bool(directions[OUTPUT+k]));};
  const S r=leaf(rho),P=leaf(p),O=f[o]?leaf(o):S(1);return (P/((O*r)*r)).d;
 }
 SPH_HD void factor_reverse(int64_t at,bool reference,T seed)const{
  using S=pesph_sums::Scalar<T,true,32>;FactorTrace<T> trace;const int rho=reference?1:0,p=reference?5:4,o=reference?7:6;
  auto leaf=[&](int k){return S::leaf(f[k][at],T(0),&trace,OUTPUT+k,at,bool(mask&(int64_t(1)<<(OUTPUT+k))));};
  const S r=leaf(rho),P=leaf(p),O=f[o]?leaf(o):S(1),value=P/((O*r)*r);value.seed(seed);trace.reverse();
  for(int k=0;k<trace.inputs;++k){const auto l=trace.leaves[k];add(l.slot,l.at,trace.nodes[l.node].bar);}
 }
 template<class S>SPH_HD void raw_gradient_number(const S (&dx)[D],S h,T radius,S (&out)[D])const{
  T raw[D],g[D],H[D*D],gh[D];for(int d=0;d<D;++d)raw[d]=dx[d].v;
  pesph_force::raw_gradient<T,D>(raw,radius,h.v,a.kernel,g,H,gh,true);
  S args[D+1];for(int d=0;d<D;++d)args[d]=dx[d];args[D]=h;
  for(int d=0;d<D;++d){T partial[D+1];for(int e=0;e<D;++e)partial[e]=H[d*D+e];partial[D]=gh[d];out[d]=pesph_sums::primitive(g[d],args,partial);}
 }
 template<class S>SPH_HD void gradient_number(const S (&dx)[D],S h,T radius,S (&out)[D])const{
  if(a.support==14||a.support==15){S left[D],right[D],negative[D];raw_gradient_number(dx,h,radius,left);for(int d=0;d<D;++d)negative[d]=-dx[d];if(a.support==15)raw_gradient_number(negative,h,radius,right);else raw_gradient_number(dx,h,radius,right);for(int d=0;d<D;++d)out[d]=S(normalization)*(a.support==15?(left[d]-right[d])/S(2):(left[d]+right[d])/S(2));}
  else{raw_gradient_number(dx,a.support==13?(h+h)/S(2):h,radius,out);for(int d=0;d<D;++d)out[d]*=S(normalization);}
 }
 SPH_HD T pair(int64_t i,int64_t j,T fi,T dfi,T work_seed,T& fi_bar,T (&acc)[D],T& dwork,bool& active_work)const{
  T dx[D],gi[D],gj[D],velocity[D];const T radius=warp_compat::displacement(a,i,j,dx),mass=a.mass[j],fj=factor(j,true);
  pesph_force::gradient_value<T,D>(dx,radius,a.qh[i],a.kernel,a.support,normalization,gi);
  pesph_force::gradient_value<T,D>(dx,radius,a.rh[j],a.kernel,a.support,normalization,gj);
  T dot(0);for(int d=0;d<D;++d){velocity[d]=f[2][i*D+d]-f[3][j*D+d];dot+=warp_compat::rounded_scalar_term(velocity[d]*gi[d]);}
  const T work=mass*dot;
  if constexpr(Product==0){for(int d=0;d<D;++d)acc[d]=-mass*(fi*gi[d]+fj*gj[d]);}
  else if constexpr(Product==1){
   T bgi[D],bgj[D],negative[D],normal[D],bfi(0),bfj(0),bm=work_seed*dot;const T dot_seed=work_seed*mass;
   for(int d=0;d<D;++d){negative[d]=-(bars[0]?bars[0][i*D+d]:T(0));normal[d]=mass*negative[d];bm+=warp_compat::rounded_scalar_term((fi*gi[d]+fj*gj[d])*negative[d]);bfi+=warp_compat::rounded_scalar_term(gi[d]*normal[d]);bfj+=warp_compat::rounded_scalar_term(gj[d]*normal[d]);bgi[d]=velocity[d]*dot_seed;bgi[d]+=warp_compat::rounded_scalar_term(fi*normal[d]);bgj[d]=fj*normal[d];const T vbar=gi[d]*dot_seed;add(OUTPUT+2,i*D+d,vbar);add(OUTPUT+3,j*D+d,-vbar);}
   add(MASS,j,bm);fi_bar+=bfi;factor_reverse(j,true,bfj);
   auto scatter=[&](int d,T z){add(QX,i*D+d,z);add(RX,j*D+d,-z);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-dx[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0)){add(LO,d,winding*z);add(HI,d,-winding*z);}}};
   const T bhj=pesph_force::gradient_reverse<T,D>(dx,radius,a.rh[j],bgj,a.kernel,a.support,normalization,scatter);add(RH,j,bhj);
   const T bhi=pesph_force::gradient_reverse<T,D>(dx,radius,a.qh[i],bgi,a.kernel,a.support,normalization,scatter);add(QH,i,bhi);
  }else{
   using S=pesph_sums::Scalar<T,false,32>;
   auto leaf=[&](T value,T direction,bool active){return S::leaf(value,direction,nullptr,0,0,active);};
   S delta[D],gnum[D],hnum[D];
   for(int d=0;d<D;++d){T direction=tangent(QX,i*D+d)-tangent(RX,j*D+d);bool active=directions[QX]||directions[RX];if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-dx[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0)){direction+=winding*(tangent(LO,d)-tangent(HI,d));active=active||directions[LO]||directions[HI];}}delta[d]=leaf(dx[d],direction,active);}
   const S hi=leaf(a.qh[i],tangent(QH,i),bool(directions[QH])),hj=leaf(a.rh[j],tangent(RH,j),bool(directions[RH]));
   gradient_number(delta,hi,radius,gnum);gradient_number(delta,hj,radius,hnum);
   const S m=leaf(mass,tangent(MASS,j),bool(directions[MASS])),qf=leaf(fi,dfi,factor_active(false)),rf=leaf(fj,factor_tangent(j,true),factor_active(true));S projection(0);
   for(int d=0;d<D;++d){gnum[d].v=gi[d];hnum[d].v=gj[d];const S qv=leaf(f[2][i*D+d],tangent(OUTPUT+2,i*D+d),bool(directions[OUTPUT+2])),rv=leaf(f[3][j*D+d],tangent(OUTPUT+3,j*D+d),bool(directions[OUTPUT+3]));const S value=-m*(qf*gnum[d]+rf*hnum[d]);acc[d]=value.d;projection+=(qv-rv)*gnum[d];}
   const S work_value=m*projection;dwork=work_value.d;active_work=work_value.node>=0;
  }
  return work;
 }
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;const T fi=factor(i,false),dfi=Product==2?factor_tangent(i,false):T(0),rate_bar=bars[1]?bars[1][i]:T(0),work_seed=rate_bar*fi;
  T total[D]{},local[D]{},work(0),part(0),dwork(0),dpart(0),fi_bar(0);int64_t group=-1;bool work_active=false;
  auto flush=[&](){for(int d=0;d<D;++d){total[d]+=local[d];local[d]=T(0);}work+=part;part=T(0);dwork+=dpart;dpart=T(0);};
  groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){flush();group=current;}const auto j=edge.reference;if(j==i+row_start||!reference_allowed(a.rkind[j],a.direction))return;T value[D]{},dw(0);bool active=false;part+=pair(i,j,fi,dfi,work_seed,fi_bar,value,dw,active);if constexpr(Product!=1)for(int d=0;d<D;++d)local[d]+=value[d];if constexpr(Product==2){dpart+=dw;work_active=work_active||active;}});flush();
  if constexpr(Product==1){fi_bar+=rate_bar*work;factor_reverse(i,false,fi_bar);}
  else{for(int d=0;d<D;++d)out[0][i*D+d]=total[d];if constexpr(Product==0)out[1][i]=fi*work;else{using S=pesph_sums::Scalar<T,false,32>;const S f=S::leaf(fi,dfi,nullptr,0,0,factor_active(false)),w=S::leaf(work,dwork,nullptr,0,0,work_active);out[1][i]=(f*w).d;}}
 }
 SPH_HD void operator()(int64_t i)const{if constexpr(Product==1){if(deterministic){for(int64_t q=0;q<rows;++q)row(q);return;}}row(i);}
};
struct Rows{const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.normalization=T(b.normalization);row.deterministic=b.deterministic;for(int k=0;k<Fields;++k)row.f[k]=ptr<T>(b.fields[k]);for(int k=0;k<2;++k){row.bars[k]=ptr<T>(b.bars[k]);row.out[k]=Product!=1?b.outputs[k].mutable_data_ptr<T>():nullptr;}if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);}
 template<class T,int D,class Launch,class Source>void product(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,source);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,source);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,source);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())product(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)product(n,a,launch,neighborhood::csr_view<int64_t>(a));else product(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
