#pragma once
#include "kernels/regularization.h"
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "util/directionality.h"
#include "math/pair_ad.h"
namespace sph_native::frontend::delta {
enum Field{QRHO,RRHO,VOLUME,A,B,GA,GB,L,QGR,RGR,QGRL,RGRL,QFIELD,RFIELD,QVEL,RVEL,GRAVITY,QP,RP,FIELDS};
struct Parameters{double rho0,c0,alpha,cs,nu;int mode,scheme;bool inviscid,approach,morris,mask_field;};
struct Buffers{Tensors fields;Tensor mask,output;Parameters parameters;};
// The ordinary and differentiated density paths share this branch algebra.
template<class T,int D>SPH_HD T density_flux(T fi,T fj,T volume,const T (&dx)[D],T radius,T hi,const T (&gradient)[D],const T (&sum_gradient)[D],const T (&gravity)[D],int scheme,T rho0,T c0){
 T hydro(0);if(scheme==7){for(int d=0;d<D;++d)hydro+=gravity[d]*dx[d];hydro=rho0*hydro/(c0*c0);}
 T squared(0);if(scheme==6)for(int d=0;d<D;++d)squared+=dx[d]*dx[d];T dot(0);
 for(int d=0;d<D;++d){T psi(0);
  if(scheme==3||scheme==4)psi=-sum_gradient[d];
  else if(scheme==6)psi=-T(2)*rho0*((fj-fi)/fi)*dx[d]/(squared+T(.01)*hi*hi);
  else{const T epsilon=radius+T(1e-14)*hi;const T difference=T(2)*(fj-fi+(scheme==7?hydro:T(0)))*(dx[d]/epsilon)/epsilon;
   if(scheme==0||scheme==1)psi=-sum_gradient[d]-difference;
   else if(scheme==5)psi=sum_gradient[d]-difference;
   else psi=-difference;
  }
  dot+=psi*gradient[d];
 }
 return volume*dot;
}
template<class T,int D>SPH_HD void velocity_divide(const T (&numerator)[D],T denominator,T (&value)[D]){for(int c=0;c<D;++c)value[c]=numerator[c]/denominator;}
template<class T,bool Reverse,int Capacity,int D>SPH_HD void velocity_divide(const pair_ad::Number<T,Reverse,Capacity> (&numerator)[D],pair_ad::Number<T,Reverse,Capacity> denominator,pair_ad::Number<T,Reverse,Capacity> (&value)[D]){
 using S=pair_ad::Number<T,Reverse,Capacity>;const S inverse=S(1)/denominator;
 // One shared reciprocal contracts the vector numerator's adjoint before
 // dividing by the squared denominator, matching Warp's vector division.
 for(int c=0;c<D;++c){value[c]=numerator[c]*inverse;value[c].v=numerator[c].v/denominator.v;}
}
template<class T,int D,class P>SPH_HD void velocity_flux(T volume,T rhoi,T rhoj,const T (&dx)[D],T hi,const T (&gradient)[D],const T (&dv)[D],const P& p,T xi,T (&value)[D]){
 T squared(0),ux(0),xg(0);for(int d=0;d<D;++d){squared+=dx[d]*dx[d];ux+=dv[d]*dx[d];xg+=dx[d]*gradient[d];}
 T mu=ux/(squared+T(1e-14)*hi*hi);if(p.approach&&mu>T(0))mu=T(0);
 const T factor=p.inviscid?T(p.alpha)*T(p.cs)*hi/xi:T(2*(D+2))*T(p.nu);
 const T coefficient=volume*mu*factor;T numerator[D];for(int d=0;d<D;++d)numerator[d]=coefficient*gradient[d];velocity_divide(numerator,(rhoj+rhoi)/T(2),value);
 // Keep the overwritten contribution in the reverse trace. The reference
 // replays its zero adjoints; the ordinary JVP follows the selected map.
 if(p.morris&&!p.inviscid){const T coefficient=volume*T(p.nu)*(rhoi+rhoj)/rhoi,scale=coefficient*xg/(squared+T(.0025)*hi*hi);
  for(int d=0;d<D;++d)value[d]=scale*dv[d];
 }
}
template<class T,int D>struct Query{int64_t index;T rho,support;crk::Coefficients<T,D,true> correction;};
template<class T,int D>struct Operator {
    RowArgs<T,D> a;
    const T* f[FIELDS];const int32_t* mask;T* output;
    Parameters p;
    bool broadcast_q=false,broadcast_r=false;
    SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
    SPH_HD Query<T,D> prepare(int64_t i)const{
        return {i,f[QRHO][i],a.qh[i],crk::prepare<T,D,true>({f[A],f[B],f[GA],f[GB]},i)};
    }
    SPH_HD neighborhood::Sums<double,D> identity(const Query<T,D>&)const{return {};}
    SPH_HD void interact(const Query<T,D>& q,int64_t j,neighborhood::Neighbor,neighborhood::Sums<double,D>& out)const {
        const auto i=q.index;
        T dx[D],gradient[D],raw[D],w,radial;
        const T radius=warp_compat::displacement(a,i,j,dx),rhoj=f[RRHO][j];
        pair_kernel(a,i,j,radius,w,radial);radial*=warp_compat::gradient_scale(radius);
        if(f[A])crk::gradient(q.correction,dx,w,radial,raw);
        else for(int d=0;d<D;++d)raw[d]=radial*dx[d];
        if(f[L]) {
            for(int d=0;d<D;++d){gradient[d]=T(0);for(int c=0;c<D;++c)gradient[d]+=f[L][i*D*D+d*D+c]*raw[c];}
        }else for(int d=0;d<D;++d)gradient[d]=raw[d];
        const T volume=f[VOLUME]?f[VOLUME][j]:a.mass[j]/rhoj;
        T r2=T(0);for(int d=0;d<D;++d)r2+=dx[d]*dx[d];
        if(p.mode==0) {
            const T fi=f[QFIELD]?f[QFIELD][i]:q.rho,fj=f[RFIELD]?f[RFIELD][j]:rhoj;
            T sums[D]={},gravity[D]={};
            for(int d=0;d<D;++d){if(p.scheme==0||p.scheme==3||p.scheme==5)sums[d]=f[QGRL][i*D+d]+f[RGRL][j*D+d];else if(p.scheme==1||p.scheme==4)sums[d]=f[QGR][i*D+d]+f[RGR][j*D+d];if(p.scheme==7)gravity[d]=f[GRAVITY][i*D+d];}
            out.values[0]+=density_flux(fi,fj,volume,dx,radius,q.support,gradient,sums,gravity,p.scheme,T(p.rho0),T(p.c0));
        } else if(p.mode==1) {
            T dv[D],value[D];for(int d=0;d<D;++d)dv[d]=f[QVEL][i*D+d]-f[RVEL][j*D+d];
            velocity_flux(volume,q.rho,rhoj,dx,q.support,gradient,dv,p,T(packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel)),value);
            for(int d=0;d<D;++d)out.values[d]+=value[d];
        } else {
            const T Pi=f[QP][broadcast_q?0:i],Pj=f[RP][broadcast_r?0:j];
            T pressure=T(0);
            switch(p.scheme) {
            case 0:pressure=Pj-Pi;break;
            case 1:pressure=Pj+Pi;break;
            case 2:pressure=(Pi>=T(0)||(p.mask_field&&mask[i]==1))?Pj+Pi:Pj-Pi;break;
            case 3:pressure=Pi;break;case 4:pressure=Pj;break;
            case 5:pressure=(Pj/(rhoj*rhoj)+Pi/(q.rho*q.rho))*(q.rho*rhoj);break;
            }
            for(int d=0;d<D;++d)out.values[d]+=volume*pressure*gradient[d];
        }
    }
    SPH_HD void finish(const Query<T,D>& q,const neighborhood::Sums<double,D>& out)const {
        if(p.mode==0)output[q.index]=out.values[0];
        else for(int d=0;d<D;++d)output[q.index*D+d]=p.mode==2?-T(out.values[d])/q.rho:T(out.values[d]);
    }
};
template<class T,int D>struct Loader {
    RowArgs<T,D> a;
    SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}
    SPH_HD int64_t load(int64_t j)const{return j;}
};
template<class Executor>struct Rows {
    const Buffers& b;
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        Operator<T,D> op{};op.a=a;op.p=b.parameters;op.output=b.output.mutable_data_ptr<T>();op.mask=ptr<int32_t>(b.mask);
        for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);
        if(op.p.mode==2){op.broadcast_q=b.fields[QP].size(0)==1;op.broadcast_r=b.fields[RP].size(0)==1;}
        Executor{}(n,op,Loader<T,D>{a},a,launch);
    }
};
struct Serial {
    template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const {
        neighborhood::launch_serial_csr(n,op,loader,a,launch);
    }
};
}
