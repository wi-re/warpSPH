#pragma once
#include "nt_support.h"
#include "execution/atomic.h"

namespace sph_native::frontend::support {
constexpr int ProductSlots=OUTPUT+6;
template<class T,int D>struct Partial {
    T x[D]={},qh=0,rh=0,qm=0,rm=0,qr=0,rr=0,c[3]={};
};
template<class T,int D>struct PairDerivative {
    T value[2]={};Partial<T,D> d[2];int64_t coefficient=0;
    bool x_active[2]={},rh_active[2]={},qh_active[2]={true,true},coefficient_active=false,cross=false;
};
// Use the reference's custom gradient adjoint, including its near-origin
// Hessian regularization, while sharing core radial values and derivatives.
template<class T,int D>
SPH_HD void kernel_derivatives(const T (&dx)[D],T r,T h,int kernel,
    T& w,T (&g)[D],T (&wx)[D],T& wh,T (&gx)[D*D],T (&gh)[D]) {
    if(h<=T(0)||r>h)return;
    const auto f=radial_shape<T,D>(r/h,kernel);
    const T C=normalization<T,D>(kernel),hd=power<T,D>(h,D);
    const T k1=C*f.d1/(hd*h),k2=C*f.d2/(hd*h*h);
    const T eps=sizeof(T)==4?T(1e-7):T(1e-15),den=r>eps?r:eps;
    w=C*f.v/hd;wh=-C*(T(D)*f.v+(r/h)*f.d1)/(hd*h);
    for(int a=0;a<D;++a) {
        g[a]=wx[a]=dx[a]/den*k1;
        gh[a]=-dx[a]/den*C*((r/h)*f.d2+T(D+1)*f.d1)/(hd*h*h);
        for(int b=0;b<D;++b) {
            T A=dx[a]*dx[b]/(r*r+eps*eps*h*h);
            if(r/h<eps&&a==b)A=T(1);
            const T B=-dx[a]*dx[b]/(r*r*r+eps*eps*eps*h*h*h)
                       +(a==b?T(1)/(r+eps*eps*h):T(0));
            gx[a*D+b]=A*k2+B*k1;
        }
    }
}
// Derivatives of the omega pair sum: (-h_i/(D*rho_i))*m_j*dW/dh.
// Unlike the Owen gradient moment, KernelMeanSymmetric omega uses the maximum
// pair support; only SuperSymmetric averages the two dW/dh evaluations.
template<class T,int D>
SPH_HD void omega_kernel(T r,T h,int kernel,T normalization,T& value,T& dr,T& dh) {
    if(h<=T(0)||r>h)return;
    const auto f=radial_shape<T,D>(r/h,kernel);const T q=r/h;
    const T C=normalization*sph_native::normalization<T,D>(kernel),hd=power<T,D>(h,D);
    value=-C*(T(D)*f.v+q*f.d1)/(hd*h);
    dr=-C*(T(D+1)*f.d1+q*f.d2)/(hd*h*h);
    dh=C*(T(D*(D+1))*f.v+T(2*(D+1))*q*f.d1+q*q*f.d2)/(hd*h*h);
}
template<class T,int D>
SPH_HD PairDerivative<T,D> omega_pair_derivative(const Operator<T,D>& op,int64_t i,int64_t j,T (&dx)[D],T& r) {
    const auto& a=op.a;r=warp_compat::displacement(a,i,j,dx);
    PairDerivative<T,D> p{};auto& d=p.d[0];p.cross=true;
    T value=0,dr=0,dh=0,vj=0,drj=0,dhj=0;
    const bool split=a.support==15;
    omega_kernel<T,D>(r,split?a.qh[i]:a.radius(i,j),a.kernel,op.normalization,value,dr,dh);
    if(split){omega_kernel<T,D>(r,a.rh[j],a.kernel,op.normalization,vj,drj,dhj);value=(value+vj)/T(2);dr=(dr+drj)/T(2);}
    const T rhoi=op.qrho[i],mass=a.mass[j],dh_drho=-a.qh[i]/(rhoi*T(D)),scale=dh_drho*mass;
    p.value[0]=scale*value;d.qh=-mass*value/(rhoi*T(D));d.qr=-p.value[0]/rhoi;d.rm=dh_drho*value;
    const T eps=sizeof(T)==4?T(1e-7):T(1e-15),den=r>eps?r:eps;
    for(int c=0;c<D;++c)d.x[c]=scale*dr*dx[c]/den;
    p.x_active[0]=true;p.rh_active[0]=true;
    if(split){d.qh+=scale*dh/T(2);d.rh=scale*dhj/T(2);}
    else if(a.support==11)d.qh+=scale*dh;
    else if(a.support==12)d.rh=scale*dh;
    else if(a.support==13){d.qh+=scale*dh/T(2);d.rh=scale*dh/T(2);}
    else if(a.qh[i]>a.rh[j])d.qh+=scale*dh;
    else d.rh=scale*dh;
    return p;
}

template<class T,int D>
SPH_HD PairDerivative<T,D> pair_derivative(const Operator<T,D>& op,int64_t i,int64_t j,T (&dx)[D],T& r) {
    if(op.mode==0)return omega_pair_derivative(op,i,j,dx,r);
    const auto& a=op.a;r=warp_compat::displacement(a,i,j,dx);
    PairDerivative<T,D> p{};T w=0,g[D]={},wx[D]={},wh=0,gx[D*D]={},gh[D]={};
    T wj=0,gj[D]={},wxj[D]={},whj=0,gxj[D*D]={},ghj[D]={};
    const bool split=a.support==14||a.support==15;
    kernel_derivatives<T,D>(dx,r,split?a.qh[i]:a.radius(i,j),a.kernel,w,g,wx,wh,gx,gh);
    if(split) {
        kernel_derivatives<T,D>(dx,r,a.rh[j],a.kernel,wj,gj,wxj,whj,gxj,ghj);
        w=(w+wj)/T(2);
        for(int d=0;d<D;++d){g[d]=(g[d]+gj[d])/T(2);wx[d]=(wx[d]+wxj[d])/T(2);}
        for(int d=0;d<D*D;++d)gx[d]=(gx[d]+gxj[d])/T(2);
    }
    const bool active_q=a.qh[i]>T(0)&&r<=a.qh[i],active_r=a.rh[j]>T(0)&&r<=a.rh[j];
    const bool selected_r=a.support==12||a.support==13||split||
        (a.support!=11&&a.qh[i]<=a.rh[j]);
    const bool kernel_active=split?(active_q||active_r):(a.radius(i,j)>T(0)&&r<=a.radius(i,j));
    p.x_active[0]=kernel_active;p.rh_active[0]=selected_r&&(split?active_r:kernel_active);
    const T scale=T(1)/pow(a.qh[i],-T(D)),gs=T(1)/pow(a.qh[i],-T(D+1));
    T length2=0;for(int d=0;d<D;++d)length2+=g[d]*g[d];
    const T length=scalar_sqrt(length2);
    // safe_sqrt's reference adjoint stops at an exactly zero gradient norm.
    p.x_active[1]=length>T(0);p.rh_active[1]=p.rh_active[0]&&length>T(0);
    T weight=1;
    const bool cross=op.weighted&&op.qids[i]!=op.rids[j];
    p.cross=cross;
    if(cross)weight=a.mass[j]*op.qrho[i]/(op.qm[i]*op.rrho[j]);
    p.value[0]=scale*op.normalization*w;p.value[1]=gs*op.normalization*length;
    auto& v=p.d[0];auto& z=p.d[1];
    v.qh=T(D)*p.value[0]/a.qh[i];z.qh=T(D+1)*p.value[1]/a.qh[i];
    T bw=scale*op.normalization,bg[D]={};
    if(length>T(0))for(int d=0;d<D;++d)bg[d]=gs*op.normalization*g[d]/length;
    T bh=0,bhj=0;
    for(int d=0;d<D;++d) {
        v.x[d]=bw*wx[d];
        for(int c=0;c<D;++c)z.x[d]+=bg[c]*gx[c*D+d];
        bh+=bg[d]*gh[d];bhj+=bg[d]*ghj[d];
    }
    if(split){v.qh+=bw*wh/T(2);v.rh=bw*whj/T(2);z.qh+=bh/T(2);z.rh=bhj/T(2);}
    else {
        const T value_h=bw*wh;
        if(a.support==11){v.qh+=value_h;z.qh+=bh;}
        else if(a.support==12){v.rh=value_h;z.rh=bh;}
        else if(a.support==13){v.qh+=value_h/T(2);v.rh=value_h/T(2);z.qh+=bh/T(2);z.rh=bh/T(2);}
        else if(a.qh[i]>a.rh[j]){v.qh+=value_h;z.qh+=bh;}
        else {v.rh=value_h;z.rh=bh;}
    }
    if(op.tabulated) {
        z={};p.value[1]=0;p.x_active[1]=p.qh_active[1]=p.rh_active[1]=false;
        if(r>T(0)&&r/a.qh[i]<T(1)) {
            p.x_active[1]=p.qh_active[1]=p.coefficient_active=true;
            const T x=r/a.qh[i];int64_t at=int64_t(x/op.step);
            at=at<0?0:at>=op.segments?op.segments-1:at;at*=3;p.coefficient=at;
            const T raw=op.coeff[at]+(op.coeff[at+1]+op.coeff[at+2]*x)*x;
            const T sign=raw<T(0)?T(-1):T(1); // Warp abs owns zero on the positive branch.
            p.value[1]=std::abs(raw);
            const T derivative=sign*(op.coeff[at+1]+T(2)*op.coeff[at+2]*x);
            for(int d=0;d<D;++d)z.x[d]=derivative*dx[d]/(r*a.qh[i]);
            z.qh=-derivative*x/a.qh[i];z.c[0]=sign;z.c[1]=sign*x;z.c[2]=sign*x*x;
        }
    }
    for(int k=0;k<2;++k) {
        auto& d=p.d[k];
        if(cross) {d.qm=-p.value[k]*weight/op.qm[i];d.rm=p.value[k]*op.qrho[i]/(op.qm[i]*op.rrho[j]);
            d.qr=p.value[k]*a.mass[j]/(op.qm[i]*op.rrho[j]);d.rr=-p.value[k]*weight/op.rrho[j];}
        p.value[k]*=weight;d.qh*=weight;d.rh*=weight;
        for(int c=0;c<D;++c)d.x[c]*=weight;
        for(int c=0;c<3;++c)d.c[c]*=weight;
    }
    return p;
}
struct ProductBuffers {
    Buffers primal;Tensors cache,bars,gradients,tangents;
    int64_t mask;bool jvp,deterministic;
};
template<class T,int D,class Sources>struct ProductRow {
    Operator<T,D> op;Sources sources;
    const T *cache[2],*bar[2],*direction[ProductSlots];T *grad[ProductSlots],*out[2];
    int64_t mask,rows;bool jvp,deterministic;
    SPH_HD T tangent(int slot,int64_t at)const{return direction[slot]?direction[slot][at]:T(0);}
    SPH_HD void add(int slot,int64_t at,T value)const {
        if(mask&(int64_t(1)<<slot)) {
            if(deterministic)grad[slot][at]+=value;
            else add_atomic(grad[slot]+at,value);
        }
    }
    SPH_HD void row(int64_t i)const {
        if(!op.allowed(i))return;
        T factors[2]={},sums[2]={};bool visited=false;
        const int outputs=op.mode==0?1:2;
        for(int k=0;k<outputs;++k)factors[k]=op.mode==0?T(-1):pow(cache[k][i],T(1)/T(D)-T(1))/T(D);
        sources.each(i,0,1,[&](neighborhood::Neighbor edge){
            const int64_t j=edge.reference;if(!reference_allowed(op.a.rkind[j],op.a.direction))return;
            visited=true;T dx[D],r;const auto p=pair_derivative(op,i,j,dx,r);
            for(int k=0;k<outputs;++k) {
                const auto& d=p.d[k];
                if(jvp) {
                    T dot=d.qh*tangent(QH,i)+d.rh*tangent(RH,j)+d.rm*tangent(MASS,j)
                        +d.qm*tangent(OUTPUT,i)+d.qr*tangent(OUTPUT+1,i)+d.rr*tangent(OUTPUT+2,j);
                    for(int c=0;c<D;++c) {
                        T direction_x=tangent(QX,i*D+c)-tangent(RX,j*D+c);
                        if(op.a.periodic[c]) {
                            const T winding=std::round((op.a.qx[i*D+c]-op.a.rx[j*D+c]-dx[c])/(op.a.hi[c]-op.a.lo[c]));
                            direction_x+=winding*(tangent(LO,c)-tangent(HI,c));
                        }
                        dot+=d.x[c]*direction_x;
                    }
                    for(int c=0;c<3;++c)dot+=d.c[c]*tangent(OUTPUT+5,p.coefficient+c);
                    sums[k]+=dot;
                } else {
                    const T b=(bar[k]?bar[k][i]:T(0))*factors[k];
                    if(p.qh_active[k])add(QH,i,b*d.qh);
                    if(p.rh_active[k])add(RH,j,b*d.rh);
                    if(p.cross){add(MASS,j,b*d.rm);add(OUTPUT,i,b*d.qm);
                        add(OUTPUT+1,i,b*d.qr);add(OUTPUT+2,j,b*d.rr);}
                    if(p.x_active[k])for(int c=0;c<D;++c) {
                        add(QX,i*D+c,b*d.x[c]);add(RX,j*D+c,-b*d.x[c]);
                        if(op.a.periodic[c]) {
                            const T winding=std::round((op.a.qx[i*D+c]-op.a.rx[j*D+c]-dx[c])/(op.a.hi[c]-op.a.lo[c]));
                            add(LO,c,b*d.x[c]*winding);add(HI,c,-b*d.x[c]*winding);
                        }
                    }
                    if(p.coefficient_active&&k==1)for(int c=0;c<3;++c)add(OUTPUT+5,p.coefficient+c,b*d.c[c]);
                }
            }
        });
        if(jvp)for(int k=0;k<outputs;++k)out[k][i]=visited?sums[k]*factors[k]:T(0);
    }
    SPH_HD void operator()(int64_t i)const {
        if(deterministic&&!jvp){for(int64_t q=0;q<rows;++q)row(q);}
        else row(i);
    }
};
struct ProductRows {
    const ProductBuffers& b;
    template<class T,int D,class Launch,class Source>
    void launch_source(int64_t n,RowArgs<T,D> a,const Launch& launch,Source source)const {
        ProductRow<T,D,Source> row{};auto& op=row.op;op.a=a;
        op.qm=ptr<T>(b.primal.fields[0]);op.qrho=ptr<T>(b.primal.fields[1]);op.rrho=ptr<T>(b.primal.fields[2]);
        op.qids=ptr<int32_t>(b.primal.fields[3]);op.rids=ptr<int32_t>(b.primal.fields[4]);op.coeff=ptr<T>(b.primal.fields[5]);
        op.segments=b.primal.fields[5].defined()?b.primal.fields[5].numel()/3:0;
        op.step=T(b.primal.step);op.normalization=T(b.primal.normalization);
        op.mode=b.primal.mode;op.weighted=b.primal.weighted;op.tabulated=b.primal.tabulated;
        row.sources=source;row.mask=b.mask;row.rows=n;row.jvp=b.jvp;row.deterministic=b.deterministic;
        for(int k=0;k<2;++k){row.cache[k]=ptr<T>(b.cache[k]);row.bar[k]=ptr<T>(b.bars[k]);
            row.out[k]=b.jvp?b.primal.outputs[k].mutable_data_ptr<T>():nullptr;}
        for(int k=0;k<ProductSlots;++k){row.direction[k]=ptr<T>(b.tangents[k]);
            row.grad[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
        launch(b.deterministic&&!b.jvp?1:n,row);
    }
    template<class T,int D,class Launch>
    void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        if(!b.primal.grid.empty())launch_source(n,a,launch,grid::sources(a,b.primal.grid,b.primal.width,b.primal.radius));
        else if(a.neighbors.wide)launch_source(n,a,launch,neighborhood::csr_view<int64_t>(a));
        else launch_source(n,a,launch,neighborhood::csr_view<int32_t>(a));
    }
};
}
