#pragma once
#include "execution/dispatch.h"
#include "kernels/kernel.h"
#include "../csrc_moments/nt_support.h"
namespace sph_native::frontend::support_tables {
template<class T,int D>struct Row {
    T *out[5];int64_t n;T minimum,maximum;int mode,kernel;
    SPH_HD void operator()(int64_t i)const {
        if(mode==0) {
            const T q=T(i)/T(n-1);out[0][i]=normalization<T,D>(kernel)*radial_shape<T,D>(q,kernel).d1;return;
        }
        const T nh=minimum+T(i)*((maximum-minimum)/(T(n)-T(1)));
        const T h=T(2),spacing=h/nh,volume=power<T,D>(spacing,D);
        constexpr double pi=3.141592653589793;
        const T ball=D==1?T(2)*h:D==2?T(pi)*h*h:T(4./3.)*T(pi)*h*h*h;
        T sum=T(0),gradient=T(0);
        for(int x=-20;x<=20;++x)for(int y=(D>=2?-20:0);y<=(D>=2?20:0);++y)for(int z=(D>=3?-20:0);z<=(D>=3?20:0);++z) {
            const T x2=T(x)*T(x)*spacing*spacing,y2=T(y)*T(y)*spacing*spacing,z2=T(z)*T(z)*spacing*spacing;
            const T radius=scalar_sqrt(x2+y2+z2),q=std::abs(radius)/h;
            const auto shape=radial_shape<T,D>(q,kernel);const T C=normalization<T,D>(kernel);
            if(q<=T(1)){sum+=shape.v*C/power<T,D>(h,D);gradient+=shape.d1*C/power<T,D>(h,D+1);}
        }
        const T dq=T(1)/nh;T q=dq,shell=T(0);
        while(q<T(1)) {
            T correction=T(2);
            if constexpr(D==2)correction=T(2)*T(pi)*q/dq;
            if constexpr(D==3)correction=T(4)*T(pi)*(q*q)/(dq*dq);
            shell+=std::abs(radial_shape<T,D>(q,kernel).d1*normalization<T,D>(kernel))*correction;q+=dq;
        }
        out[0][i]=nh;out[1][i]=support::pow(sum,T(1)/T(D));out[2][i]=support::pow(shell,T(1)/T(D));
        out[3][i]=ball/volume;out[4][i]=support::pow(std::abs(gradient)*power<T,D>(h,D+1),T(1)/T(D));
    }
};
template<class T,int D,class Launch>void typed(const Tensors& out,int mode,int kernel,double minimum,double maximum,const Launch& launch) {
    Row<T,D> row{};row.n=out[0].numel();row.mode=mode;row.kernel=kernel;row.minimum=T(minimum);row.maximum=T(maximum);
    for(int k=0;k<int(out.size());++k)row.out[k]=out[k].mutable_data_ptr<T>();launch(row.n,row);
}
template<class T,class Launch>void dimension(const Tensors& out,int D,int mode,int kernel,double minimum,double maximum,const Launch& launch) {
    switch(D){case 1:typed<T,1>(out,mode,kernel,minimum,maximum,launch);break;case 2:typed<T,2>(out,mode,kernel,minimum,maximum,launch);break;case 3:typed<T,3>(out,mode,kernel,minimum,maximum,launch);break;}
}
template<class Launch>void dispatch(const Tensors& out,int D,int mode,int kernel,double minimum,double maximum,const Launch& launch) {
    if(out[0].scalar_type()==ScalarType::Float)dimension<float>(out,D,mode,kernel,minimum,maximum,launch);
    else dimension<double>(out,D,mode,kernel,minimum,maximum,launch);
}
}
