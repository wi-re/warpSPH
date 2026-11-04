#pragma once
#include "execution/dispatch.h"
#include "mfm/native/csrc_mfm/nt_mfm_pair.h"
namespace sph_native::frontend::meshless_primitives {
template<class T,int D>struct Row {
    const T *q,*volume,*rho,*pressure,*gamma;T *out[4];
    int mode;bool broadcast,floor_pressure;T nngb,ball;
    SPH_HD void operator()(int64_t i)const {
        const T g=gamma[broadcast?0:i];
        if(mode==0) {
            const T mass=q[i*(D+2)],density=mass/volume[i];T speed2=T(0);
            for(int d=0;d<D;++d){const T v=q[i*(D+2)+d+1]/mass;out[1][i*D+d]=v;speed2+=v*v;}
            const T kinetic=T(.5)*speed2;
            T p=(g-T(1))*density*(q[i*(D+2)+D+1]/mass-kinetic);
            if(floor_pressure)p=mfm::maximum(p,T(1e-30));
            out[0][i]=density;out[2][i]=p;out[3][i]=q[i*(D+2)+D+1]/mfm::maximum(mass,T(1e-30))-kinetic;
        }else {
            const T v=nngb*volume[i]/ball;
            T support;
            if constexpr(D==1)support=v;
            else if constexpr(D==2)support=scalar_sqrt(v);
            else support=mfm::scalar_power(v,T(1)/T(D));
            const T density=mfm::maximum(rho[i],T(1e-30));
            out[0][i]=support;out[1][i]=scalar_sqrt(g*pressure[i]/density);
            out[2][i]=pressure[i]/mfm::scalar_power(density,g);
        }
    }
};
template<class T,int D,class Launch>void typed(const Tensors& f,const Tensors& out,int mode,bool floor_pressure,double nngb,double ball,const Launch& launch) {
    Row<T,D> row{};row.mode=mode;row.floor_pressure=floor_pressure;row.nngb=T(nngb);row.ball=T(ball);
    row.q=mode==0?ptr<T>(f[0]):nullptr;row.volume=ptr<T>(f[mode==0?1:0]);
    row.rho=mode==1?ptr<T>(f[1]):nullptr;row.pressure=mode==1?ptr<T>(f[2]):nullptr;
    row.gamma=ptr<T>(f.back());row.broadcast=f.back().numel()==1;
    for(int k=0;k<int(out.size());++k)row.out[k]=out[k].mutable_data_ptr<T>();
    launch(f[0].size(0),row);
}
template<class T,class Launch>void dimension(const Tensors& f,const Tensors& out,int D,int mode,bool floor_pressure,double nngb,double ball,const Launch& launch) {
    switch(D){case 1:typed<T,1>(f,out,mode,floor_pressure,nngb,ball,launch);break;
        case 2:typed<T,2>(f,out,mode,floor_pressure,nngb,ball,launch);break;
        case 3:typed<T,3>(f,out,mode,floor_pressure,nngb,ball,launch);break;}
}
template<class Launch>void dispatch(const Tensors& f,const Tensors& out,int D,int mode,bool floor_pressure,double nngb,double ball,const Launch& launch) {
    if(f[0].scalar_type()==ScalarType::Float)dimension<float>(f,out,D,mode,floor_pressure,nngb,ball,launch);
    else dimension<double>(f,out,D,mode,floor_pressure,nngb,ball,launch);
}
}
