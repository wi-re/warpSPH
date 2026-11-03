#pragma once
#include "execution/dispatch.h"
namespace sph_native::frontend::delta_updates {
template<class T,int D>struct Row {
    const T *fields[8];const int32_t* kinds;const T* keep;
    T *dx,*dv,*drho,*kin;bool* passive;int mode;
    SPH_HD void operator()(int64_t i)const {
        if(mode==0) {
            for(int d=0;d<D;++d) {
                const auto at=i*D+d;
                T value=fields[1][at]+fields[2][at];value+=fields[3][at];value+=fields[4][at];value+=fields[5][at];
                dx[at]=fields[0][at];dv[at]=value;
            }
            drho[i]=fields[6][i]+fields[7][i];passive[i]=false;
        }else {
            const bool fluid=kinds[i]==0;
            for(int d=0;d<D;++d) {
                const auto at=i*D+d;
                dx[at]=fluid?fields[0][at]:T(0);
                dv[at]=fluid?(keep?fields[1][at]*keep[i]:fields[1][at]):T(0);
            }
            drho[i]=fluid?fields[2][i]:T(0);kin[i]=fluid?fields[3][i]:T(0);
        }
    }
};
template<class T,int D,class Launch>void typed(const Tensors& f,const Tensor& kinds,const Tensor& keep,const Tensors& out,int mode,const Launch& launch) {
    Row<T,D> row{};row.mode=mode;for(int k=0;k<int(f.size());++k)row.fields[k]=ptr<T>(f[k]);
    row.dx=out[0].mutable_data_ptr<T>();row.dv=out[1].mutable_data_ptr<T>();row.drho=out[2].mutable_data_ptr<T>();
    if(mode==0)row.passive=out[3].mutable_data_ptr<bool>();else row.kin=out[3].mutable_data_ptr<T>();
    row.kinds=ptr<int32_t>(kinds);row.keep=ptr<T>(keep);
    launch(f[0].size(0),row);
}
template<class T,class Launch>void dimension(const Tensors& f,const Tensor& kinds,const Tensor& keep,const Tensors& out,int mode,const Launch& launch) {
    switch(f[0].size(1)){case 1:typed<T,1>(f,kinds,keep,out,mode,launch);break;
        case 2:typed<T,2>(f,kinds,keep,out,mode,launch);break;case 3:typed<T,3>(f,kinds,keep,out,mode,launch);break;}
}
template<class Launch>void dispatch(const Tensors& f,const Tensor& kinds,const Tensor& keep,const Tensors& out,int mode,const Launch& launch) {
    if(f[0].scalar_type()==ScalarType::Float)dimension<float>(f,kinds,keep,out,mode,launch);
    else dimension<double>(f,kinds,keep,out,mode,launch);
}
}
