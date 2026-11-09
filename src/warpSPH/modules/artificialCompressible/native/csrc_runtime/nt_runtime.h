#pragma once
#include "execution/dispatch.h"
#include "math/small.h"

namespace sph_native::frontend::ac_runtime {
// Warp's CPU scalar path rounds each product. CUDA retains the established
// fuse_fp=True contraction policy. Keep this local to temporal arithmetic.
template<class T>SPH_HD T temporal_product(T a,T b){
#if defined(__CUDA_ARCH__)
    return a*b;
#else
    volatile T product=a*b;
    return product;
#endif
}
// Scalar order matches the qualified Warp BDF/RK kernels. No reassociated sums.
template<class T> struct Arithmetic {
    const T *a,*b,*c,*d;
    T *out,u,v,w;
    int mode;
    SPH_HD void operator()(int64_t i)const {
        switch(mode){
        case 0: out[i]=a[i]+temporal_product(u,b[i]);break;
        case 1: out[i]=temporal_product(a[i],u)+temporal_product(b[i],v)+temporal_product(c[i],w);break;
        case 2: out[i]=temporal_product(u,a[i]-b[i])-temporal_product(v,b[i]-c[i]);break;
        case 3: out[i]=temporal_product(u,a[i])-temporal_product(v,b[i]);break;
        case 4: {const T increment=temporal_product(u,b[i])+temporal_product(v,c[i])+temporal_product(w,d[i]);out[i]=a[i]+increment;break;}
        }
    }
};
template<class T,class Launch>void arithmetic_typed(const Tensors& input,const std::vector<double>& c,int mode,const Tensor& out,const Launch& launch){
    Arithmetic<T> op{};op.a=ptr<T>(input[0]);op.b=ptr<T>(input[1]);
    op.c=input.size()>2?ptr<T>(input[2]):nullptr;op.d=input.size()>3?ptr<T>(input[3]):nullptr;
    op.out=out.mutable_data_ptr<T>();op.u=T(c[0]);op.v=c.size()>1?T(c[1]):T(0);op.w=c.size()>2?T(c[2]):T(0);op.mode=mode;
    launch(out.numel(),op);
}

// Stable filtering preserves candidate order and duplicates; row capacity and
// offsets are unchanged. The discarded tail is never read by pair operators.
template<class T>struct Selection {
    const T *positions,*supports,*cells;
    const int32_t *kinds,*counts;
    int32_t *out_counts;
    IndexView offsets,neighbors,out_neighbors;
    bool source_cells;
    SPH_HD bool keep(int64_t i,int64_t j)const{
        if(i==j||kinds[j]==2)return false;
        const T R=supports[i];
        if(source_cells){
            const int32_t ix=int32_t(scalar_floor((positions[2*i]+T(.05))/R));
            const int32_t iy=int32_t(scalar_floor((positions[2*i+1]+T(.05))/R));
            const int32_t jx=int32_t(scalar_floor((cells[2*j]+T(.05))/R));
            const int32_t jy=int32_t(scalar_floor((cells[2*j+1]+T(.05))/R));
            const int32_t dx=(jx-ix)&1023,dy=(jy-iy)&511;
            if(!((dx<=1||dx>=1023)&&(dy<=1||dy>=511)))return false;
        }
        const T x=positions[2*i]-positions[2*j],y=positions[2*i+1]-positions[2*j+1];
        return !(x*x+y*y>=R*R); // Preserve the qualified NaN rejection policy.
    }
    SPH_HD void operator()(int64_t i)const{
        const int64_t begin=offsets[i];int32_t accepted=0;
        for(int32_t n=0;n<counts[i];++n){const int64_t j=neighbors[begin+n];if(keep(i,j))out_neighbors.set(begin+accepted++,j);}
        out_counts[i]=accepted;
    }
};
template<class T>Selection<T> selection(const Tensors& t,bool cells){
    return {ptr<T>(t[0]),ptr<T>(t[1]),ptr<T>(t[3]),ptr<int32_t>(t[2]),ptr<int32_t>(t[5]),
        t[7].mutable_data_ptr<int32_t>(),index_view(t[4]),index_view(t[6]),index_view(t[8]),cells};
}
}
