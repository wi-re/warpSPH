#pragma once
#include "grid.h"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::grid {
struct Cooperative {
    template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch,
                    const Tensors& g,double width,int radius)const {
        if(g.empty())neighborhood::launch_cooperative_csr(n,op,loader,a,launch);
        else neighborhood::launch_cooperative_row<1>(n,op,sources(a,g,width,radius),loader,launch);
    }
};
}
