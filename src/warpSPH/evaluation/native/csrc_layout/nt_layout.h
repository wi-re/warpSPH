#pragma once
#include "execution/dispatch.h"
#include <cmath>
namespace sph_native::frontend::layout {
template<class T,int D>struct Row{const T *positions,*lo,*hi;const bool* periodic;int64_t* keys;int bits;
 SPH_HD void operator()(int64_t i)const{int32_t cell[3]{};const int32_t resolution=int32_t(1)<<bits;for(int d=0;d<D;++d){T unit=(positions[i*D+d]-lo[d])/(hi[d]-lo[d]);if(periodic[d])unit-=std::floor(unit);const T scaled=std::floor(unit*T(resolution));
  // Clamp before conversion as well: finite positions can exceed int32's
  // representable intermediate coordinate, but the final cell is bounded.
  cell[d]=scaled<T(0)?0:(scaled>T(resolution-1)?resolution-1:int32_t(scaled));}
 uint64_t key=0;for(int bit=0;bit<21;++bit)for(int d=0;d<3;++d)key|=uint64_t((uint32_t(cell[d])>>bit)&1u)<<(3*bit+d);keys[i]=int64_t(key);}
};
template<class T,int D,class Launch>void typed(const Tensors& f,Tensor& out,int bits,const Launch& launch){launch(f[0].size(0),Row<T,D>{ptr<T>(f[0]),ptr<T>(f[1]),ptr<T>(f[2]),ptr<bool>(f[3]),out.mutable_data_ptr<int64_t>(),bits});}
template<class T,class Launch>void dimension(const Tensors& f,Tensor& out,int bits,const Launch& launch){switch(f[0].size(1)){case 1:typed<T,1>(f,out,bits,launch);break;case 2:typed<T,2>(f,out,bits,launch);break;case 3:typed<T,3>(f,out,bits,launch);break;}}
template<class Launch>void dispatch(const Tensors& f,Tensor& out,int bits,const Launch& launch){if(f[0].scalar_type()==ScalarType::Float)dimension<float>(f,out,bits,launch);else dimension<double>(f,out,bits,launch);}
}
