#pragma once
#include "execution/dispatch.h"
#include <cmath>
namespace sph_native::frontend::shock_point {
template<class T,int D>struct Row{const T *V,*g;T *div,*norm,*ratio,*normal;T tiny;
 SPH_HD void operator()(int64_t i)const{
  T g2=T(0),n[D]={},trace=T(0),t2=T(0);for(int a=0;a<D;++a)g2+=g[i*D+a]*g[i*D+a];const T gn=std::sqrt(g2);
  if(gn>T(0)){const T inv=T(1)/(gn>tiny?gn:tiny);for(int a=0;a<D;++a)n[a]=g[i*D+a]*inv;}
  for(int a=0;a<D;++a)trace+=V[i*D*D+a*D+a];T di=trace;
  if constexpr(D>1){T dvdn=T(0);for(int a=0;a<D;++a)for(int b=0;b<D;++b)dvdn+=n[a]*V[i*D*D+a*D+b]*n[b];di=T(D)/T(D-1)*(dvdn+(trace<T(0)?-trace:T(0))/T(D));}
  for(int a=0;a<D;++a)for(int b=0;b<D;++b){const T tab=T(.5)*(V[i*D*D+a*D+b]+V[i*D*D+b*D+a]);t2+=tab*tab;}
  const T tn=std::sqrt(t2);div[i]=di;norm[i]=tn;ratio[i]=tn>T(0)?di/(tn>tiny?tn:tiny):T(0);for(int a=0;a<D;++a)normal[i*D+a]=n[a];
 }
};
template<class T,int D,class Launch>void typed(const Tensors& f,const Tensors& out,double tiny,const Launch& launch){launch(f[0].size(0),Row<T,D>{ptr<T>(f[0]),ptr<T>(f[1]),out[0].mutable_data_ptr<T>(),out[1].mutable_data_ptr<T>(),out[2].mutable_data_ptr<T>(),out[3].mutable_data_ptr<T>(),T(tiny)});}
template<class T,class Launch>void dimension(const Tensors& f,const Tensors& out,int D,double tiny,const Launch& launch){switch(D){case 1:typed<T,1>(f,out,tiny,launch);break;case 2:typed<T,2>(f,out,tiny,launch);break;case 3:typed<T,3>(f,out,tiny,launch);break;}}
template<class Launch>void dispatch(const Tensors& f,const Tensors& out,int D,double tiny,const Launch& launch){if(f[0].scalar_type()==ScalarType::Float)dimension<float>(f,out,D,tiny,launch);else dimension<double>(f,out,D,tiny,launch);}
}
