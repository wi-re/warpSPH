#pragma once
#include "execution/dispatch.h"
#include <cmath>
#include <limits>
namespace sph_native::frontend::eos {
template<class T>struct Row{const T *rho,*values,*gammas;const int32_t* ids;T *A,*U,*P,*C;int64_t count;int source;
 SPH_HD void operator()(int64_t i)const{T a=std::numeric_limits<T>::quiet_NaN(),u=a,p=a,c=a;const int32_t material=ids[i];const T r=rho[i],v=values[i];
  if(material>=0&&material<count&&r>T(0)){const T g=gammas[material];if(source==0){u=v;p=(g-T(1))*r*u;a=u*(g-T(1))*std::pow(r,T(1)-g);c=std::sqrt(u*g*(g-T(1)));}
   else if(source==1){p=v;u=p/r/(g-T(1));a=p/std::pow(r,g);c=std::sqrt(g*p/r);}
   else if(source==2){a=v;u=a*std::pow(r,g-T(1))/(g-T(1));p=a*std::pow(r,g);c=std::sqrt(g*std::pow(r,g-T(1))*a);}
   else{c=v>=T(0)?v:c;p=c*c*r/g;u=p/r/(g-T(1));a=p/std::pow(r,g);}}
  A[i]=a;U[i]=u;P[i]=p;C[i]=c;
 }
};
template<class T,class Launch>void typed(const Tensors& f,const Tensors& out,int source,const Launch& launch){launch(f[0].numel(),Row<T>{ptr<T>(f[0]),ptr<T>(f[2]),ptr<T>(f[3]),ptr<int32_t>(f[1]),out[0].mutable_data_ptr<T>(),out[1].mutable_data_ptr<T>(),out[2].mutable_data_ptr<T>(),out[3].mutable_data_ptr<T>(),f[3].numel(),source});}
template<class Launch>void dispatch(const Tensors& f,const Tensors& out,int source,const Launch& launch){if(f[0].scalar_type()==ScalarType::Float)typed<float>(f,out,source,launch);else typed<double>(f,out,source,launch);}
}
