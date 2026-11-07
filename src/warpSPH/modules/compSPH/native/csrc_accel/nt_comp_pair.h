#pragma once
#include "config.h"
namespace sph_native::frontend::comp {
template<class T,int D>struct Pair{T pressure[D],viscosity[D],heating=T(0);};
// The force owns a mean gradient; the optional predictor keeps gather gi.
template<class T,int D>SPH_HD Pair<T,D> comp_flux(T pt,T ptj,T mass,T volume,T pii,T pij,T mu,const T (&gi)[D],const T (&gj)[D],const T (&velocity)[D],bool force,bool heating,T rhoj){
 Pair<T,D> out{};
 if(force)for(int d=0;d<D;++d){const T mean=T(.5)*(gi[d]+gj[d]);out.pressure[d]=-(pt*mean+ptj*mean)*mass;out.viscosity[d]=-T(.5)*(pii*mean+pij*mean)*volume*mu;}
 if(heating){T dot(0);for(int d=0;d<D;++d)dot+=velocity[d]*gi[d];out.heating=-volume*pt*rhoj*dot-T(.5)*volume*pii*mu*dot;}
 return out;
}
}
