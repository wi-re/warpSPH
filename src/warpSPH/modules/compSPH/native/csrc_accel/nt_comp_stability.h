#pragma once
#include "modules/dissipation/native/csrc_pi/nt_pi.h"
namespace sph_native::frontend::comp {
// For density-independent signals and inferred volume, V_j*rho_j=m_j and
// V_j*Pi_i=m_j*signal/rho_i. Differentiate that expression rather than two
// cancelling density paths. Preserve the literal primal and invalid-state replay.
template<class S>SPH_HD S stable_density_heating(S original,const dissipation::Pair<S>& pair,
 const dissipation::Parameters& p,S pt,S ptj,S mass,S mu,S dot){
 const int term=p.term;
 if(!(term==0||term==1||term==3||term==4||term==5||term==6||term==7||term==8||term==10))return original;
 if(!(pair.rhoi>S(0)&&pair.rhoj>S(0)&&pair.radius>S(0)&&pair.hi>S(0)&&pair.hj>S(0)))return original;
 const S values[]={original,pair.radius,pair.ux,pair.hi,pair.hj,pair.rhoi,pair.rhoj,pair.ci,pair.cj,pair.ai,pair.aj,pair.Pi,pair.Pj,pair.scale,pair.xi,pt,ptj,mass,mu,dot};
 for(const auto& value:values)if(!pair_ad::isfinite(value))return original;
 auto unit=pair;unit.rhoi=S(1);unit.rhoj=S(1);
 const S signal=dissipation::pi(unit,p,false);
 S stable=-mass*pt*dot-S(.5)*mass/pair.rhoi*signal*mu*dot;
 if(!pair_ad::isfinite(stable))return original;
 stable.v=original.v;
 return stable;
}
}
