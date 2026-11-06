#pragma once
#include "nt_accel_pair.h"

namespace sph_native::frontend::crk_force {
template<class T,int D> struct Loader {
    Fields<T,D> fields;
    SPH_HD bool allowed(int64_t j) const {
        return fields.parameters.mode!=0 || reference_allowed(fields.geometry.rkind[j],fields.geometry.direction);
    }
    SPH_HD auto load(int64_t j) const{return fields.load(j,true);}
};
template<class T,int D> struct Operator {
    Fields<T,D> fields;
    using Accumulator=neighborhood::Sums<T,D+1>;
    SPH_HD bool allowed(int64_t i) const {
        return fields.parameters.mode!=0 || query_allowed(fields.geometry.qkind[i],fields.geometry.direction);
    }
    SPH_HD auto prepare(int64_t i) const{return fields.load(i,false);}
    SPH_HD Accumulator identity(const Particle<T,D>&) const{return {};}
    SPH_HD void interact(const Particle<T,D>& q,const Particle<T,D>& r,
                         neighborhood::Neighbor edge,Accumulator& sum) const {
        const auto result=pair(fields,q,r);
        const auto& p=fields.parameters;
        if(p.mode==0) {
            for(int d=0;d<D;++d) {
                sum.values[d]+=result.pressure[d]+result.viscosity[d];
                if(p.retain) {
                    fields.pressure_pairs[edge.edge*D+d]=result.pressure[d];
                    fields.viscosity_pairs[edge.edge*D+d]=result.viscosity[d];
                }
            }
            sum.values[D]+=result.heating;
        } else {
            const int64_t i=q.index+p.row_start,j=r.index;
            const T* half=fields.values[HALF];
            T estimated=T(0);
            for(int d=0;d<D;++d) estimated+=(half[j*D+d]-half[i*D+d])*(result.pressure[d]+result.viscosity[d]);
            estimated=q.mass*estimated*fields.values[DT][0];
            const T gi=fields.values[QGAMMA]?fields.values[QGAMMA][q.index]:T(p.gamma);
            const T gj=fields.values[RGAMMA]?fields.values[RGAMMA][j]:T(p.gamma);
            T fraction=entropy_fraction(q.pressure,q.rho,gi,fields.values[RP][j],r.rho,gj,estimated);
            // Invalid material IDs are mapped to NaN gamma in the adapter.
            if(gi!=gi || gj!=gj)fraction=T(NAN);
            for(int d=0;d<D;++d) {
                const T weighted=T(p.weight)*(fraction*(result.pressure[d]+result.viscosity[d]));
                if(p.reduce)sum.values[D]+=(fields.values[FINAL_HALF][j*D+d]-fields.values[FINAL_HALF][i*D+d])*weighted;
                else if(p.add)fields.work[edge.edge*D+d]+=weighted;
                else fields.work[edge.edge*D+d]=weighted;
            }
        }
    }
    SPH_HD void finish(const Particle<T,D>& q,const Accumulator& sum) const {
        if(fields.parameters.mode==0)
            for(int d=0;d<D;++d)fields.acceleration[q.index*D+d]=sum.values[d];
        fields.rate[q.index]=sum.values[D];
    }
};
} // namespace sph_native::frontend::crk_force
