#pragma once
#include "execution/rowNeighborhood.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "kernels/kernel.h"
#include "kernels/regularization.h"
#include "util/directionality.h"

namespace sph_native::frontend::crk_force {
enum Field { QM, QRHO, RRHO, QVOL, RVOL, QA, QB, QGA, QGB, RA, RB, RGA, RGB,
             QVEL, RVEL, QJAC, RJAC, QCS, RCS, QALPHA, RALPHA, QP, RP, L,
             HALF, FINAL_HALF, DT, WORK, QGAMMA, RGAMMA, FIELDS };
struct Parameters {
    double cs, linear, quadratic, eta_crit, eta_fold, scale, gamma, weight;
    bool fixed_beta, scale_beta, van_leer, taper, force_off, force_on, mean_volume, one_sided;
    int limiter;
    int mode = 0;
    int64_t row_start = 0;
    bool heating = false, retain = false, add = false, reduce = false;
    bool monotone_velocity = false;
    double normalization = 1.;
    bool explicit_pressure = true;
};
template <class T, int D> struct Particle {
    int64_t index;
    T x[D], h, mass, rho, volume, velocity[D], jacobian[D*D], cs, alpha, pressure;
    crk::Coefficients<T,D,true> correction;
};
template <class T, int D> struct Fields {
    RowArgs<T,D> geometry;
    const T* values[FIELDS] = {};
    T *acceleration, *pressure_pairs, *viscosity_pairs, *rate, *work;
    Parameters parameters;
    SPH_HD T displacement(const T (&q)[D],const T (&r)[D],T (&dx)[D]) const {
        return warp_compat::minimum_image_displacement<T,D>(q,r,geometry.lo,geometry.hi,geometry.periodic,dx);
    }
    SPH_HD void gradient(const crk::Coefficients<T,D,true>& c,const T (&dx)[D],T radius,T h,T (&out)[D]) const {
        T w,k;kernel_pair_value<T,D>(radius,h,geometry.kernel,w,k);
        k*=warp_compat::gradient_scale(radius);
        const T norm=T(parameters.normalization);
        crk::gradient(c,dx,norm*w,norm*k,out);
    }
    SPH_HD T scale()const{return kernel_scale<T,D>(geometry.kernel);}
    SPH_HD bool has_renorm()const{return values[L]!=nullptr;}
    SPH_HD T renorm(int64_t i,int k)const{return values[L][i*D*D+k];}
    SPH_HD Particle<T,D> load(int64_t i, bool reference) const {
        Particle<T,D> p{};
        p.index=i;
        const auto& a=geometry;
        const T* x=reference?a.rx:a.qx;
        p.h=(reference?a.rh:a.qh)[i];
        p.mass=reference?T(0):values[QM][i];
        p.rho=values[reference?RRHO:QRHO][i];
        p.volume=values[reference?RVOL:QVOL][i];
        p.cs=values[reference?RCS:QCS]?values[reference?RCS:QCS][i]:T(parameters.cs);
        p.alpha=values[reference?RALPHA:QALPHA]?values[reference?RALPHA:QALPHA][i]:T(1);
        p.pressure=values[reference?RP:QP]?values[reference?RP:QP][i]:T(0);
        if(reference&&parameters.mode==1&&!parameters.explicit_pressure)p.pressure=T(0);
        p.correction=crk::prepare<T,D,true>({values[reference?RA:QA],values[reference?RB:QB],
                                          values[reference?RGA:QGA],values[reference?RGB:QGB]},i);
        for(int d=0;d<D;++d) {
            p.x[d]=x[i*D+d];
            p.velocity[d]=values[reference?RVEL:QVEL][i*D+d];
        }
        for(int d=0;d<D*D;++d) p.jacobian[d]=values[reference?RJAC:QJAC][i*D*D+d];
        return p;
    }
};
} // namespace sph_native::frontend::crk_force
