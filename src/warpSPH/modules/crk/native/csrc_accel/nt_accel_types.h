#pragma once
#include "execution/rowNeighborhood.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "kernels/kernel.h"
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
