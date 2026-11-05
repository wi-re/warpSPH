#pragma once
#include "execution/dispatch.h"
#include <cmath>

namespace sph_native::frontend::owen_update {
// One definition for CPU/CUDA/HIP. Keep interpolation in double, then round
// through the moment dtype before the support dtype, as the Torch path does.
template<class T, class P> struct Row {
    const P* psi;
    const T *supports, *minimum, *maximum;
    const double *knots, *values;
    T* out;
    int64_t size;
    T target;
    SPH_HD void operator()(int64_t i) const {
        const double x = double(psi[i]);
        int64_t lo = 0, hi = size;
        // torch.searchsorted(..., right=True), including NaN -> upper end.
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (!(x < knots[mid])) lo = mid + 1;
            else hi = mid;
        }
        int64_t left = lo - 1;
        if (left < 0) left = 0;
        if (left > size - 2) left = size - 2;
        double alpha = (x - knots[left]) / (knots[left + 1] - knots[left]);
        alpha = alpha < 0. ? 0. : alpha > 1. ? 1. : alpha;
        const T nh = T(P(values[left] * (1. - alpha) + values[left + 1] * alpha));
        const T s = target / nh;
        const T a = T(.4) * (T(1) + (s >= T(1) ? std::pow(s, T(-3)) : s * s));
        T h = (T(1) - a + a * s) * supports[i];
        const T lower = *minimum * T(.25), upper = *maximum * T(4);
        h = h < lower ? lower : h;
        h = h > upper ? upper : h;
        out[i] = h;
    }
};
template<class T, class P, class Launch>
void typed(const Tensors& f, const Tensor& out, double target, const Launch& launch) {
    launch(out.numel(), Row<T,P>{ptr<P>(f[0]), ptr<T>(f[1]), ptr<T>(f[4]), ptr<T>(f[5]),
        ptr<double>(f[2]), ptr<double>(f[3]), out.mutable_data_ptr<T>(), f[2].numel(), T(target)});
}
template<class T, class Launch>
void precision(const Tensors& f, const Tensor& out, double target, const Launch& launch) {
    if (f[0].scalar_type() == ScalarType::Float) typed<T,float>(f,out,target,launch);
    else typed<T,double>(f,out,target,launch);
}
template<class Launch>
void dispatch(const Tensors& f, const Tensor& out, double target, const Launch& launch) {
    if (out.scalar_type() == ScalarType::Float) precision<float>(f,out,target,launch);
    else precision<double>(f,out,target,launch);
}
}
