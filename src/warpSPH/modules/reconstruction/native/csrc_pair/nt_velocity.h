#pragma once
#include "config.h"

namespace sph_native::frontend::reconstruction {
// Subtract the sampled velocities before applying their midpoint correction.
// Reconstructing two absolute velocities separately introduces bulk-velocity
// rounding into a small pair jump. CRK force/work and ordinary dissipation
// must consume the same algebra.
template<class T>
SPH_HD T midpoint_velocity_jump(T vi, T vj, T ji_dx, T jj_dx, T phi) {
    const T scale = phi / T(2);
    return (vi - vj) - (scale * ji_dx + scale * jj_dx);
}
} // namespace sph_native::frontend::reconstruction
