// Periodic double current sheet, Gardiner & Stone (2005), section 5.5.
// Setup only for Athena++ 5756e631. Use an adiabatic two-dimensional MHD build.
#include <cmath>

#include "../athena.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"

#if !MAGNETIC_FIELDS_ENABLED || !NON_BAROTROPIC_EOS
#error "The current sheet requires adiabatic MHD"
#endif

void MeshBlock::ProblemGenerator(ParameterInput *) {
  const Real thermal = 0.1 / (peos->GetGamma() - 1.0);
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      const Real vx = 0.1 * std::sin(PI * pcoord->x2v(j));
      for (int i = is; i <= ie; ++i) {
        const Real x = pcoord->x1v(i);
        const Real by = (x >= 0.5 && x <= 1.5) ? -1.0 : 1.0;
        pfield->b.x1f(k,j,i) = 0.0;
        pfield->b.x2f(k,j,i) = by;
        pfield->b.x3f(k,j,i) = 0.0;
        if (i == ie) pfield->b.x1f(k,j,i+1) = 0.0;
        if (j == je) pfield->b.x2f(k,j+1,i) = by;
        if (k == ke) pfield->b.x3f(k+1,j,i) = 0.0;
        phydro->u(IDN,k,j,i) = 1.0;
        phydro->u(IM1,k,j,i) = vx;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = thermal + 0.5 * (vx*vx + by*by);
      }
    }
  }
}
