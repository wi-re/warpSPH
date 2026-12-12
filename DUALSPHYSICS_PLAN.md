# DualSPHysics reference scheme

Target the single-phase DualSPHysics 5.4.355 Symplectic implementation, starting with fixed-resolution fluid and prescribed sampled mDBC walls. The user requested independent qualification of each module on 12 December 2026.

1. Register the Warp scheme and qualify density-diffusion mode 1 on actual DualSPHysics fluid and wall contributions.
2. Match the predictor and Padé corrector, then the continuity, pressure, viscosity and mDBC reconstruction stages against per-particle reference values.
3. Check initialization, timestep selection, kernel-specific terms, shifting, optional contact and particle exclusion against the corresponding reference branches. Run the complete trajectory and compare physical benchmarks.

Before all stages are verified, the runner entry is a partial implementation. Keep existing schemes independent and stop after each measured change.

## Qualified scope

Step 1 has been checked on fixed-resolution Wendland C2 and cubic-spline channels with sampled mDBC.
The DDT1 mass-weighted density-ratio equation lives in
[src/warpSPH/modules/dualsphysics/ddt1.py](src/warpSPH/modules/dualsphysics/ddt1.py).
It reuses the shared pair traversal and support scaling. With identical recorded
fluid and wall densities, the 8.5 s channel rate has paired RMS error
$7.30\times10^{-10}$ kg/(m³·s) against DualSPHysics, for a reference signal of
$1.79\times10^{-4}$ kg/(m³·s). The same cubic-spline comparison gives $2.95\times10^{-10}$ kg/(m³·s) at 5.336 s.
Core uses the analytic Wendland gradient constant, while DualSPHysics rounds
its 2D coefficient to 2.7852. The 10 s integrated Wendland run retains excess transverse
pressure work. The entry currently uses the shared delta-SPH step for all
other operations. Step 2 begins with the symplectic predictor and corrector.
