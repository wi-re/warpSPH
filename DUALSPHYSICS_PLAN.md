# DualSPHysics reference scheme

Target the single-phase DualSPHysics 5.4.355 Symplectic implementation, starting with fixed-resolution fluid and prescribed sampled mDBC walls. The user requested independent qualification of each module on 12 December 2026.

1. Register the Warp scheme and qualify density-diffusion mode 1 on actual DualSPHysics fluid and wall contributions.
2. Match the predictor and Padé corrector, then the continuity, pressure, viscosity and mDBC reconstruction stages against per-particle reference values.
3. Check initialization, timestep selection, kernel-specific terms, shifting, optional contact and particle exclusion against the corresponding reference branches. Run the complete trajectory and compare physical benchmarks.

Before all stages are verified, the runner entry is a partial implementation. Keep existing schemes independent and stop after each measured change.
