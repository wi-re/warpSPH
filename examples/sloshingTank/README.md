# Sloshing-tank benchmark

The registered `sloshingTank` case models SPHERIC Test Case 10. A shallow
layer of water in a rectangular tank is driven by measured roll. The case keeps
the walls fixed and rotates gravity in the tank frame. Sensor 1 is on the left
wall at the initial water level.

```sh
python examples/sloshingTank/run_sloshingTank.py --scheme wcsph --out /tmp/sloshing
```

The example's `wcsph` preset enables particle shifting. The registered
`warpsph-run sloshingTank` case defaults to shifting off. Pass `--no-shift`
to the example to use the registered case's shifting setting.

The example writes the VisPy video, a time series and a figure of the simulated
Sensor 1 pressure and applied roll. The [notebook](16-sloshing-tank.ipynb) uses
the same run command. The packaged roll retains the smoothed angles from the
original 20 kHz record, 167,001 samples from 0 to 8.35 s. Use `--rollDataFile`
to provide a tab-separated `time_s` and `angle_deg` table with those column
headers, or the original six-column record with time and smoothed roll in
columns one and three.

For an overlay on an existing run, install warpSPHCases and supply the original
full-rate lateral water record. The [benchmark study](../../../warpSPHCases/reproductions/soutoiglesias2011/specialized/spheric10/README.md)
documents the record's source and retrieval, repeatability data, and the
published comparison protocol.

```sh
python examples/sloshingTank/run_sloshingTank.py --scheme wcsph --replot \
  --out /tmp/sloshing --experiment /path/to/lateral_water_1x.txt
```

The overlay shows raw pressure and applies the same Gaussian smoothing to
both traces. Set `--smoothSigma` in seconds. Set `--repeatability` to the
original peak table to add the measured band.

Antonio Souto-Iglesias and Elkin Botia-Vera of CEHINAV, Universidad
Politécnica de Madrid, supplied the benchmark records. The provider requests
attribution and citation and gives no explicit redistribution terms. Confirm
terms with the coordinators before publishing the original data or derivatives.
[SPHERIC benchmark](https://www.spheric-sph.org/tests/test-10) ·
[Souto-Iglesias et al., Ocean Engineering (2011)](https://doi.org/10.1016/j.oceaneng.2011.09.008)

The [September 2026 development record](../../../warpSPHDevelopment/core/experiments/spheric-tc10/2026-12-18-legacy-benchmark/frontend-example/README.md)
retains the original notebook and run notes with checksums. Git
`3ad3cc77:examples/sloshingTank/PLAN.md` also retains those notes.
