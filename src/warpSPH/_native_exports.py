"""Ordered native API declarations. Importing this module loads no API owners.

Keep the native names aligned with the eager Warp re-exports. A declaration
names its owner and each public binding. A pair names an alias as
(public name, owner attribute). Aggregating a child retains its original owner
and the position of every name in the public list.
"""


def _from_owner(owner, *bindings):
    names = []
    exports = {}
    for binding in bindings:
        if isinstance(binding, str):
            name = attribute = binding
        else:
            name, attribute = binding
        names.append(name)
        exports[name] = [owner, attribute]
    return {'names': names, 'exports': exports}


def _namespace(*groups, names=None):
    # Public lists keep repeated names. Later bindings win in the lookup table.
    public_names = []
    exports = {}
    for group in groups:
        public_names.extend(group['names'])
        exports.update((name, binding.copy()) for name, binding in group['exports'].items())
    return {'names': public_names if names is None else list(names), 'exports': exports}


PACKAGES = {}

PACKAGES['warpSPH.modules.adaptiveSupport'] = _namespace(
    _from_owner('warpSPH.modules.adaptiveSupport.optimalSupport', 'evaluateOptimalSupport'),
    _from_owner('warpSPH.modules.adaptiveSupport.stage', 'solveStageSupport'),
    _from_owner('warpSPH.modules.adaptiveSupport.wp_omega', ('computeOmega', 'computeOmegaWarp')),
)

PACKAGES['warpSPH.modules.reconstruction'] = _namespace(
    _from_owner(
        'warpSPH.modules.reconstruction.pairVelocity',
        'rawPairVelocity', 'linearPairVelocity', 'limitedPairPhi', 'reconstructPairVelocity',
    ),
    _from_owner('warpSPH.modules.reconstruction.limiters', 'limiterVL', 'limiterPsi', 'computeVanLeer'),
    _from_owner(
        'warpSPH.modules.reconstruction.pairState',
        'reconstructPairScalar', 'reconstructPairRiemannStates', 'pairRiemannStates',
        'limitedIncrement', 'reconstructPairIncrements', 'reconstructPair1D',
    ),
    _from_owner('warpSPH.modules.reconstruction.limiters', 'crkLimiter'),
    _from_owner(
        'warpSPH.modules.reconstruction.gradient',
        'computeVelocityJacobian', 'velocityTensorArguments', 'needsJacobian', 'needsBalsara',
        'balsaraFromJacobian', 'reconstructionInputs', 'requireRawPairVelocity',
    ),
    _from_owner('warpSPH.modules.reconstruction.diagnostics', 'computePairPhiMean'),
    _from_owner(
        'warpSPH.modules.reconstruction.gradient',
        'computeStateGradients', 'needsStateGradients', 'stateGradientArguments',
        'stateGradientInputs',
    ),
)

PACKAGES['warpSPH.modules.riemann'] = _namespace(
    _from_owner('warpSPH.modules.riemann.solvers', 'riemannStarState', 'hllcFlux'),
    _from_owner('warpSPH.configurations.moduleConfigurations.diffusionParameters', 'RiemannSolver'),
    _from_owner(
        'warpSPH.modules.riemann.meshless',
        ('movingFaceHLLCStar', 'hllcStar'), ('movingFaceFlux', 'faceFluxPair'),
    ),
)

PACKAGES['warpSPH.modules.dissipation.pi'] = _namespace(
    _from_owner(
        'warpSPH.modules.dissipation.pi.dispatch',
        'computePi_actual', 'computePi_pair', 'computePi_term',
    ),
    _from_owner('warpSPH.modules.dissipation.pi.oneSided', 'computeFrontiereQ'),
    _from_owner('warpSPH.modules.dissipation.pi.coefficients', 'switchedCoefficients'),
)

PACKAGES['warpSPH.modules.dissipation'] = _namespace(
    _from_owner(
        'warpSPH.modules.dissipation.wp_conductivity',
        ('computeConductivity', 'computeConductivityWarp'),
    ),
    _from_owner('warpSPH.modules.dissipation.wp_diffusion', ('computeViscosity', 'computeViscosityWarp')),
    _from_owner(
        'warpSPH.modules.dissipation.wp_dissipation',
        ('computeThermalDissipation', 'computeThermalDissipationWarp'),
    ),
    PACKAGES['warpSPH.modules.dissipation.pi'],
    _from_owner('warpSPH.modules.dissipation.avPower', 'computeAVPowerSplit'),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.diffusionParameters',
        'DiffusionParameters', 'ViscosityTerms',
    ),
)

PACKAGES['warpSPH.modules.eos'] = _namespace(
    _from_owner('warpSPH.modules.eos.idealGas', 'idealGasEOS'),
    _from_owner('warpSPH.modules.eos.weaklyCompressible', 'weaklyCompressibleEOS'),
    _from_owner('warpSPH.enumTypes', 'EquationOfState'),
    _from_owner('warpSPH.modules.eos.materials', 'evaluateEOS', 'refreshEOS', 'validateMaterialState'),
    _from_owner('warpSPH.modules.eos.conserved', 'idealGasPrimitives'),
)

PACKAGES['warpSPH.modules.internalEnergy'] = _from_owner(
    'warpSPH.modules.internalEnergy.dudt', ('computeDudtMonaghan', 'compute_dudt_warp'),
)

PACKAGES['warpSPH.modules.momentum'] = _namespace(
    _from_owner(
        'warpSPH.modules.momentum.consistent',
        ('computeMomentumConsistent', 'computeMomentumConsistent_warp'),
    ),
    _from_owner('warpSPH.modules.momentum.inconsistent', 'computeMomentum'),
)

PACKAGES['warpSPH.modules.pressure'] = _namespace(
    _from_owner(
        'warpSPH.modules.pressure.symmetricForce',
        ('computePressureForceSymmetric', 'pressureForce_warp'),
    ),
    _from_owner('warpSPH.modules.pressure.surfaceAware', 'computePressureForceSurfaceAware', 'antuonoSwitch'),
    _from_owner('warpSPH.modules.pressure.wp_perSidePressure', 'computePerSidePressureWarp'),
)

PACKAGES['warpSPH.modules.shockCapturing.CullenDehnen2010'] = _from_owner(
    'warpSPH.modules.shockCapturing.CullenDehnen2010.switch',
    'computeSecondOrderV', 'computeR', 'computeXi', 'compute_vsig', 'computeCullenTerms',
    'computeCullenUpdate',
)

PACKAGES['warpSPH.modules.shockCapturing.CullenHopkins'] = _from_owner(
    'warpSPH.modules.shockCapturing.CullenHopkins.switch',
    'computeHopkinsTerms', 'computeHopkinsUpdate',
)

PACKAGES['warpSPH.modules.shockCapturing.Balsara1995'] = _from_owner(
    'warpSPH.modules.shockCapturing.Balsara1995.switch',
    'balsaraFactor', 'computeDivCurl', 'computeBalsaraTerms', 'computeBalsaraUpdate',
)

PACKAGES['warpSPH.modules.shockCapturing.ReadHayfield2012'] = _from_owner(
    'warpSPH.modules.shockCapturing.ReadHayfield2012.switch',
    'computeReadHayfieldTerms', 'computeReadHayfieldUpdate',
)

PACKAGES['warpSPH.modules.shockCapturing.Colagrossi2004'] = _from_owner(
    'warpSPH.modules.shockCapturing.Colagrossi2004.switch',
    'computeColagrossiTerms', 'computeColagrossiUpdate',
)

PACKAGES['warpSPH.modules.shockCapturing.MorrisMonaghan1997'] = _from_owner(
    'warpSPH.modules.shockCapturing.MorrisMonaghan1997.switch',
    'computeMorrisMonaghanTerms', 'computeMorrisMonaghanUpdate', 'relaxedAlpha',
)

PACKAGES['warpSPH.modules.shockCapturing.Rosswog2000'] = _from_owner(
    'warpSPH.modules.shockCapturing.Rosswog2000.switch',
    'computeRosswog2000Terms', 'computeRosswog2000Update',
)

PACKAGES['warpSPH.modules.shockCapturing.Rosswog2020'] = _from_owner(
    'warpSPH.modules.shockCapturing.Rosswog2020.switch',
    'computeRosswog2020Terms', 'computeRosswog2020Update', 'advanceRosswog2020', 'smoothStep',
    'entropyRate', 'desiredAlpha', 'decayAlpha',
)

PACKAGES['warpSPH.modules.shockCapturing.Sphenix2022'] = _from_owner(
    'warpSPH.modules.shockCapturing.Sphenix2022.switch',
    'computeSphenix2022Terms', 'computeSphenix2022Update', 'advanceSphenix2022',
    'sphenixShockIndicator', 'sphenixLocalAlpha', 'sphenixAlphaUpdate',
)

PACKAGES['warpSPH.modules.shockCapturing.Wadsley2017'] = _from_owner(
    'warpSPH.modules.shockCapturing.Wadsley2017.switch',
    'computeWadsley2017Terms', 'computeWadsley2017Update', 'advanceWadsley2017', 'wadsleyD',
    'wadsleyXi', 'wadsleyLocalAlpha', 'wadsleyDetector', 'wadsleyDetectorReference',
    'WADSLEY_PREFACTOR',
)

PACKAGES['warpSPH.modules.shockCapturing'] = _namespace(
    _from_owner(
        'warpSPH.modules.shockCapturing.wrapper',
        'computeViscositySwitchTerms', 'updateViscositySwitch',
    ),
    _from_owner('warpSPH.modules.shockCapturing.switchState', 'ViscositySwitchState'),
)

PACKAGES['warpSPH.modules.crk'] = _namespace(
    _from_owner('warpSPH.modules.crk.accel', 'computeCrkSPHAccelWarp'),
    _from_owner('warpSPH.modules.crk.dudt', 'computeCrkSPHdudtWarp'),
    _from_owner('warpSPH.modules.crk.operators', 'CRKStage', 'computeCRKAccel', 'computeCRKdudt'),
    _from_owner('warpSPH.modules.crk.terms', 'computeCRKTerms', 'crkFactors'),
)

PACKAGES['warpSPH.modules.compSPH'] = _namespace(
    _from_owner(
        'warpSPH.modules.compSPH.operators',
        'computeCompSPHAccel', 'computeCompSPHdudt', 'computeCompSPHBalanceTerm',
    ),
    _from_owner('warpSPH.modules.compSPH.accel', 'computeCompSPHAccelWarp'),
    _from_owner('warpSPH.modules.compSPH.dudt', 'computeCompSPHdudtWarp'),
    _from_owner('warpSPH.modules.compSPH.balance', 'computeCompSPHBalanceTermWarp'),
    _from_owner(
        'warpSPH.modules.compSPH.pairWork',
        'PairWork', 'beginPairWork', 'accumulateStage', 'energyIncrement',
    ),
)

PACKAGES['warpSPH.modules.liu'] = _from_owner(
    'warpSPH.modules.liu.interp',
    'interpolateLiuLiu', 'liuExtend', 'liuMirror', 'determinantThresholdFor',
)

PACKAGES['warpSPH.modules.boundaryConditions'] = _from_owner(
    'warpSPH.modules.boundaryConditions.bcs',
    'enforceDirichlet', 'computeForcing', 'enforceUpdates',
)

PACKAGES['warpSPH.modules.deltaSPH'] = _namespace(
    _from_owner('warpSPH.modules.deltaSPH.wp_densityDelta', 'computeDensityDiffusionDeltaSPH'),
    _from_owner(
        'warpSPH.modules.deltaSPH.wp_viscosityDelta',
        'computeVelocityDiffusionDeltaSPH', 'nuToAlpha', 'alphaToNu',
    ),
    _from_owner('warpSPH.modules.deltaSPH.velocityDissipation', 'computeVelocityDiffusion'),
    _from_owner(
        'warpSPH.modules.deltaSPH.densityDiffusion',
        'computeDensityDiffusion', 'computeScalarFieldDiffusion',
    ),
)

PACKAGES['warpSPH.modules.density'] = _namespace(
    _from_owner('warpSPH.modules.density.density', 'computeDensities'),
    _from_owner('warpSPH.modules.density.gradRho', 'computeGradRho'),
    _from_owner('warpSPH.modules.density.gradRhoL', 'computeGradRhoL'),
)

PACKAGES['warpSPH.modules.util'] = _namespace(
    _from_owner('warpSPH.modules.util.wp_numNeighbors', 'countNeighborsWarp'),
    _from_owner('warpSPH.modules.util.wp_sum', 'warpSum', 'sumOverNeighbors'),
    _from_owner('warpSPH.modules.util.wp_numNeighbors', 'countNeighbors'),
)

PACKAGES['warpSPH.modules.surfaceDetection'] = _namespace(
    _from_owner('warpSPH.modules.surfaceDetection.colorFieldDetection', 'detectFreeSurfaceColorField'),
    _from_owner(
        'warpSPH.modules.surfaceDetection.colorFieldGradientDetection',
        'detectFreeSurfaceColorFieldGradient',
    ),
    _from_owner('warpSPH.modules.surfaceDetection.colorFieldCompute', 'computeColorField'),
    _from_owner('warpSPH.modules.surfaceDetection.dilation', 'dilateSurface'),
    _from_owner('warpSPH.modules.surfaceDetection.isolated', 'detectIsolated', 'detectNoFluidNeighbours'),
    _from_owner(
        'warpSPH.modules.surfaceDetection.lambdaGrad',
        'computeLambdaGrad', 'computeNormalsLambdaGrad',
    ),
    _from_owner('warpSPH.modules.surfaceDetection.maronneNormals', 'computeNormalsMaronne'),
    _from_owner('warpSPH.modules.surfaceDetection.barecascoDetection', 'detectFreeSurfaceBarecasco'),
    _from_owner('warpSPH.modules.surfaceDetection.maronneDetection', 'detectFreeSurfaceMaronne'),
    _from_owner('warpSPH.modules.surfaceDetection.wrapper', 'detectFreeSurface'),
    _from_owner('warpSPH.modules.surfaceDetection.wp_nearestSurfaceNormal', 'computeNearestSurfaceNormalWarp'),
    _from_owner('warpSPH.modules.surfaceDetection.wp_barecascoCover', 'computeBarecascoCoverWarp'),
    _from_owner('warpSPH.modules.surfaceDetection.wp_barecascoCone', 'computeBarecascoConeCountWarp'),
)

PACKAGES['warpSPH.modules.shifting'] = _namespace(
    _from_owner('warpSPH.sample.wp_deltaShift', 'computeDeltaShiftWarp'),
    _from_owner(
        'warpSPH.modules.shifting.implicitShifting',
        'computeImplicitShift', 'computeDynamicImplicitShift',
    ),
    _from_owner('warpSPH.modules.shifting.michel', 'computeMichelShift'),
    _from_owner('warpSPH.modules.shifting.wp_michelUChar', 'computeUCharWarp'),
    _from_owner('warpSPH.modules.shifting.wp_deltaShiftRaw', 'computeDeltaShiftRawWarp'),
    _from_owner('warpSPH.modules.shifting.wrapper', 'solveShifting'),
)

PACKAGES['warpSPH.modules.noise'] = _namespace(
    _from_owner('warpSPH.modules.noise.sampleDivergenceFree', 'sampleDivergenceFreeNoise'),
    _from_owner('warpSPH.modules.noise.shuffleParticles', 'shuffleParticles'),
)

PACKAGES['warpSPH.modules.gravity'] = _namespace(
    _from_owner('warpSPH.modules.gravity.wrapper', 'computeGravity'),
    _from_owner('warpSPH.modules.gravity.bodyForce', 'computeBodyForce', 'bodyForceVector'),
)

PACKAGES['warpSPH.modules.mdbc'] = _namespace(
    _from_owner('warpSPH.modules.mdbc.density2025', 'computeMdbcDensity'),
    _from_owner('warpSPH.modules.mdbc.densityBand', 'computeMdbcDensityBand'),
    _from_owner('warpSPH.modules.mdbc.english2025', 'computeMdbcDensityEnglish2025'),
    _from_owner('warpSPH.modules.mdbc.velocity', 'computeBoundaryVelocities'),
    _from_owner('warpSPH.modules.mdbc.wp_nopenshift', 'computeMdbcNoPenShift'),
)

PACKAGES['warpSPH.modules.compressibleWall'] = _namespace(
    _from_owner(
        'warpSPH.modules.compressibleWall.wall',
        'CompressibleWall', 'beginCompressibleWall', 'wallRiemannState',
    ),
    _from_owner('warpSPH.modules.compressibleWall.supportClamp', 'clampSupportsToVolume'),
)

PACKAGES['warpSPH.modules.timestep'] = _namespace(
    _from_owner('warpSPH.modules.timestep.wrapper', 'computeTimestep', 'defaultTimestep'),
    _from_owner('warpSPH.modules.timestep.weaklyCompressible', 'setupWeaklyCompressibleTimestep'),
)

PACKAGES['warpSPH.modules.incompressible'] = _namespace()

PACKAGES['warpSPH.modules'] = _namespace(
    PACKAGES['warpSPH.modules.adaptiveSupport'],
    PACKAGES['warpSPH.modules.dissipation'],
    PACKAGES['warpSPH.modules.eos'],
    PACKAGES['warpSPH.modules.internalEnergy'],
    PACKAGES['warpSPH.modules.momentum'],
    PACKAGES['warpSPH.modules.pressure'],
    PACKAGES['warpSPH.modules.shockCapturing'],
    PACKAGES['warpSPH.modules.crk'],
    PACKAGES['warpSPH.modules.compSPH'],
    PACKAGES['warpSPH.modules.liu'],
    PACKAGES['warpSPH.modules.boundaryConditions'],
    PACKAGES['warpSPH.modules.deltaSPH'],
    PACKAGES['warpSPH.modules.density'],
    PACKAGES['warpSPH.modules.noise'],
    PACKAGES['warpSPH.modules.surfaceDetection'],
    PACKAGES['warpSPH.modules.util'],
    PACKAGES['warpSPH.modules.shifting'],
    PACKAGES['warpSPH.modules.gravity'],
    PACKAGES['warpSPH.modules.mdbc'],
    PACKAGES['warpSPH.modules.compressibleWall'],
    PACKAGES['warpSPH.modules.timestep'],
    PACKAGES['warpSPH.modules.incompressible'],
)

PACKAGES['warpSPH.sample'] = _namespace(
    _from_owner('warpSPH.sample.regular', 'sampleRegularParticles'),
    _from_owner('warpSPH.sample.optimal', 'sampleOptimal'),
    _from_owner('warpSPH.sample.densest', 'sampleDensestParticles'),
    _from_owner('warpSPH.sample.shell', 'sampleShell', 'sampleShellv2'),
    _from_owner('warpSPHCore._models', 'PointCloud'),
    _from_owner('warpSPH.geometry.types', 'ParticleSet'),
    _from_owner('warpSPHCore._models', 'DomainDescription'),
    _from_owner('warpSPHCore.util.support_common', 'volumeToSupport'),
    _from_owner('warpSPH.math', 'getPeriodicPositions'),
    _from_owner('warpSPH.sample.regions2D', 'sampleRegionSystem'),
)

PACKAGES['warpSPH.systems'] = _namespace(
    _from_owner('warpSPH.systems.baseState', 'BaseParticleState', 'BaseSystemUpdate', 'BaseSystem'),
    _from_owner(
        'warpSPH.systems.compressibleMonaghan',
        'CompressibleState', 'CompressibleSystemUpdate', 'CompressibleSystem',
    ),
    _from_owner(
        'warpSPH.systems.pesph',
        'PESPHState', 'PressureEnergyState', 'PressureEntropyState', 'PESPHSystem',
        'PESPHSystemUpdate',
    ),
    _from_owner('warpSPH.systems.meshless', 'MeshlessState', 'MeshlessSystemUpdate', 'MeshlessSystem'),
    _from_owner('warpSPH.systems.waveSystem', 'WaveSystemStatev3', 'WaveSystemUpdatev3', 'WaveSystemv3'),
    _from_owner('warpSPH.systems.compSPH', 'CompSPHState', 'CompSPHSystem'),
    _from_owner(
        'warpSPH.systems.weaklyCompressible',
        'WeaklyCompressibleState', 'WeaklyCompressibleSystem', 'WeaklyCompressibleSystemUpdate',
    ),
    _from_owner(
        'warpSPH.systems.acousticCore',
        'AcousticCoreState', 'AcousticCoreSystemUpdate', 'AcousticCoreSystem',
    ),
    _from_owner(
        'warpSPH.systems.artificialCompressible',
        'ArtificialCompressibleState', 'ArtificialCompressibleSystemUpdate',
        'ArtificialCompressibleSystem', 'bdfCoefficients',
    ),
)

PACKAGES['warpSPH.modules.godunov'] = _namespace(
    _from_owner('warpSPH.modules.godunov.wp_gsph', 'computeGodunovWarp'),
    _from_owner('warpSPH.modules.godunov.wp_inutsuka', 'computeGaussianDensityWarp', 'computeInutsukaWarp'),
    _from_owner('warpSPH.modules.godunov.inputs', 'godunovReconstruction'),
)

# Preserve the original lookup order where it differs from the public list.
_iisph_diagonal_order = _namespace(
    _from_owner(
        'warpSPH.modules.iisph.boundaryPressureAcceleration',
        'computeIISPHBoundaryPressureAcceleration',
    ),
    _from_owner('warpSPH.modules.iisph.wp_contactPressureDiagonal', 'computeIISPHContactPressureDiagonal'),
    names=(
        'computeIISPHContactPressureDiagonal', 'computeIISPHBoundaryPressureAcceleration',
    ),
)

PACKAGES['warpSPH.modules.iisph'] = _namespace(
    _from_owner('warpSPH.modules.iisph.solver', 'IISPHResult'),
    _from_owner('warpSPH.modules.iisph.initialization', 'initializeIISPHBoundaries'),
    _from_owner(
        'warpSPH.modules.iisph.solver',
        'computeIISPHCoefficients', 'computeIISPHProjectionGeometry', 'solveIISPH',
    ),
    _from_owner('warpSPH.modules.iisph.wp_wallGradient', 'computeIISPHWallGradient'),
    _from_owner('warpSPH.modules.iisph.wp_gradientSum', 'computeIISPHGradientSum'),
    _from_owner('warpSPH.modules.iisph.wp_pressureDiagonal', 'computeIISPHPressureDiagonal'),
    _iisph_diagonal_order,
    _from_owner('warpSPH.modules.iisph.wp_densityRate', 'computeIISPHDensityRate'),
    _from_owner(
        'warpSPH.modules.iisph.wp_pressureAcceleration',
        'computeIISPHPressureAcceleration', 'computeIISPHPressureOperator',
    ),
    _from_owner('warpSPH.modules.iisph.updates', 'assembleIISPHUpdate', 'maskIISPHUpdate'),
)

PACKAGES['warpSPH.modules.dfsph'] = _from_owner('warpSPH.modules.dfsph.solver', 'solveDFSPHProjection')

PACKAGES['warpSPH.schemes'] = _namespace(
    _from_owner('warpSPH.schemes.pde.waveEquation', 'f_wave_equation'),
    _from_owner('warpSPH.schemes.compressible.monaghan', 'compressibleSPH_Monaghan'),
    _from_owner('warpSPH.schemes.compressible.gsph', 'compressibleSPH_GSPH'),
    _from_owner('warpSPH.schemes.compressible.gsphInutsuka', 'compressibleSPH_InutsukaGSPH'),
    _from_owner('warpSPH.schemes.compressible.compSPH', 'compSPH_step'),
    _from_owner('warpSPH.schemes.compressible.crkSPH', 'crkSPH_step'),
    _from_owner('warpSPH.schemes.builder', 'buildScheme'),
    _from_owner('warpSPH.enumTypes', 'CompressibleSPHScheme'),
    _from_owner('warpSPH.schemes.incompressible.dfsph', 'dfsph_step'),
    _from_owner('warpSPH.schemes.compressible.meshless', 'meshlessStep'),
)

_case_utils_compressible = _namespace(
    _from_owner(
        'warpSPH.caseUtils.compressible.greshoVortex.sample',
        'sampleGreshoVortex', 'greshoProfile', 'sampleGreshoVortexMeshless',
    ),
    _from_owner('warpSPH.caseUtils.compressible.hydrostatic.sample', 'buildHydrostaticInitialState'),
    _from_owner('warpSPH.caseUtils.compressible.kelvinHelmholtz.sample', 'sampleKHH'),
    _from_owner('warpSPH.caseUtils.compressible.kidder.bc', 'buildKidderBCs'),
    _from_owner('warpSPH.caseUtils.compressible.kidder.sample', 'buildKidder'),
    _from_owner('warpSPH.caseUtils.compressible.kidder.kidder', 'KidderIsentropicCapsuleAnalyticSolution'),
    _from_owner('warpSPH.caseUtils.compressible.linearWave.wave', 'plotState', 'sampleLinearWave'),
    _from_owner('warpSPH.caseUtils.compressible.noh.noh', 'sampleNoh1D'),
    _from_owner('warpSPH.caseUtils.compressible.noh.shearing', 'sampleShearingNoh'),
    _from_owner('warpSPH.caseUtils.compressible.rayleighTaylor.sample', 'sampleRayleighTaylor'),
    _from_owner('warpSPH.caseUtils.compressible.sedov.initial', 'buildSedov'),
    _from_owner('warpSPH.caseUtils.compressible.sedov.sedovSolution', 'SedovSolution', 'radius', 'beta'),
    _from_owner(
        'warpSPH.caseUtils.compressible.sod.sod',
        'sodInitialState', 'buildSod1D', 'buildSod1DMeshless',
    ),
    _from_owner(
        'warpSPH.caseUtils.compressible.sod.sodND',
        'buildSodND', 'sodSampling', 'sodSamplingReport', 'SodSampling',
    ),
    _from_owner('warpSPH.caseUtils.compressible.sod.sodUtil', 'plotSod', 'plotSod_'),
    _from_owner('warpSPH.caseUtils.compressible.sod.sodSolution', 'solve'),
    _from_owner('warpSPH.caseUtils.compressible.yeeVortex.sample', 'sampleYeeVortex'),
    _from_owner('warpSPH.caseUtils.compressible.triplePoint.equalMass', 'sampleTriplePointEqualMass'),
    _from_owner(
        'warpSPH.caseUtils.compressible.triplePoint.equalResolution',
        'sampleTriplePointEqualResolution',
    ),
)

PACKAGES['warpSPH.caseUtils'] = _namespace(
    _case_utils_compressible,
    _from_owner(
        'warpSPH.caseUtils.weaklyCompressible',
        'SimulationProperties', 'buildPresetObstacles', 'buildObstacleSDF', 'build_sdfs',
        'buildDomain', 'buildRegions', 'sampleNoise', 'setupFreestream', 'setupKolmogorov',
    ),
)
PACKAGES['warpSPH.caseUtils.compressible'] = _case_utils_compressible

# Preserve the original lookup order where it differs from the public list.
_rigid_body_order = _namespace(
    _from_owner('warpSPH.rigidBody.build', 'buildRigidBody'),
    _from_owner('warpSPH.rigidBody.ghostParticles', 'addBoundaryGhostParticles'),
    _from_owner(
        'warpSPH.rigidBody.build',
        'attachRigidBodies', 'buildRigidBodies', 'sampledWallRows', 'withRoster',
    ),
    _from_owner(
        'warpSPH.rigidBody.loads',
        'BodyLoadChannel', 'newStageBodyLoads', 'StageLoads', 'newStageLoads', 'reduceStageLoads',
        'wallForces', 'accumulateBodyLoads',
    ),
    names=(
        'attachRigidBodies', 'buildRigidBody', 'buildRigidBodies', 'sampledWallRows', 'withRoster',
        'addBoundaryGhostParticles', 'BodyLoadChannel', 'StageLoads', 'newStageBodyLoads',
        'newStageLoads', 'accumulateBodyLoads', 'reduceStageLoads', 'wallForces',
    ),
)

_ROOT = _namespace(
    _from_owner('warpSPH.math', 'getPeriodicPositions'),
    _from_owner('warpSPH.math.noise', 'generateNoise'),
    _from_owner('warpSPH.math.noiseFunctions.generator', 'generateOctaveNoise'),
    _from_owner('warpSPH.math.interpolation', 'RegularGridInterpolator'),
    _from_owner('warpSPH.math.scatter', 'scatter_sum', 'broadcast'),
    _from_owner('warpSPH.configurations.compute', 'ComputeConfig'),
    _from_owner('warpSPH.configurations', 'EXECUTION_MODES', 'CHECK_SCHEDULES', 'GRAPH_MAX_PARTICLES'),
    _from_owner(
        'warpSPH.configurations.compute',
        'graphParticleLimit', 'requestedExecution', 'resolveExecution', 'resolveCheckSchedule',
        'resolveKrylovCheckEvery',
    ),
    _from_owner(
        'warpSPH.configurations.simulationConfig',
        'SimulationConfig', 'buildConfig', 'configurationToDict', 'dictToConfig',
    ),
    _from_owner(
        'warpSPH.configurations.waveEquationConfig',
        ('WaveShapeSpec', 'ShapeSpec'), 'WaveSource', 'WaveBoundary',
        ('WaveCaseConfig', 'CaseConfig'), 'WaveEquationConfig', 'waveEquationConfigToDict',
        'dictToWaveEquationConfig',
    ),
    _from_owner(
        'warpSPH.configurations.acousticCoreConfig',
        'AcousticCoreConfig', 'acousticCoreConfigToDict', 'dictToAcousticCoreConfig',
    ),
    _from_owner('warpSPH.configurations.compressibleConfig', 'CompressibleSPHConfig'),
    _from_owner('warpSPH.configurations.pesph', 'PESPHConfig', 'pesphConfigToDict', 'dictToPESPHConfig'),
    _from_owner('warpSPH.configurations.moduleConfigurations.materials', 'EOSConfig', 'MaterialConfig'),
    _from_owner(
        'warpSPH.configurations.meshless',
        'MeshlessConfig', 'MFMConfig', 'MFVConfig', 'meshlessConfigToDict', 'dictToMeshlessConfig',
    ),
    _from_owner('warpSPH.configurations.compSPHConfig', 'CompSPHConfig'),
    _from_owner('warpSPH.configurations.crkSPH', 'CRKViscosity', 'CRKSPHConfig'),
    _from_owner(
        'warpSPH.configurations.gsph',
        'GSPHConfig', 'InutsukaGSPHConfig', 'dictToInutsukaGSPHConfig', 'gsphConfigToDict',
        'dictToGSPHConfig',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.boundaryConditions',
        'BoundaryConditionType', 'VectorProjectionType', 'BoundaryCondition',
    ),
    _from_owner(
        'warpSPH.configurations.compressibleConfig',
        'compressibleConfigToDict', 'dictToCompressibleConfig',
    ),
    _from_owner('warpSPH.configurations.compSPHConfig', 'compSPHConfigToDict', 'dictToCompSPHConfig'),
    _from_owner('warpSPH.configurations.crkSPH', 'crkSPHConfigToDict', 'dictToCRKSPHConfig'),
    _from_owner(
        'warpSPH.configurations.weaklyCompressible',
        'WeaklyCompressibleSPHConfig', 'Sun2017DeltaSPHConfig', 'DualSPHysicsConfig',
        'weaklyCompressibleConfigToDict', 'dictToWeaklyCompressibleConfig',
    ),
    _from_owner(
        'warpSPH.configurations.artificialCompressible',
        'ArtificialCompressibilityParams', 'ArtificialCompressibleSPHConfig',
        'buildDefaultArtificialCompressibilityParams', 'artificialCompressibleConfigToDict',
        'dictToArtificialCompressibleConfig',
    ),
    _from_owner('warpSPH.configurations.region', 'RegionType', 'ParticleRegion'),
    _from_owner('warpSPH.configurations.rigidBody', 'RigidBody'),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.surfaceDetection',
        'SurfaceDetectionConfig', 'SurfaceDetectionScheme', 'NormalSource',
    ),
    _from_owner(
        'warpSPH.configurations.incompressible',
        'IncompressibleSPHConfig', 'incompressibleConfigToDict', 'dictToIncompressibleSPHConfig',
    ),
    _from_owner('warpSPH.configurations.moduleConfigurations.iisph', 'IISPHConfig'),
    _from_owner('warpSPH.configurations.moduleConfigurations.dfsph', 'DFSPHConfig', 'DFSPHProjectionConfig'),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.boundaryConditions',
        'BoundaryCondition', 'BoundaryConditionType', 'boundaryConditionToDict',
        'dictToBoundaryCondition', 'BCType',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.diffusionParameters',
        'DiffusionParameters', 'buildDefaultDiffusionParamsCompressibleSPH', 'diffusionParamsToDict',
        'dictToDiffusionParams',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.fluidProperties',
        'fluidProperties', 'buildDefaultFluidProperties',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.shifting',
        'ShiftProperties', 'buildDefaultShiftProperties', 'ShiftingScheme',
        'ShiftingProjectionScheme',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.surfaceDetection',
        'SurfaceDetectionConfig', 'buildDefaultSurfaceDetectionConfig', 'SurfaceDetectionScheme',
        'NormalSource',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.viscositySwitchParameters',
        'ViscositySwitchConfig', 'viscositySwitchConfigToDict', 'dictToViscositySwitchConfig',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.weaklyCompressibleDiffusionParams',
        'WeaklyCompressibleDiffusionParams', 'buildDefaultDiffusionParamsWeaklyCompressibleSPH',
        'wcDiffusionParamsToDict', 'dictToWCDiffusionParams',
    ),
    _from_owner(
        'warpSPH.configurations.moduleConfigurations.gravity',
        'GravityType', 'gravityConfiguration', 'buildDefaultGravityConfiguration',
        'gravityConfigurationToDict', 'dictToGravityConfiguration',
    ),
    _from_owner('warpSPH.configurations.moduleConfigurations.solver', 'JacobiConvergenceCriterion'),
    PACKAGES['warpSPH.systems'],
    PACKAGES['warpSPH.schemes'],
    PACKAGES['warpSPH.modules'],
    _from_owner('warpSPH.utils.domain', 'buildDomainDescription'),
    _from_owner('warpSPHCore._models', 'DomainDescription'),
    _from_owner('warpSPH.utils', 'getCurrentTimestamp', 'verbosePrint', 'debugPrint'),
    _from_owner('warpSPHCore.util.support_common', 'n_h_to_nH', 'volumeToSupport'),
    PACKAGES['warpSPH.sample'],
    _from_owner('warpSPH.geometry.naca', 'generate_naca_airfoil', 'eval_distance', 'eval_naca'),
    _from_owner('warpSPH.geometry.sdf', 'getSDF'),
    _from_owner('warpSPH.geometry', 'sdfFunctions'),
    _from_owner('warpSPH.geometry.sdf', 'sampleSDF', 'sampleSDFNumeric'),
    _from_owner('warpSPH.geometry', 'functionDict', 'operatorDict'),
    _from_owner('warpSPHCore._models', 'ParticleState'),
    _from_owner('warpSPH.geometry.types', 'ParticleSet'),
    _from_owner('warpSPHCore._models', 'PointCloud'),
    _from_owner('warpSPH.geometry.types', 'SamplingScheme'),
    _from_owner(
        'warpSPH.enumTypes',
        'EnergyScheme', 'AdaptiveSupportScheme', 'ViscositySwitch', 'CompressibleSPHScheme',
        'PESPHVariant', 'WeaklyCompressibleSPHScheme', 'DensityDiffusionScheme',
        'PressureForceScheme', 'IncompressibleSPHScheme', 'ArtificialCompressibleSPHScheme',
        'PressureSmoothingScheme', 'MagneticSPHScheme',
    ),
    _from_owner(
        'warpSPH.io.parsers',
        'parseKernelFunctions', 'parseIntegrationScheme', 'parseViscositySwitch',
        'parseCompressibleSPHScheme', 'parseAdaptiveSupportScheme',
    ),
    _from_owner('warpSPH.sample.compressible', 'setupBasicCompressibleInitialState', 'sampleShockRegions1D'),
    _from_owner('warpSPH.sample.weaklyCompressible', 'setupBasicWeaklyCompressibleInitialState'),
    _from_owner(
        'warpSPH.initializers.weaklyCompressible',
        ('initializeWeaklyCompressibleSimulation', 'initializeSimulation'),
    ),
    _rigid_body_order,
    _from_owner('warpSPH.rigidBody.update', 'bodyRates'),
    _from_owner('warpSPH.rigidBody.transformation', 'getTransformationMatrix'),
    _from_owner('warpSPH.rigidBody.update', 'placeBodyParticles', 'placeRows'),
    _from_owner('warpSPH.regions.contour', 'find_contour'),
    _from_owner('warpSPH.regions.domainSDF', 'domainSDF', 'sampleDomainSDF'),
    _from_owner('warpSPH.regions.filter', 'filterRegion'),
    _from_owner('warpSPH.regions.plot', 'plotRegions'),
    _from_owner('warpSPH.regions.region', 'buildRegion'),
    _from_owner('warpSPH.regions.sample', 'sampleParticles'),
    _from_owner(
        'warpSPH.io.dataset',
        'DatasetParams', 'SPHDataset', 'sph_collate_variable', 'sample_to_state', 'sample_to_domain',
    ),
    _from_owner('warpSPH.io.hdf5', 'restore_config_from_h5'),
    _from_owner('warpSPH.io.export', 'prepExport'),
    _from_owner('warpSPH.io.importIO', 'importConfigs'),
    _from_owner('warpSPH.io.export', 'exportSimulationSystem'),
    _from_owner('warpSPH.io.importIO', 'importSimulationSystem', 'loadTrajectory', 'loadTrajectoryFrame'),
    _from_owner('warpSPH.io.hdf5', 'createOutFile'),
    _from_owner('warpSPH.io.export', 'writeInitialData', 'writeFrame'),
    _from_owner('warpSPH.io.hdf5', 'copy_dict_to_h5', 'restore_config_from_h5', 'restoreConfig_from_h5'),
    _from_owner(
        'warpSPH.io.export',
        'latestExportPath', 'findExportRuns', 'exportDirName', 'resolveExportRoot',
    ),
)

PUBLIC_NAMES = _ROOT['names']
EXPORTS = _ROOT['exports']
