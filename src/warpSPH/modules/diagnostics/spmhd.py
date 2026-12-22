"""Accepted-state budgets for the periodic particle MHD controls."""
from ..eos import idealGasEOS
from ..spmhd import divergenceB
from ..spmhd.operators import fieldPerturbation


def budgets(system, config, model):
    s = system.state
    mass, rho = s.masses, s.densities
    volume = mass / rho
    entropy, u, pressure, _ = idealGasEOS(None, s.internalEnergies, None, rho, model.gamma)
    b = s.magneticField
    kinetic = (mass * s.velocities.square().sum(1)).sum() / 2
    thermal = (mass * u).sum()
    magnetic = (volume * b.square().sum(1)).sum() / (2 * model.mu)
    cleaning = (volume * s.cleaning.square()).sum() / (2 * model.mu)
    result = dict(kinetic=kinetic, thermal=thermal, magnetic=magnetic, cleaning=cleaning,
                  total=kinetic + thermal + magnetic + cleaning, minU=u.min(),
                  minPressure=pressure.min(), minDensity=rho.min(),
                  entropyProxy=(mass * entropy).sum() / mass.sum(),
                  momentum=(mass[:, None] * s.velocities).sum(0),
                  meanField=(volume[:, None] * b).sum(0) / volume.sum())
    if model.usesReferenceStress:
        referenceWork = volume.sum() * model.referencePressure
        perturbation = fieldPerturbation(b, model.referenceField)
        perturbationMagnetic = (volume * perturbation.square().sum(1)).sum() / (2 * model.mu)
        result.update(referencePressureEnergy=referenceWork, perturbationMagnetic=perturbationMagnetic,
                      shiftedTotal=kinetic + thermal + referenceWork + perturbationMagnetic + cleaning)
    for symmetric, name in ((False, 'difference'), (True, 'symmetric')):
        div = divergenceB(system, config, symmetric=symmetric)
        result[name + 'RMS'] = ((volume * div.square()).sum() / volume.sum()).sqrt()
        result[name + 'Max'] = div.abs().amax()
    return result
