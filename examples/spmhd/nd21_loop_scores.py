"""Physical diagnostics for the released current loop in its advecting frame."""

import numpy as np


def loopProfiles(dumps, deck):
    """Measure every output against frozen-in transport at velocity (2, 1)."""
    length = deck.bounds[1] - deck.bounds[0]
    time = dumps['time']
    translation = time[:, None, None] * np.array([2., 1.])
    position = np.stack((dumps['x'], dumps['y']), axis=-1)
    field = np.stack((dumps['Bx'], dumps['By'], dumps['Bz']), axis=-1)

    def minimumImage(delta):
        return delta - length * np.rint(delta / length)

    offsets = minimumImage(position - translation)
    advectionError = minimumImage(position - position[0] - translation)
    field2 = np.sum(field**2, axis=-1)
    volume = dumps['m'] / dumps['rho']
    magneticWeight = volume * field2
    magneticEnergy = .5 * magneticWeight.sum(axis=1)
    weights = magneticWeight / magneticWeight.sum(axis=1, keepdims=True)
    centroid = np.einsum('tn,tnj->tj', weights, offsets)
    centered = minimumImage(offsets - centroid[:, None, :])
    radii = np.linalg.norm(offsets, axis=-1)
    covariance = np.einsum('tn,tni,tnj->tij', weights, centered, centered)
    widths = np.sqrt(np.linalg.eigvalsh(covariance))
    fieldError2 = np.sum((field - field[0])**2, axis=-1)
    divergenceError = np.sqrt(np.sum(volume * (dumps['h'] * dumps['divB'])**2, axis=1) /
                              (2. * magneticEnergy))
    return [
        dict(time=float(t), magneticEnergy=float(magneticEnergy[i]),
             magneticEnergyChange=float(magneticEnergy[i] / magneticEnergy[0] - 1.),
             relativeFieldRMS=float(np.sqrt(fieldError2[i].sum() / field2[0].sum())),
             advectionRMS=float(np.sqrt(np.mean(np.sum(advectionError[i]**2, axis=-1)))),
             centroidOffset=centroid[i].tolist(), centroidDrift=float(np.linalg.norm(centroid[i]-centroid[0])),
             principalWidths=widths[i].tolist(), aspectRatio=float(widths[i, 1] / widths[i, 0]),
             magneticFractionOutside=float(weights[i, radii[i] >= .3].sum()),
             divergenceRMS=float(divergenceError[i]))
        for i, t in enumerate(time)
    ]
