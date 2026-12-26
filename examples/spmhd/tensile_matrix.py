"""Run the NDSPMHD tensile cases serially and retain every failed comparison."""
import json
from pathlib import Path

from nd21_matrix import matrixParser, runMatrix
from nd21_2d_reference import CASES, UNSTABLE, WAVE
from validate_nd21_2d import compare


CASES_TO_RUN = tuple(name for name, deck in CASES.items()
                     if deck in (WAVE, UNSTABLE) or deck.equilibrium is not None)


def score(case, reference, candidate, args):
    result = compare(reference, candidate)
    if case == 'munstable' and args.velocityControl:
        from nd21_2d_reference import deckMetadata
        from tensile_metrics import waveSensitivity
        from validate_nd21 import load

        metadata = json.loads((args.velocityControl/'case.json').read_text())
        if metadata != dict(deckMetadata(UNSTABLE), perturbVelocity=True):
            raise ValueError('Expected the one-ULP munstable control')
        result['sensitivity'] = waveSensitivity(load(reference/'release/dumps.npz'),
                                                load(candidate/'dumps.npz'),
                                                load(args.velocityControl/'dumps.npz'), UNSTABLE)
    return result


def main():
    parser = matrixParser(__doc__, CASES_TO_RUN)
    parser.add_argument('--velocityControl', type=Path, help='Optional one-ULP munstable capture')
    args = parser.parse_args()
    if args.velocityControl and 'munstable' not in args.cases:
        parser.error('--velocityControl requires munstable')
    runMatrix(args, score)


if __name__ == '__main__':
    main()
