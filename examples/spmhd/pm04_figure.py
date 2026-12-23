"""Extract Figure 2 or 3 data from the vector preprint of Price & Monaghan I.

Run offline with numpy and pypdf. Only this script needs the PDF reader.
The coordinates, tick labels and path ordering are specific to this PDF.
"""
import argparse
import hashlib
from pathlib import Path
import re

import numpy as np


PAPER = '44f331aa6b102d814748969d4189de3bd1e611d46b560cfd142aae2c6c60f424'
FIELDS = ('rho', 'p', 'vx', 'vy', 'By', 'u')
TICKS = ((.2, .4, .6, .8, 1.), (.5, 1.), (0., .5), (-1.5, -1., -.5, 0.),
         (-1., -.5, 0., .5, 1.), (1., 1.5, 2.))
SWITCH_ON_TICKS = ((.2, .4, .6, .8, 1.), (.2, .4, .6, .8, 1.), (0., .2, .4, .6, .8),
                   (-.5, 0.), (0., .5, 1.), (.8, 1., 1.2, 1.4))
CIRCLE = re.compile(r'([.0-9]+) ([.0-9]+) m\n((?:[.0-9 ]+c\n){4})f\n')
LINE = re.compile(r'([.0-9]+) ([.0-9]+) m\n([.0-9]+) ([.0-9]+) l\nS\n')


def calibration(coords, labels):
    if len(coords) != len(labels):
        raise ValueError('Unexpected number of major axis ticks')
    transform = np.poly1d(np.polyfit(coords, labels, 1))
    if np.max(np.abs(transform(coords) - labels)) > .001:
        raise ValueError('Nonlinear axis or misidentified major ticks')
    return transform


def extract(path, figure=2):
    if figure == 2:
        page, count, ticks, time, gamma, joinTolerance = 8, 804, TICKS, .1, 2., 0.
    elif figure == 3:
        page, count, ticks, time, gamma, joinTolerance = 9, 800, SWITCH_ON_TICKS, .15, 5 / 3, .02
    else:
        raise ValueError('Expected Paper I Figure 2 or 3')
    if hashlib.sha256(path.read_bytes()).hexdigest() != PAPER:
        raise ValueError('Expected the vector PDF of astro-ph/0310789 with the documented SHA-256')
    from pypdf import PdfReader
    raw = PdfReader(path).pages[page].get_contents().get_data().decode('latin1')
    circles = list(CIRCLE.finditer(raw))
    if len(circles) != count * len(FIELDS):
        raise ValueError(f'Expected {count} particles in each of the six panels')
    lines = np.array([list(map(float, match)) for match in LINE.findall(raw)])
    a, b, c, d = lines.T
    majorX = (a == c) & (b == 5331.68) & np.isclose(d - b, 42.59, atol=.02)
    majorY = (b == d) & np.isclose(c - a, 42.59, atol=.02)
    panels = {}
    positions = []
    for i, key in enumerate(FIELDS):
        row, col = divmod(i, 2)
        left = (1261.4, 3311.73)[col]
        bottom = (5331., 3491., 1651.)[row]
        x = calibration(a[majorX & (a > left) & (a < left + 1621)], (-.5, 0., .5))
        y = calibration(b[majorY & (a == left) & (b > bottom) & (b < bottom + 1438)], ticks[i])
        markers = circles[count * i:count * (i + 1)]
        # The first path vertex is at three o'clock, the second arc ends at nine.
        centres = [(float(m[1]) + float(m[3].splitlines()[1].split()[4])) / 2 for m in markers]
        positions.append(x(centres))
        panels[key] = y([float(m[2]) for m in markers])

        # The following contiguous stroke is the comparison line. Preserve
        # the order of its vertical jumps. In Fig. 3, some duplicated segment
        # endpoints differ by .01 in the PDF stream, below the plot resolution.
        cursor = markers[-1].end()
        polyline = []
        while line := LINE.match(raw, cursor):
            x0, y0, x1, y1 = map(float, line.groups())
            if polyline:
                lastX, lastY = polyline[-1]
                if max(abs(x0 - lastX), abs(y0 - lastY)) > joinTolerance:
                    break
            if not polyline:
                polyline.append((x0, y0))
            polyline.append((x1, y1))
            cursor = line.end()
        if len(polyline) < 2:
            raise ValueError(f'Missing reference stroke for {key}')
        xs, ys = np.asarray(polyline).T
        if x(xs[0]) > -.5 or x(xs[-1]) < .5 or np.any(np.diff(xs) < 0):
            raise ValueError(f'Incomplete reference stroke for {key}')
        panels['line_' + key] = np.stack((x(xs), y(ys)))
    panels['x'] = np.mean(positions, axis=0)
    if np.max(np.ptp(positions, axis=0)) > .0005 or np.any(np.diff(panels['x']) <= 0):
        raise ValueError('Particle positions do not align across the figure')
    if np.max(np.abs(panels['p'] - (gamma - 1) * panels['rho'] * panels['u'])) > .002:
        raise ValueError('Inconsistent pressure and thermal energy panels')
    if figure == 3:
        panels['figure'] = figure
    return dict(panels, time=time, paper=PAPER)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--figure', type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    data = extract(args.pdf, figure=args.figure)
    np.savez(args.target, **data)
    for key in FIELDS:
        print(f"{key:>3}  {len(data[key])} dots, {data['line_' + key].shape[1]} line vertices")
