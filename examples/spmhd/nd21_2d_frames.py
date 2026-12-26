"""Shared VisPy particle frames for the periodic NDSPMHD fixtures."""
import numpy as np
from vispy import io, scene
from vispy.color import Colormap


def divergence(row):
    norm = np.sqrt(sum(row[k]**2 for k in ('Bx', 'By', 'Bz')))
    return row['h'] * np.abs(row['divB']) / np.maximum(norm, 1.e-14)


def wavePhase(row):
    return 2*np.pi * (np.sqrt(.75)*row['x'] + .5*row['y'] + row['time'])


class Frames:
    def __init__(self, path, deck, title):
        self.path, self.deck, self.title = path, deck, title
        self.rotor = deck.name == 'mrotor'
        self.blast = deck.blast
        self.loop = deck.name == 'jadvect'
        self.equilibrium = deck.equilibrium is not None
        self.ohmic = deck.ohmicEta is not None
        self.wave = deck.wave and not self.equilibrium and not self.ohmic
        self.layer = deck.layer
        self.sheet = deck.sheet
        fourPanels = self.rotor or self.blast or self.layer or self.sheet
        self.offsets = [(0, 0), (363, 0), (0, 435), (363, 435)] if fourPanels else [
            (0, 0), (363, 0), (726, 0)]
        self.canvas = scene.SceneCanvas(size=(746, 946) if fourPanels else (1110, 510),
                                        bgcolor='#102036', show=False)
        parent = self.canvas.scene
        self.heading = self.label('', 32, 31, font_size=14 if self.layer or self.sheet else 17, anchor_x='left')
        self.colors = Colormap(['#293a6d', '#256e99', '#1aa99d', '#a2d58d', '#ffe596'])
        self.diverging = Colormap(['#55bbdd', '#172a41', '#ffb153'])
        self.arrays = [scene.visuals.Markers(parent=parent) for _ in self.offsets]
        captions = ('Vertical field  Bz', 'Transverse field vs. exact wave', 'Divergence error') if self.wave else (
            'Density', 'Magnetic pressure', 'Divergence error')
        if self.sheet:
            captions = ('Transverse field  By', 'Horizontal field  Bx', 'Gas pressure', 'h |div B| / initial field scale')
        if self.ohmic:
            captions = ('Vertical field  Bz', 'Magnetic amplitude', 'Divergence error')
        if self.equilibrium:
            captions = ('Density', 'Field-parallel velocity  vx', 'Divergence error')
        if self.loop:
            captions = ('Horizontal field  Bx', 'Magnetic pressure', 'h |div B| / initial field scale')
        if self.rotor:
            captions = ('Density', 'Gas pressure', 'Mach number', 'Magnetic pressure')
        if self.blast:
            captions = ('Density', 'Gas pressure (log10)', 'Magnetic pressure', 'Divergence error')
        if self.layer:
            captions = ('Density', 'Normal velocity', 'Total pressure' if deck.contact else 'Transverse field',
                        'Divergence error')
        if fourPanels:
            for markers in self.arrays:
                markers.set_gl_state('translucent', depth_test=False)
        self.foot = []
        for label, (dx, dy) in zip(captions, self.offsets, strict=True):
            x = 191 + dx
            self.label(label, x, 85 + dy, font_size=13)
            self.foot.append(self.label('', x, 469 + dy, font_size=10))
        if self.wave:
            self.line = scene.visuals.Line(color='#ffb153', width=2., parent=parent)
            for y in [116., 276., 436.]:
                scene.visuals.Line(pos=np.array([[394, y], [714, y]], dtype='f'), color='#466079', parent=parent)
            self.arrays[1].set_gl_state('translucent', depth_test=False)
            self.line.set_gl_state('translucent', depth_test=False)

    def label(self, title, x, y, **kwargs):
        return scene.visuals.Text(title, pos=(x, y), color='#e4edf6', parent=self.canvas.scene, **kwargs)

    def draw(self, row, step):
        deck = self.deck
        case = f'Ohmic η={deck.ohmicEta:g}' if self.ohmic else deck.name
        if self.sheet:
            case = 'Sheet' if deck.alphaBMin else 'Sheet, no AR'
            if deck.imagforce == 2:
                case += ' F2'
        if self.equilibrium:
            lattice = 'perturbed' if deck.perturbed else 'ordered'
            case = f'force {deck.imagforce}   /   beta {deck.equilibrium:g}   /   {lattice}'
        if self.layer:
            case = f'Contact αu={deck.alphaUMin:g}' if deck.contact else f'KH Bx={deck.layerBx:g}'
            if deck.unseeded:
                case += ' unseeded'
        self.heading.text = f"{self.title}   /   {case}   /   t = {row['time']:.4f}   /   step {step}"
        lo, hi = deck.bounds
        pos = (np.column_stack((row['x'], row['y'])) - lo) / (hi-lo)
        width, height = 320 * (hi-lo) / max(hi-lo)
        xy = np.column_stack(((pos[:, 0] - .5)*width + 191., 276. - (pos[:, 1]-.5)*height))
        size = 1.1 * np.sqrt(height*width / len(xy))
        if self.rotor:
            size = max(2.5, size)
        if self.sheet:
            fields = [(0, row['By'], -1.25, 1.25, self.diverging), (1, row['Bx'], -.2, .2, self.diverging),
                      (2, row['p'], .05, .6, self.colors)]
        elif self.layer:
            third = row['By']
            limit = .15*deck.layerBx
            low, high, cmap = -limit, limit, self.diverging
            if deck.contact:
                third = row['p'] + .5*sum(row[k]**2 for k in ('Bx', 'By', 'Bz'))
                low, high, cmap = 2.125, 3.125, self.colors
            fields = [(0, row['rho'], .75, 2.25, self.colors), (1, row['vy'], -.1, .1, self.diverging),
                      (2, third, low, high, cmap)]
        elif self.equilibrium:
            size *= .65
            fields = [(0, row['rho'], .95, 1.05, self.colors), (1, row['vx'], -.05, .05, self.diverging)]
        elif self.ohmic:
            amplitude = np.sqrt(sum(row[k]**2 for k in ('Bx', 'By', 'Bz')))
            fields = [(0, row['Bz'], -.1, .1, self.diverging), (1, amplitude, .075, .1, self.colors)]
        elif self.wave:
            coord = np.linspace(0., 1., 401)
            field = np.sqrt(.75)*row['By'] - .5*row['Bx']
            uv = np.column_stack((394+320*(wavePhase(row)/(2*np.pi) % 1.), 276-1333*np.clip(field, -.12, .12)))
            self.arrays[1].set_data(uv.astype('f'), size=3., edge_width=0., face_color='#67dcca')
            self.line.set_data(pos=np.column_stack((394+320*coord, 276-133.3*np.sin(2*np.pi*coord))).astype('f'))
            clipped = np.count_nonzero(abs(field) > .12)
            self.foot[1].text = (f'Exact in orange   /   {clipped} outside ±0.12' if clipped
                                 else 'Phase in cycles, 0 to 1   /   exact in orange')
            fields = [(0, row['Bz'], -.1, .1, self.diverging)]
        elif self.rotor:
            from nd21_rotor_metrics import fields as rotorFields
            data = rotorFields(row)
            ranges = dict(density=17., pressure=3., mach=5.5, magneticPressure=4.)
            fields = [(i, data[k], 0., high, self.colors) for i, (k, high) in enumerate(ranges.items())]
        elif self.blast:
            pressure = np.log10(np.maximum(row['p'], 1.e-2))
            magneticPressure = .5*sum(row[k]**2 for k in ('Bx', 'By', 'Bz'))
            fields = [(0, row['rho'], 0., 4., self.colors), (1, pressure, -1., 2., self.colors),
                      (2, magneticPressure, 0., 200., self.colors)]
        else:
            pressure = .5*sum(row[k]**2 for k in ('Bx', 'By', 'Bz'))
            if self.loop:
                fields = [(0, row['Bx'], -.001, .001, self.diverging), (1, pressure, 0., 5.e-7, self.colors)]
            else:
                fields = [(0, row['rho'], 0., .65, self.colors), (1, pressure, 0., .18, self.colors)]
        divergencePanel = None
        if not self.rotor:
            divergencePanel = len(self.arrays)-1
            err = row['h'] * np.abs(row['divB']) / 1.e-3 if self.loop else divergence(row)
            if self.sheet:
                err = row['h'] * np.abs(row['divB'])
            fields.append((divergencePanel, np.log10(np.maximum(err, 1.e-12)), -6., -1., self.colors))
        for i, data, low, high, cmap in fields:
            color = cmap.map(np.clip((data-low)/(high-low), 0., 1.))
            self.arrays[i].set_data((xy + self.offsets[i]).astype('f'), size=size, edge_width=0., face_color=color)
            self.foot[i].text = (f'log10 scale  −6 to −1   /   mean = {err.mean():.2e}' if i == divergencePanel
                                 else f'Scale  {low:g} to {high:g}   /   peak = {data.max():.4g}')
        io.write_png(str(self.path / f'frame_{step:06d}.png'), self.canvas.render())

    def close(self):
        self.canvas.close()
