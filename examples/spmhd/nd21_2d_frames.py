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
        self.canvas = scene.SceneCanvas(size=(1110, 510), bgcolor='#102036', show=False)
        parent = self.canvas.scene
        self.heading = self.label('', 32, 31, font_size=17, anchor_x='left')
        self.colors = Colormap(['#293a6d', '#256e99', '#1aa99d', '#a2d58d', '#ffe596'])
        self.diverging = Colormap(['#55bbdd', '#172a41', '#ffb153'])
        self.arrays = [scene.visuals.Markers(parent=parent) for _ in range(3)]
        captions = ('Vertical field  Bz', 'Transverse field vs. exact wave', 'Divergence error') if deck.wave else (
            'Density', 'Magnetic pressure', 'Divergence error')
        self.foot = []
        for i, label in enumerate(captions):
            x = 191 + 363*i
            self.label(label, x, 85, font_size=13)
            self.foot.append(self.label('', x, 469, font_size=10))
        if deck.wave:
            self.line = scene.visuals.Line(color='#ffb153', width=2., parent=parent)
            for y in [116., 276., 436.]:
                scene.visuals.Line(pos=np.array([[394, y], [714, y]], dtype='f'), color='#466079', parent=parent)
            self.arrays[1].set_gl_state('translucent', depth_test=False)
            self.line.set_gl_state('translucent', depth_test=False)

    def label(self, title, x, y, **kwargs):
        return scene.visuals.Text(title, pos=(x, y), color='#e4edf6', parent=self.canvas.scene, **kwargs)

    def draw(self, row, step):
        deck = self.deck
        self.heading.text = f"{self.title}   /   {deck.name}   /   t = {row['time']:.4f}   /   step {step}"
        lo, hi = deck.bounds
        pos = (np.column_stack((row['x'], row['y'])) - lo) / (hi-lo)
        width = 320 * (hi[0]-lo[0]) / (hi[1]-lo[1])
        xy = np.column_stack(((pos[:, 0] - .5)*width + 191., 436. - pos[:, 1]*320.))
        size = 1.1 * np.sqrt(320*width / len(xy))
        err = divergence(row)
        if deck.wave:
            coord = np.linspace(0., 1., 401)
            field = np.sqrt(.75)*row['By'] - .5*row['Bx']
            uv = np.column_stack((394+320*(wavePhase(row)/(2*np.pi) % 1.), 276-1333*field))
            self.arrays[1].set_data(uv.astype('f'), size=3., edge_width=0., face_color='#67dcca')
            self.line.set_data(pos=np.column_stack((394+320*coord, 276-133.3*np.sin(2*np.pi*coord))).astype('f'))
            self.foot[1].text = 'Phase in cycles, 0 to 1   /   exact in orange'
            fields = [(0, row['Bz'], -.1, .1, self.diverging)]
        else:
            pressure = .5*sum(row[k]**2 for k in ('Bx', 'By', 'Bz'))
            fields = [(0, row['rho'], 0., .65, self.colors), (1, pressure, 0., .18, self.colors)]
        fields.append((2, np.log10(np.maximum(err, 1.e-12)), -6., -1., self.colors))
        for i, data, low, high, cmap in fields:
            color = cmap.map(np.clip((data-low)/(high-low), 0., 1.))
            self.arrays[i].set_data((xy + [363*i, 0]).astype('f'), size=size, edge_width=0., face_color=color)
            self.foot[i].text = (f'log10 scale  −6 to −1   /   mean = {err.mean():.2e}' if i == 2
                                 else f'Scale  {low:g} to {high:g}   /   peak = {data.max():.4g}')
        io.write_png(str(self.path / f'frame_{step:06d}.png'), self.canvas.render())

    def close(self):
        self.canvas.close()
