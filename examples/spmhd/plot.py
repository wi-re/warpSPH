"""VisPy profiles for the dimensionless unit-box controls."""
import numpy as np
from vispy import io, scene


class Profiles:
    def __init__(self, case, path, model):
        self.case, self.path, self.model = case, path, model
        self.canvas = scene.SceneCanvas(size=(960, 560), bgcolor='#101d2c', show=False)
        parent = self.canvas.scene
        self.title = scene.visuals.Text('', pos=(48, 37), anchor_x='left', font_size=17,
                                        color='white', parent=parent)
        labels = ('By', 'Bz') if case == 'alfven' else ('Bx', 'psi / c_h')
        self.scale = 0.1 if case == 'alfven' else 0.01
        if case in ('sound', 'guide'):
            labels = ('vx', 'density - 1')
            self.scale = 0.001
        self.points = []
        self.ticks = []
        self.reference = []
        if case == 'alfven':
            scene.visuals.Text('Line = exact solution', pos=(899, 37), color='#ccdbe8',
                               anchor_x='right', parent=parent)
        for row, label in enumerate(labels):
            y = 173 + row * 214
            for sign in (-1, 0, 1):
                level = y - 80 * sign
                scene.visuals.Line(pos=np.array([[116, level], [915, level]], dtype='f'),
                                   color='#405467', parent=parent)
                self.ticks.append((sign, scene.visuals.Text(
                    f'{sign * self.scale:g}', pos=(92, level), color='#ccdbe8',
                    anchor_x='right', parent=parent)))
            scene.visuals.Text(label, pos=(116, y - 98), color='white', anchor_x='left', parent=parent)
            if case == 'alfven':
                self.reference.append(scene.visuals.Line(color='#cdd6e0', parent=parent))
            self.points.append(scene.visuals.Markers(parent=parent))
        for x in np.linspace(-0.5, 0.5, 5):
            scene.visuals.Text(f'{x:g}', pos=(116 + 799 * (x + 0.5), 501), color='white', parent=parent)
        scene.visuals.Text('x / box length', pos=(515, 533), color='#ccdbe8', parent=parent)

    def draw(self, system, step):
        s = system.state
        wave = self.case == 'alfven'
        name = 'Circular Alfvén wave' if wave else 'Longitudinal divergence seed'
        if wave:
            x = np.linspace(-0.5, 0.5, 501)
            phase = 2 * np.pi * (x - system.t / np.sqrt(self.model.mu))
            for row, y in enumerate((np.cos(phase), np.sin(phase))):
                xy = np.column_stack((116 + 799 * (x + 0.5), 173 + row * 214 - 80 * y))
                self.reference[row].set_data(pos=xy.astype('f'))
        elif self.case in ('sound', 'guide'):
            name = ('Guide field' if self.case == 'guide' else 'Acoustic control')
            name += f'   |   xi = {self.model.tensileCorrection:g}'
        else:
            name += '   |   ' + ('off' if self.model.cleaningSigma is None
                                 else f'sigma = {self.model.cleaningSigma:g}')
        if self.model.usesReferenceStress:
            name += '   |   shifted stress'
        self.title.text = f'{name}     |     t = {system.t:.4f}     |     N = {len(s.positions)}'
        b = s.magneticField
        series = (b[:, 1], b[:, 2]) if wave else (b[:, 0], s.cleaning)
        if self.case in ('sound', 'guide'):
            series = (s.velocities[:, 0], s.densities - 1)
        peak = max(float(values.abs().max()) for values in series)
        if peak > 1.01 * self.scale:
            self.scale *= 2 ** np.ceil(np.log2(peak / self.scale))
            for sign, tick in self.ticks:
                tick.text = f'{sign * self.scale:.3g}'
        for row, values in enumerate(series):
            xy = np.column_stack((116 + 799 * (s.positions[:, 0].numpy() + 0.5),
                                  173 + row * 214 - 80 * values.numpy() / self.scale))
            self.points[row].set_data(xy.astype('f'), face_color=('#59dfce', '#ffc17c')[row],
                                      edge_width=0, size=7)
        io.write_png(str(self.path / f'frame_{step:06d}.png'), self.canvas.render())

    def close(self):
        self.canvas.close()
