"""Draw the transported SPMHD vortex and its radial field profile with VisPy."""
import math

import numpy as np
from vispy import io, scene
from vispy.color import Colormap


class VortexFrames:
    def __init__(self, path, nx, vortex, model):
        self.path, self.vortex, self.model = path, vortex, model
        self.canvas = scene.SceneCanvas(size=(960, 560), bgcolor='#101d2c', show=False)
        self.title = self.text('', (44, 37), anchor='left', font_size=17, color='white')
        self.text('Rotational speed in the periodic square', (44, 86), anchor='left', color='white')
        self.text('Magnetic field magnitude', (535, 86), anchor='left', color='white')
        self.text('Line = exact vortex', (535, 116), anchor='left')
        self.text('x / box length', (231, 501))
        self.text('y / box length', (23, 288), rotation=90)
        self.text('Distance from vortex center / radius', (727, 501))
        self.fieldScale = math.sqrt(model.mu) * vortex.peakSpeed
        self.fieldLabel = self.text('', (487, 289), rotation=90)
        self.colors = Colormap(['#283a50', '#43a8a5', '#ffc587'])
        self.particles = scene.visuals.Markers(parent=self.canvas.scene)
        self.profile = scene.visuals.Markers(parent=self.canvas.scene)
        self.exact = scene.visuals.Line(color='#dce9f3', width=2, parent=self.canvas.scene)
        self.pointSize = min(16., 340 / nx)
        for value in (-0.5, 0., 0.5):
            self.text(f'{value:g}', (53 + 356 * (value + 0.5), 476))
            self.text(f'{value:g}', (41, 465 - 356 * (value + 0.5)))
        for ratio in (0., 0.5, 1., 1.5, 2.):
            self.text(f'{ratio:g}', (535 + 194 * ratio, 476))
        for value in (0., 0.5, 1.):
            y = 441 - 283 * value
            scene.visuals.Line(pos=np.array([[535, y], [923, y]], dtype='f'),
                               color='#405467', parent=self.canvas.scene)
            self.text(f'{value:g}', (519, y))
        self.text(f'Color scale 0 to {vortex.peakSpeed:g}', (231, 532))

    def text(self, message, position, *, anchor='center', color='#ccdbe8', **kwargs):
        return scene.visuals.Text(message, pos=position, anchor_x=anchor, color=color,
                                  parent=self.canvas.scene, **kwargs)

    def draw(self, system, step, *, time):
        state = system.state
        position = state.positions
        vortex = self.vortex
        if self.model.volumeDensity is None:
            tag = 'gas reference stress' if self.model.referencePressure else 'unshifted stress'
        elif self.model.volumeExponent == 1.:
            tag = 'fixed volume'
        else:
            tag = f'volume exponent χ={self.model.volumeExponent:g}'
        self.title.text = f'Compact MHD vortex   |   boost = {vortex.boost:g}   |   {tag}   |   t = {time:.3f}'

        points = (position.detach().cpu().numpy() + 0.5) % 1.
        xy = np.column_stack((53 + 356 * points[:, 0], 465 - 356 * points[:, 1]))
        velocity = state.velocities.detach().cpu().numpy().copy()
        velocity[:, 0] -= vortex.boost
        speed = np.linalg.norm(velocity, axis=1)
        self.particles.set_data(xy.astype('f'), face_color=self.colors.map(np.clip(speed / vortex.peakSpeed, 0., 1.)),
                                edge_width=0, size=self.pointSize)

        radius = vortex.offset(position, time).norm(dim=1).detach().cpu().numpy() / vortex.radius
        field = state.magneticField.norm(dim=1).detach().cpu().numpy()
        scale = max(self.fieldScale, field.max())
        self.fieldLabel.text = f'|B| / {scale:.3g}'
        keep = radius <= 2.
        xy = np.column_stack((535 + 194 * radius[keep], 441 - 283 * field[keep] / scale))
        self.profile.set_data(xy.astype('f'), face_color='#59dfce', edge_width=0, size=3.)
        radial = np.linspace(0., 2., 301)
        # Sample the same analytic reference along a periodic radial ray.
        ray = position.new_zeros((radial.size, 2))
        ray[:, 0] = vortex.boost * time
        ray[:, 1] = ray.new_tensor(radial * vortex.radius)
        visible = radial <= (0.5 / vortex.radius)
        exact = vortex.reference(ray, time)['field'].norm(dim=1).detach().cpu().numpy()
        exact[~visible] = 0.
        xy = np.column_stack((535 + 194 * radial, 441 - 283 * exact / scale))
        self.exact.set_data(pos=xy.astype('f'))
        io.write_png(str(self.path / f'frame_{step:06d}.png'), self.canvas.render())

    def close(self):
        self.canvas.close()
