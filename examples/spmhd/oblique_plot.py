"""VisPy particle map and phase profile for the oblique SPMHD control."""
import numpy as np
from vispy import io, scene
from vispy.color import Colormap


class ObliqueFrames:
    def __init__(self, path, nx, mode, model):
        self.path, self.mode, self.model = path, mode, model
        self.canvas = scene.SceneCanvas(size=(960, 560), bgcolor='#101d2c', show=False)
        parent = self.canvas.scene
        self.title = scene.visuals.Text('', pos=(44, 36), anchor_x='left', font_size=17,
                                        color='white', parent=parent)
        self.pointSize = min(16, 340 / nx)
        self.colors = Colormap(['#297ca7', '#31455c', '#e5a36c'])
        self.map = scene.visuals.Markers(parent=parent)
        self.profile = scene.visuals.Markers(parent=parent)
        self.reference = scene.visuals.Line(color='#dce9f3', width=2, parent=parent)
        scene.visuals.Text('Density perturbation in the periodic square', pos=(44, 85), color='white',
                           anchor_x='left', font_size=12, parent=parent)
        scene.visuals.Text('Transverse magnetic perturbation', pos=(488, 85), color='white',
                           anchor_x='left', font_size=12, parent=parent)
        scene.visuals.Text('Line = linear reference', pos=(488, 116), color='#ccdbe8',
                           anchor_x='left', parent=parent)
        scene.visuals.Text('x / box length', pos=(231, 498), color='#ccdbe8', parent=parent)
        scene.visuals.Text('y / box length', pos=(25, 287), rotation=90, color='#ccdbe8', parent=parent)
        scene.visuals.Text('Spatial phase / 2π', pos=(726, 498), color='#ccdbe8', parent=parent)
        for value in (-0.5, 0, 0.5):
            scene.visuals.Text(f'{value:g}', pos=(53 + 356 * (value + 0.5), 476), color='#ccdbe8', parent=parent)
            scene.visuals.Text(f'{value:g}', pos=(41, 465 - 356 * (value + 0.5)), color='#ccdbe8', parent=parent)
        for value in (0, 0.25, 0.5, 0.75, 1):
            scene.visuals.Text(f'{value:g}', pos=(530 + 393 * value, 476), color='#ccdbe8', parent=parent)
        for value in (-1, 0, 1):
            y = 298 - 124 * value
            scene.visuals.Line(pos=np.array([[530, y], [923, y]], dtype='f'),
                               color='#405467', parent=parent)
            scene.visuals.Text(f'{value:g}', pos=(513, y), color='#ccdbe8', parent=parent)
        self.fieldScale = float(mode.fieldAmplitude.norm())
        self.fieldTick = scene.visuals.Text(f'δB / {self.fieldScale:.3g}', pos=(475, 298), rotation=90,
                                            color='#ccdbe8', parent=parent)
        self.legend = scene.visuals.Text('Density: blue = −0.001   /   orange = +0.001',
                                         pos=(231, 530), color='#ccdbe8', parent=parent)

    def draw(self, system, step, *, time=None):
        state = system.state
        time = system.t if time is None else time
        stress = 'shifted stress' if self.model.usesReferenceStress else f'ξ = {self.model.tensileCorrection:g}'
        self.title.text = (f'{self.mode.family.capitalize()} magnetosonic wave   |   β = 1/8   |   '
                           f'{stress}   |   t / T = {time / self.mode.period:.3f}')
        positions = (state.positions.cpu().numpy() + 0.5) % 1
        xy = np.column_stack((53 + 356 * positions[:, 0], 465 - 356 * positions[:, 1]))
        density = (state.densities.cpu().numpy() - 1) / self.mode.densityAmplitude
        self.map.set_data(xy.astype('f'), face_color=self.colors.map(np.clip(density / 2 + 0.5, 0, 1)),
                          edge_width=0, size=self.pointSize)

        perturbation = (state.magneticField - self.mode.backgroundField) @ self.mode.transverse
        phase = (state.positions @ self.mode.wavevector).cpu().numpy() / (2 * np.pi) % 1
        scale = max(self.fieldScale, float(perturbation.abs().max()))
        self.fieldTick.text = f'δB / {scale:.3g}'
        xy = np.column_stack((530 + 393 * phase, 298 - 124 * perturbation.cpu().numpy() / scale))
        self.profile.set_data(xy.astype('f'), face_color='#59dfce', edge_width=0, size=4)
        phase = np.linspace(0, 1, 401)
        magnitude = float(self.mode.fieldAmplitude @ self.mode.transverse)
        exact = magnitude * np.cos(2 * np.pi * (phase - time / self.mode.period))
        xy = np.column_stack((530 + 393 * phase, 298 - 124 * exact / scale))
        self.reference.set_data(pos=xy.astype('f'))
        io.write_png(str(self.path / f'frame_{step:06d}.png'), self.canvas.render())

    def close(self):
        self.canvas.close()
