"""VisPy frames for the periodic 3D Phantom linear-wave comparisons."""
from pathlib import Path

import numpy as np
from vispy import io, scene

from warpSPH.sample.spmhd_phantom import (
    BACKGROUND_BY, DENSITY_AMPLITUDE, WAVE_NUMBER, XMAX, XMIN, phantomWaveMode,
)


class WaveFrames:
    def __init__(self, root, case, label, *, cleanSigma=None):
        self.root = Path(root)
        self.oblique = case.startswith('alfven')
        self.seed = case.startswith('seed')
        if self.seed:
            self.sigma = cleanSigma
            self.initialH = None
            self.speed = 0.
            self.caseTitle = 'Longitudinal divergence mode'
            titles = ('Longitudinal field Bx  /  3e-5', 'Cleaning scalar psi / ch  /  3e-5')
        elif self.oblique:
            self.speed = -1.
            self.caseTitle = 'Oblique circularly polarized Alfven wave'
            titles = ('Density perturbation  /  1e-3', 'Transverse field B2  /  0.05')
        else:
            self.speed, _, _, self.byAmplitude, _ = phantomWaveMode(case)
            self.caseTitle = 'Fast magnetosonic wave' if case.startswith('fast') else 'Slow magnetosonic wave'
            titles = ('Density perturbation  /  1e-4', 'Transverse magnetic perturbation  /  1e-4')
        self.canvas = scene.SceneCanvas(size=(1170, 550), show=False, bgcolor='#102036')
        self.top = self._label('', 585, 34, 18)
        self.subtitle = self._label('', 585, 69, 12)
        self.label = label
        self.mesh = np.linspace(XMIN[0], XMAX[0], 550)
        self.panels = []
        for col, title in enumerate(titles):
            origin = 67 + 573*col
            self._label(title, origin+245, 126, 14)
            for y in (-4., -2., 0., 2., 4.):
                coordinates = self._coords(origin, [XMIN[0], XMAX[0]], [y, y])
                scene.visuals.Line(pos=coordinates, color='#324b65', parent=self.canvas.scene)
                self._label(f'{y:+g}' if y else '0', origin-23, coordinates[0, 1], 10)
            for x in (-1.5, -.5, .5, 1.5):
                xy = self._coords(origin, [x], [-4.])
                self._label(f'{x:g}', xy[0, 0], 432, 10)
            axis = 'x in periodic box' if self.seed else 'x along propagation  /  wavelengths'
            self._label(axis, origin+245, 462, 11)
            footer = self._label('', origin+245, 508, 11)
            line = scene.visuals.Line(color='#ffb96e', width=2., parent=self.canvas.scene)
            dots = scene.visuals.Markers(parent=self.canvas.scene)
            for item in (line, dots):
                item.set_gl_state('translucent', depth_test=False)
            self.panels.append((origin, footer, line, dots))

    def _label(self, text, x, y, font):
        return scene.visuals.Text(text, pos=(x, y), font_size=font, color='#e4edf6',
                                  parent=self.canvas.scene)

    @staticmethod
    def _coords(origin, x, y):
        return np.column_stack((origin+490*(np.asarray(x)-XMIN[0])/(XMAX[0]-XMIN[0]),
                                286-31*np.asarray(y))).astype(np.float32)

    def draw(self, row, step):
        t = float(row['time'])
        if self.seed:
            from seed_metrics import seedSolution
            if self.initialH is None:
                self.initialH = float(np.average(row['h'], weights=1./row['rho']))
            b, phi = seedSolution(t, self.sigma, self.initialH)
            x = row['x']
            panels = ((row['Bx'], b, np.sin, 3.e-5), (row['phi'], phi, np.cos, 3.e-5))
        elif self.oblique:
            from phantom_alfven import waveCoordinates
            x, b2, _ = waveCoordinates(row)
            panels = ((row['rho']-1., 0., np.cos, 1.e-3), (b2, .1, np.sin, .05))
        else:
            x = row['x']
            by = row['By']-BACKGROUND_BY if 'By' in row else None
            panels = ((row['rho']-1., DENSITY_AMPLITUDE, np.cos, 1.e-4),
                      (by, self.byAmplitude, np.cos, 1.e-4))
        self.top.text = f'{self.label}   /   {self.caseTitle}'
        self.subtitle.text = (f't / period = {t*abs(self.speed):.2f}   •   step {step}'
                              f'   •   {len(x):,} particles in 3D   •   exact in gold')
        phase = WAVE_NUMBER*(x-XMIN[0]-self.speed*t)
        exactPhase = WAVE_NUMBER*(self.mesh-XMIN[0]-self.speed*t)
        if self.seed:
            k = 2.*np.pi/(XMAX[0]-XMIN[0])
            phase = k*(x-XMIN[0])
            exactPhase = k*(self.mesh-XMIN[0])
            mode = 'off' if self.sigma is None else f'sigma = {self.sigma:g}'
            self.subtitle.text = (f't = {t:.3f}   •   step {step}   •   {len(x):,} particles'
                                  f'   •   cleaning {mode}   •   linear solution in gold')
        for (origin, footer, line, dots), (perturbed, amplitude, mode, scale) in zip(
                self.panels, panels, strict=True):
            if perturbed is not None:
                meanError = np.mean(np.abs(perturbed-amplitude*mode(phase)))
                footer.text = f'Mean absolute error  {meanError:.3e}'
                dots.visible = True
                dots.set_data(self._coords(origin, x, perturbed/scale), size=3.,
                              edge_width=0., face_color='#6edbc9')
            else:
                dots.visible = False
                footer.text = 'Field absent from this small dump'
            line.set_data(pos=self._coords(origin, self.mesh, amplitude*mode(exactPhase)/scale))
        io.write_png(str(self.root/f'frame_{step:06d}.png'), self.canvas.render())

    def close(self):
        self.canvas.close()
