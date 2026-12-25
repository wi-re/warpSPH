"""VisPy profiles for the central Brio–Wu wave fan."""
import numpy as np
from vispy import io, scene


class BrioWuProfiles:
    def __init__(self, path, reference, *, paper=False, tube='mshk1'):
        self.paper = paper
        self.caseTitle = 'Brio–Wu shock tube'
        self.path = path
        self.reference = reference
        height = 880 if tube == 'mshk3' else 690
        self.canvas = scene.SceneCanvas(size=(960, height), bgcolor='#101d2c', show=False)
        parent = self.canvas.scene
        self.title = scene.visuals.Text('', pos=(47, 30), anchor_x='left',
                                        font_size=17, color='white', parent=parent)
        panels = (
            ('rho', 'Density', (0., 1.1)), ('p', 'Gas pressure', (0., 1.1)),
            ('vx', 'Normal velocity', (-0.2, 1.)), ('vy', 'Transverse velocity', (-1.6, 0.4)),
            ('By', 'Transverse field', (-1.2, 1.2)),
            ('u', 'Thermal energy', (0.5, 2.5)) if paper else ('Bx', 'Normal field', (0.6, 0.9)),
        )
        if paper and reference.get('figure', 2) == 3:
            limits = ((0., 1.1), (0., 1.1), (-.1, .9), (-1.2, .2), (-.1, 1.1), (.5, 2.))
            panels = [(k, label, span) for (k, label, _), span in zip(panels, limits, strict=True)]
        if tube == 'mshk3':
            limits = ((.9, 2.), (.8, 2.6), (-.1, 1.3), (-.4, .4), (.9, 1.9), (1., 2.2))
            panels = [(k, label, span) for (k, label, _), span in zip(panels, limits, strict=True)]
            panels += [('vz', 'Velocity z', (-.1, .6)), ('Bz', 'Magnetic field z', (.3, 1.1))]
        elif tube == 'mshk7':
            limits = ((0., 4.), (0., 180.), (-11., 11.), (-2., 2.), (1., 6.), (0., 90.))
            panels = [(k, label, span) for (k, label, _), span in zip(panels, limits, strict=True)]
        self.panels = []
        for index, (key, label, limits) in enumerate(panels):
            row, col = divmod(index, 2)
            x0, y0 = 103 + 460 * col, 88 + 191 * row
            scene.visuals.Text(label, pos=(x0, y0 - 19), anchor_x='left',
                               color='white', parent=parent)
            ticks = []
            for fraction in (0., 0.5, 1.):
                y = y0 + 128 * (1 - fraction)
                scene.visuals.Line(pos=np.array([[x0, y], [x0 + 347, y]], dtype='f'),
                                   color='#405467', parent=parent)
                ticks.append(scene.visuals.Text('', pos=(x0 - 10, y), anchor_x='right',
                                                color='#ccdbe8', parent=parent))
            points = scene.visuals.Markers(parent=parent)
            line = scene.visuals.Line(color='#ffbc70' if paper else '#e0e8ef',
                                      width=2 if paper else 1, parent=parent)
            if paper:
                # Fully overlapping discs otherwise occlude one another's
                # antialiased edges and the overlaid reference on the dense side.
                points.set_gl_state('translucent', depth_test=False)
                line.set_gl_state('translucent', depth_test=False)
            self.panels.append((key, x0, y0, limits, ticks, points, line))
            for x in (-0.5, 0., 0.5):
                scene.visuals.Text(f'{x:g}', pos=(x0 + 347 * (x + 0.5), y0 + 146),
                                   color='#ccdbe8', parent=parent)
        scene.visuals.Text('x (initial jump at 0)', pos=(480, height - 32), color='#ccdbe8', parent=parent)

    def draw(self, profile, time, step, *, final=False):
        x = profile['x']
        visible = np.abs(x) <= 0.5
        showReference = final and self.reference is not None
        subtitle = '    |    Line = numerical reference' if showReference else ''
        if self.paper and showReference:
            subtitle = f"    |    Orange = Fig. {self.reference.get('figure', 2)} dots"
        self.title.text = f'{self.caseTitle}    |    t = {time:.4f}{subtitle}'
        for key, x0, y0, limits, ticks, points, referenceLine in self.panels:
            values = profile[key][visible]
            lo, hi = min(limits[0], values.min()), max(limits[1], values.max())
            if showReference:
                ref = self.reference[key]
                lo, hi = min(lo, ref.min()), max(hi, ref.max())
            for tick, value in zip(ticks, np.linspace(lo, hi, len(ticks))):
                tick.text = f'{value:.3g}'

            def coordinates(abscissa, ordinate):
                return np.column_stack((x0 + 347 * (abscissa + 0.5),
                                         y0 + 128 * (hi - ordinate) / (hi - lo))).astype('f')

            points.set_data(coordinates(x[visible], values), face_color='#59dfce',
                            edge_width=0, edge_color='#59dfce' if self.paper else 'black', size=4 if self.paper else 5)
            if showReference:
                referenceLine.set_data(pos=coordinates(self.reference['x'], ref))
        io.write_png(str(self.path / f'frame_{step:06d}.png'), self.canvas.render())

    def close(self):
        self.canvas.close()
